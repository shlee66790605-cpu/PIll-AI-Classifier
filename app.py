
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from ultralytics import YOLO
from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path
from functools import lru_cache
from collections import Counter
import io
import base64
import html

# ==========================================
# 1. 기본 설정
# ==========================================

app = FastAPI(
    title="AI 기반 알약 분류 및 정보 제공 시스템",
    version="2.0"
)

BASE_DIR = Path(__file__).resolve().parent

# 개선된 YOLOv8n 모델
MODEL_PATH = BASE_DIR / "YOLOv8n_mobile_best.pt"

CONFIDENCE = 0.25
IMAGE_SIZE = 640
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# ==========================================
# 2. 알약 제품 정보
# ==========================================
# 정확한 제형, 함량, 제품별 허가사항은
# 공식 자료로 검증한 정보만 표시합니다.

PILL_INFO = {
    "eye_clear": {
        "name": "아이클리어",
        "category": "건강기능식품 제품군",
        "ingredient": "제품 세부 유형에 따라 다름",
        "description": "눈 건강 관련 제품으로, 정확한 제품 정보는 포장 표시를 확인해야 합니다.",
        "caution": "원료 및 섭취 시 주의사항은 실제 제품 라벨을 확인하세요.",
        "source": ""
    },

    "river_shield": {
        "name": "종근당건강 리버쉴드",
        "category": "건강기능식품 제품군",
        "ingredient": "정확한 제품 표시정보 확인 필요",
        "description": "제품명으로 분류한 결과입니다. 정확한 원료와 기능성 내용은 제품 표시정보를 확인하세요.",
        "caution": "건강기능식품은 의약품이 아니며 제품별 섭취 기준을 확인해야 합니다.",
        "source": ""
    },

    "festal_gold": {
        "name": "훼스탈 골드",
        "category": "소화 관련 의약품",
        "ingredient": "정확한 제품 허가사항 확인 필요",
        "description": "소화 관련 증상에 사용하는 제품입니다. 성분과 정확한 효능은 의약품 허가정보를 확인하세요.",
        "caution": "복용 전 제품명, 성분, 사용상의 주의사항을 확인하세요.",
        "source": "https://nedrug.mfds.go.kr/"
    },

    "tylenol_500mg": {
        "name": "타이레놀정 500mg",
        "category": "해열·진통제",
        "ingredient": "아세트아미노펜 500mg",
        "description": "발열과 두통, 근육통, 치통 등의 통증 완화에 사용하는 일반의약품입니다.",
        "caution": "다른 아세트아미노펜 함유 의약품과 중복 복용하지 않도록 주의하고, 허가된 복용량을 준수하세요.",
        "source": "https://nedrug.mfds.go.kr/pbp/CCBBB01/getItemDetailCache?cacheSeq=202106092aupdateTs2026-09-17+01%3A52%3A58.0b"
    },

    "dexibuprofen": {
        "name": "덱시부펜",
        "category": "제품명 및 제형 확인 필요",
        "ingredient": "제품 확인 필요",
        "description": "학습 데이터에 등록된 덱시부펜 클래스입니다. 정확한 제품명과 함량을 확인해야 합니다.",
        "caution": "동일하거나 유사한 이름의 제품이 있을 수 있어 포장과 허가정보를 확인하세요.",
        "source": ""
    },

    "comechina": {
        "name": "코메키나",
        "category": "의약품",
        "ingredient": "정확한 제형의 성분 확인 필요",
        "description": "코메키나로 분류된 제품입니다. 효능 및 상세 성분은 해당 제품의 공식 허가정보를 확인하세요.",
        "caution": "유사 제품 및 제형을 구분하고 사용상의 주의사항을 확인하세요.",
        "source": ""
    },

    "beaze": {
        "name": "베아제",
        "category": "소화 관련 의약품",
        "ingredient": "정확한 제형의 성분 확인 필요",
        "description": "소화 관련 증상에 사용하는 제품군입니다. 정확한 효능과 성분은 제품별 허가사항을 확인하세요.",
        "caution": "복용 전 제품의 포장과 사용설명서를 확인하세요.",
        "source": "https://nedrug.mfds.go.kr/"
    },

    "esephuril": {
        "name": "에세푸릴",
        "category": "의약품",
        "ingredient": "정확한 제품 허가사항 확인 필요",
        "description": "에세푸릴로 분류된 제품입니다. 정확한 효능과 성분은 제품의 공식 허가정보를 확인하세요.",
        "caution": "제품의 성분과 사용상의 주의사항을 확인하고 전문가의 안내에 따라 사용하세요.",
        "source": ""
    },

    "rtg_omega3": {
        "name": "초임계 rTG 오메가3",
        "category": "건강기능식품 제품군",
        "ingredient": "정확한 원료 및 함량은 제품 표시 확인 필요",
        "description": "오메가3 관련 제품으로, 제품별 기능성 내용과 EPA·DHA 함량은 표시정보를 확인해야 합니다.",
        "caution": "섭취 시 주의사항과 다른 복용 제품과의 관계를 확인하세요.",
        "source": ""
    },

    "taxen": {
        "name": "탁센",
        "category": "제품별 성분·제형 확인 필요",
        "ingredient": "세부 제품에 따라 다름",
        "description": "탁센 제품군으로 분류되었습니다. 제품 종류에 따라 성분과 효능이 다를 수 있습니다.",
        "caution": "탁센의 정확한 제품명과 성분·함량을 확인한 뒤 공식 허가사항을 참고하세요.",
        "source": ""
    }
}

# ==========================================
# 3. AI 모델 불러오기
# ==========================================

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH.name}"
        )

    return YOLO(str(MODEL_PATH))


def encode_image(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def get_pill_info(class_name):
    info = PILL_INFO.get(class_name)

    if info:
        return info

    return {
        "name": class_name,
        "category": "제품 정보 확인 필요",
        "ingredient": "확인되지 않음",
        "description": "등록되지 않은 클래스입니다.",
        "caution": "정확한 제품명을 확인하세요.",
        "source": ""
    }


# ==========================================
# 4. 웹페이지
# ==========================================

PAGE = r"""
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>AI 알약 분류 시스템</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 0;
    font-family: Arial, "Malgun Gothic", sans-serif;
    background: #f5f5fb;
    color: #242438;
}

.container {
    max-width: 800px;
    margin: auto;
    padding: 22px 16px 60px;
}

h1 {
    color: #313477;
    text-align: center;
    font-size: 27px;
    margin: 28px 0 18px;
}

.subtitle {
    text-align: center;
    color: #77778b;
    font-size: 15px;
    line-height: 1.8;
    margin-bottom: 28px;
}

.card {
    background: white;
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.06);
    margin-bottom: 20px;
}

.card h2 {
    font-size: 19px;
    margin: 0 0 20px;
}

.upload-row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}

.file-button {
    display: inline-block;
    background: #efedff;
    color: #5545c5;
    padding: 13px 17px;
    border-radius: 10px;
    cursor: pointer;
    font-weight: bold;
    font-size: 14px;
}

.file-button:hover {
    background: #dfdaff;
}

input[type="file"] {
    display: none;
}

#selectedImage,
#resultImage {
    max-width: 100%;
    border-radius: 12px;
    margin-top: 18px;
    display: none;
}

#selectedName {
    margin-top: 12px;
    color: #777;
    font-size: 13px;
    overflow-wrap: anywhere;
}

.analyze {
    border: none;
    width: 100%;
    margin-top: 20px;
    padding: 16px;
    border-radius: 10px;
    background: linear-gradient(90deg, #a98beb, #9573df);
    color: white;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
}

.analyze:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}

#status {
    margin-top: 14px;
    text-align: center;
    color: #6656ba;
    font-size: 14px;
}

#resultSection {
    display: none;
}

.result-title {
    color: #373678;
    font-size: 20px;
}

.summary {
    padding: 14px;
    background: #f1efff;
    border-radius: 10px;
    margin-top: 15px;
    line-height: 1.7;
}

.pill-info {
    border: 1px solid #e8e5f3;
    border-radius: 12px;
    margin-top: 14px;
    padding: 18px;
}

.pill-info h3 {
    color: #4536a2;
    margin: 0 0 12px;
    font-size: 18px;
}

.pill-info p {
    font-size: 14px;
    line-height: 1.8;
    margin: 8px 0;
    overflow-wrap: anywhere;
}

.info-label {
    font-weight: bold;
    color: #393951;
}

.source-link {
    display: inline-block;
    margin-top: 10px;
    color: #5846b9;
    font-size: 13px;
}

.notice {
    background: #fff8e8;
    border-radius: 10px;
    padding: 16px;
    color: #98652d;
    font-size: 13px;
    line-height: 1.8;
    margin-top: 18px;
}

@media (max-width: 500px) {
    h1 {
        font-size: 22px;
    }

    .card {
        padding: 18px;
    }

    .upload-row {
        flex-direction: column;
    }

    .file-button {
        text-align: center;
    }
}
</style>
</head>

<body>

<div class="container">

<h1>AI 기반 알약 분류 및 정보 제공 시스템</h1>

<p class="subtitle">
개선된 YOLOv8n을 활용한 알약 10종 탐지 시스템입니다.<br>
알약을 촬영하거나 사진을 선택한 후 분석해 주세요.
</p>

<div class="card">

<h2>알약 촬영 및 이미지 업로드</h2>

<div class="upload-row">

<label class="file-button" for="cameraInput">
카메라 촬영
</label>

<input
    id="cameraInput"
    type="file"
    accept="image/*"
    capture="environment"
>

<label class="file-button" for="galleryInput">
사진첩에서 선택
</label>

<input
    id="galleryInput"
    type="file"
    accept="image/*"
>

</div>

<div id="selectedName"></div>

<img id="selectedImage" alt="선택한 사진">

<button class="analyze" id="analyzeButton">
알약 분석하기
</button>

<div id="status" aria-live="polite"></div>

</div>

<div class="card" id="resultSection">

<h2 class="result-title">AI 알약 탐지 결과</h2>

<img id="resultImage" alt="AI 탐지 결과">

<div class="summary" id="resultSummary"></div>

<h2 style="margin-top:28px;">알약 상세 정보</h2>

<div id="pillDetails"></div>

</div>

<div class="notice">
주의: 이 시스템은 교육·연구용 이미지 기반 알약 탐지 시스템입니다.
AI가 약품을 잘못 식별할 수 있으므로 결과만으로
제품을 확정하거나 복용 여부를 판단해서는 안 됩니다.
성분과 사용상의 주의사항은 실제 포장 및 공식 제품 정보를 확인하세요.
</div>

</div>

<script>
let selectedFile = null;
let previewUrl = null;

const cameraInput = document.getElementById("cameraInput");
const galleryInput = document.getElementById("galleryInput");
const selectedImage = document.getElementById("selectedImage");
const selectedName = document.getElementById("selectedName");
const analyzeButton = document.getElementById("analyzeButton");
const statusElement = document.getElementById("status");
const resultSection = document.getElementById("resultSection");

function selectFile(file) {
    if (!file) return;

    selectedFile = file;

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    previewUrl = URL.createObjectURL(file);

    selectedImage.src = previewUrl;
    selectedImage.style.display = "block";

    selectedName.textContent =
        "선택된 파일: " + file.name;

    statusElement.textContent = "";
    resultSection.style.display = "none";
}

cameraInput.addEventListener("change", function () {
    selectFile(this.files[0]);
});

galleryInput.addEventListener("change", function () {
    selectFile(this.files[0]);
});

function createTextRow(label, value) {
    const p = document.createElement("p");

    const strong = document.createElement("span");
    strong.className = "info-label";
    strong.textContent = label + ": ";

    p.appendChild(strong);
    p.appendChild(document.createTextNode(value || "확인 필요"));

    return p;
}

function showResults(data) {

    resultSection.style.display = "block";

    const image = document.getElementById("resultImage");

    image.src = "data:image/jpeg;base64," + data.image;
    image.style.display = "block";

    const summary = document.getElementById("resultSummary");
    summary.textContent =
        "총 " + data.total + "개의 알약이 탐지되었습니다. " +
        "탐지된 제품 종류: " + data.unique_count + "종";

    const details = document.getElementById("pillDetails");
    details.replaceChildren();

    if (data.total === 0) {
        const p = document.createElement("p");
        p.textContent =
            "탐지된 알약이 없습니다. 조명이나 촬영 각도를 바꿔 다시 시도해 주세요.";
        details.appendChild(p);
        return;
    }

    data.pills.forEach(function (pill) {

        const card = document.createElement("div");
        card.className = "pill-info";

        const heading = document.createElement("h3");
        heading.textContent =
            pill.name + " (" + pill.count + "개)";

        card.appendChild(heading);

        card.appendChild(
            createTextRow(
                "AI 예측 신뢰도",
                (pill.confidence * 100).toFixed(1) + "%"
            )
        );

        card.appendChild(
            createTextRow("제품 구분", pill.category)
        );

        card.appendChild(
            createTextRow("주성분 / 원료", pill.ingredient)
        );

        card.appendChild(
            createTextRow("제품 설명", pill.description)
        );

        card.appendChild(
            createTextRow("주의사항", pill.caution)
        );

        if (pill.source &&
            pill.source.startsWith("https://")) {

            const link = document.createElement("a");

            link.href = pill.source;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.className = "source-link";
            link.textContent = "공식 제품 정보 확인";

            card.appendChild(link);
        }

        details.appendChild(card);
    });

    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}

analyzeButton.addEventListener("click", async function () {

    if (!selectedFile) {
        statusElement.textContent =
            "먼저 알약 사진을 선택해 주세요.";
        return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    analyzeButton.disabled = true;
    analyzeButton.textContent = "분석 중...";
    statusElement.textContent =
        "AI 모델이 알약을 분석하고 있습니다.";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });

        let data;

        try {
            data = await response.json();
        } catch (err) {
            throw new Error(
                "서버 응답을 읽을 수 없습니다. 잠시 후 다시 시도해 주세요."
            );
        }

        if (!response.ok) {
            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "서버 분석 오류가 발생했습니다."
            );
        }

        showResults(data);

        statusElement.textContent =
            "분석이 완료되었습니다.";

    } catch (error) {
        statusElement.textContent =
            "분석 실패: " + error.message;
    } finally {
        analyzeButton.disabled = false;
        analyzeButton.textContent = "알약 분석하기";
    }
});
</script>

</body>
</html>
"""


# ==========================================
# 5. 첫 화면
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(content=PAGE)


# ==========================================
# 6. 알약 탐지 API
# ==========================================

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail="이미지 파일만 업로드할 수 있습니다."
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)

        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="이미지는 15MB 이하로 업로드해 주세요."
            )

        image = Image.open(io.BytesIO(content))
        image = ImageOps.exif_transpose(image).convert("RGB")

        # 과도하게 큰 이미지의 메모리 사용 제한
        image.thumbnail((1600, 1600))

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):
        raise HTTPException(
            status_code=400,
            detail="이미지를 읽을 수 없습니다. JPG 또는 PNG로 다시 시도해 주세요."
        )

    try:
        model = load_model()

        result = model.predict(
            source=image,
            conf=CONFIDENCE,
            iou=0.5,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )[0]

        # 탐지 결과 이미지
        plotted = result.plot()

        # YOLO plot BGR -> PIL RGB
        plotted_image = Image.fromarray(
            plotted[:, :, ::-1]
        ).convert("RGB")

        encoded_image = encode_image(plotted_image)

        detected = []

        for box in result.boxes:

            cls_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = str(result.names[cls_id])

            detected.append({
                "class_name": class_name,
                "confidence": confidence
            })

        # 제품별 개수 정리
        counts = Counter(
            item["class_name"]
            for item in detected
        )

        pill_results = []

        for class_name, count in counts.items():

            info = get_pill_info(class_name)

            confidences = [
                item["confidence"]
                for item in detected
                if item["class_name"] == class_name
            ]

            pill_results.append({
                "class_name": class_name,
                "name": info["name"],
                "category": info["category"],
                "ingredient": info["ingredient"],
                "description": info["description"],
                "caution": info["caution"],
                "source": info["source"],
                "count": count,
                "confidence": max(confidences)
            })

        pill_results.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        return JSONResponse({
            "success": True,
            "model": "YOLOv8n_mobile",
            "total": len(detected),
            "unique_count": len(counts),
            "image": encoded_image,
            "pills": pill_results
        })

    except HTTPException:
        raise

    except Exception as e:
        print(
            "YOLO inference error:",
            type(e).__name__,
            str(e),
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail="AI 분석 중 서버 오류가 발생했습니다. 관리자 로그를 확인해 주세요."
        )


# ==========================================
# 7. 서버 상태 확인
# ==========================================

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_file": MODEL_PATH.name,
        "model_exists": MODEL_PATH.exists()
    }

