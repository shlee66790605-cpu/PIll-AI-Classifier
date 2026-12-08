
import io
import base64
from pathlib import Path
from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from ultralytics import YOLO

# ==============================
# 1. 기본 설정
# ==============================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "pill_yolov8n_fresh_combined_best.pt"

DISPLAY_NAMES = {
    "beaze": "베아제",
    "comechina": "코메키나",
    "dexibuprofen": "덱시부펜",
    "esepuril": "에세푸릴",
    "esephuril": "에세푸릴",
    "eye_clear": "아이클리어",
    "festal_gold": "훼스탈 골드",
    "river_shield": "종근당건강 리버쉴드",
    "rtg_omega3": "종근당건강 20,100 초임계 알티지 오메가3",
    "taxen": "탁센",
    "tylenol_500mg": "타이레놀 500mg",
}

app = FastAPI(title="AI 알약 분류 시스템")


# ==============================
# 2. 모델 로드
# ==============================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


# ==============================
# 3. 웹 화면
# ==============================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>AI 알약 분류 시스템</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 25px 15px;
    font-family: Arial, sans-serif;
    background: #f5f7fb;
    color: #222;
}

.container {
    max-width: 850px;
    margin: auto;
}

header {
    text-align: center;
    margin-bottom: 30px;
}

header h1 {
    font-size: 29px;
    color: #253b70;
}

header p {
    color: #666;
}

.card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0 3px 15px rgba(0,0,0,0.06);
}

button {
    border: none;
    border-radius: 9px;
    padding: 13px 20px;
    cursor: pointer;
    font-size: 15px;
    font-weight: bold;
}

.primary {
    background: #315bd6;
    color: white;
    width: 100%;
    margin-top: 15px;
}

.secondary {
    background: #eaf0ff;
    color: #315bd6;
    margin: 5px;
}

button:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.preview {
    width: 100%;
    max-height: 420px;
    object-fit: contain;
    margin-top: 15px;
    border-radius: 10px;
    background: #eee;
}

.hidden {
    display: none;
}

.result-item {
    padding: 13px;
    border-bottom: 1px solid #eee;
    display: flex;
    justify-content: space-between;
    gap: 10px;
}

.result-item:last-child {
    border-bottom: none;
}

.info {
    background: #eef3ff;
    padding: 15px;
    border-radius: 10px;
    margin-top: 15px;
    line-height: 1.7;
}

.warning {
    color: #a34d00;
    background: #fff5e8;
    padding: 13px;
    border-radius: 9px;
    font-size: 13px;
    line-height: 1.6;
}

#status {
    text-align: center;
    margin-top: 15px;
    color: #315bd6;
}

h2 {
    font-size: 20px;
}

@media(max-width:500px) {
    header h1 {
        font-size: 23px;
    }

    .card {
        padding: 17px;
    }
}
</style>
</head>

<body>

<div class="container">

<header>
    <h1>AI 기반 알약 분류 및 정보 제공 시스템</h1>
    <p>YOLOv8n을 활용한 알약 10종 탐지 시스템입니다.</p>
    <p>알약을 한 종류씩 또는 여러 종류 함께 촬영해 주세요.</p>
</header>

<div class="card">

    <h2>알약 촬영 및 이미지 업로드</h2>

    <button class="secondary"
        onclick="document.getElementById('camera').click()">
        카메라 촬영
    </button>

    <button class="secondary"
        onclick="document.getElementById('gallery').click()">
        사진첩에서 선택
    </button>

    <input id="camera"
        type="file"
        accept="image/*"
        capture="environment"
        hidden>

    <input id="gallery"
        type="file"
        accept="image/*"
        hidden>

    <img id="preview" class="preview hidden">

    <button id="analyze"
        class="primary"
        disabled>
        알약 분석하기
    </button>

    <div id="status"></div>

</div>

<div id="resultCard" class="card hidden">

    <h2>AI 알약 탐지 결과</h2>

    <img id="resultImage" class="preview">

    <h2>탐지된 알약 목록</h2>

    <p id="total"></p>

    <div id="list"></div>

</div>

<div id="detailCard" class="card hidden">

    <h2>알약 상세 정보</h2>

    <select id="selection"
        style="width:100%; padding:12px; border-radius:8px;">
    </select>

    <div id="detail" class="info"></div>

</div>

<div class="warning">
    주의: 본 시스템은 이미지 기반 시제품입니다.
    외형 인식 결과만으로 의약품을 확정하거나
    복용 여부를 결정해서는 안 됩니다.
    실제 제품의 성분 및 주의사항은 공식 표시정보를 확인하세요.
</div>

</div>

<script>

let selectedFile = null;
let currentResults = [];

const camera = document.getElementById("camera");
const gallery = document.getElementById("gallery");
const preview = document.getElementById("preview");
const analyze = document.getElementById("analyze");

function setFile(file) {

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        alert("이미지 파일을 선택해 주세요.");
        return;
    }

    selectedFile = file;

    preview.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");

    analyze.disabled = false;

    document.getElementById("resultCard")
        .classList.add("hidden");

    document.getElementById("detailCard")
        .classList.add("hidden");
}

camera.addEventListener("change", e => {
    setFile(e.target.files[0]);
});

gallery.addEventListener("change", e => {
    setFile(e.target.files[0]);
});

async function compressImage(file) {

    const image = await createImageBitmap(file);

    const maxSide = 1280;

    const scale = Math.min(
        1,
        maxSide / Math.max(image.width, image.height)
    );

    const canvas = document.createElement("canvas");

    canvas.width = Math.round(image.width * scale);
    canvas.height = Math.round(image.height * scale);

    const ctx = canvas.getContext("2d");

    ctx.drawImage(
        image, 0, 0, canvas.width, canvas.height
    );

    return new Promise(resolve => {
        canvas.toBlob(
            resolve,
            "image/jpeg",
            0.78
        );
    });
}

analyze.addEventListener("click", async () => {

    if (!selectedFile) return;

    analyze.disabled = true;

    document.getElementById("status")
        .textContent = "알약을 분석하고 있습니다...";

    try {

        const blob = await compressImage(selectedFile);

        if (!blob || blob.size > 4 * 1024 * 1024) {
            throw new Error("이미지 용량이 너무 큽니다.");
        }

        const formData = new FormData();

        formData.append("file", blob, "pill.jpg");

        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "분석에 실패했습니다.");
        }

        currentResults = data.summary;

        document.getElementById("resultImage").src =
            "data:image/jpeg;base64," + data.annotated_image;

        document.getElementById("total").textContent =
            "총 탐지 개수: " + data.total + "개";

        const list = document.getElementById("list");
        const selection = document.getElementById("selection");

        list.innerHTML = "";
        selection.innerHTML = "";

        if (data.summary.length === 0) {

            list.textContent = "알약이 탐지되지 않았습니다.";
            document.getElementById("detailCard")
                .classList.add("hidden");

        } else {

            data.summary.forEach(item => {

                const row = document.createElement("div");
                row.className = "result-item";

                const name = document.createElement("span");
                name.textContent = item.display_name + " : " +
                    item.count + "개";

                const confidence = document.createElement("span");
                confidence.textContent =
                    item.confidence.toFixed(2) + "%";

                row.append(name, confidence);
                list.appendChild(row);

                const option = document.createElement("option");
                option.value = item.class_name;
                option.textContent = item.display_name;

                selection.appendChild(option);
            });

            document.getElementById("detailCard")
                .classList.remove("hidden");

            updateDetail();
        }

        document.getElementById("resultCard")
            .classList.remove("hidden");

        document.getElementById("status")
            .textContent = "분석이 완료되었습니다.";

    } catch (error) {

        document.getElementById("status")
            .textContent = "오류: " + error.message;

    } finally {

        analyze.disabled = false;
    }
});

function updateDetail() {

    const selected = document.getElementById("selection").value;

    const item = currentResults.find(
        x => x.class_name === selected
    );

    if (!item) return;

    document.getElementById("detail").textContent =
        "제품명: " + item.display_name +
        "\n탐지 개수: " + item.count + "개" +
        "\n최고 탐지 신뢰도: " +
        item.confidence.toFixed(2) + "%" +
        "\n\n제품 성분 및 복용 정보는 공식 표시정보를 확인해야 합니다.";
}

document.getElementById("selection")
    .addEventListener("change", updateDetail);

</script>

</body>
</html>
"""


# ==============================
# 4. 메인 페이지
# ==============================

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


# ==============================
# 5. 모델 상태 확인
# ==============================

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "model_name": MODEL_PATH.name
    }


# ==============================
# 6. 알약 이미지 분석
# ==============================

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="이미지 파일만 업로드할 수 있습니다."
        )

    raw = await file.read()

    if len(raw) > 4 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="이미지 용량을 4MB 이하로 줄여 주세요."
        )

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image_array = np.array(image)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="이미지를 읽을 수 없습니다."
        )

    try:

        model = load_model()

        results = model.predict(
            source=image_array,
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result = results[0]

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                if isinstance(model.names, dict):
                    class_name = model.names[class_id]
                else:
                    class_name = model.names[class_id]

                detections.append({
                    "class_name": str(class_name),
                    "confidence": confidence
                })

        counts = Counter(
            item["class_name"] for item in detections
        )

        summary = []

        for name, count in counts.items():

            matching = [
                item["confidence"]
                for item in detections
                if item["class_name"] == name
            ]

            display_name = DISPLAY_NAMES.get(
                name.lower(),
                name.replace("_", " ")
            )

            summary.append({
                "class_name": name,
                "display_name": display_name,
                "count": count,
                "confidence": max(matching) * 100
            })

        annotated = result.plot()[:, :, ::-1]

        output = io.BytesIO()

        Image.fromarray(annotated).save(
            output,
            format="JPEG",
            quality=80
        )

        encoded_image = base64.b64encode(
            output.getvalue()
        ).decode("utf-8")

        return {
            "total": len(detections),
            "summary": summary,
            "annotated_image": encoded_image
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"AI 분석 오류: {str(e)}"
        )
