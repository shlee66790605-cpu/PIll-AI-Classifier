
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import numpy as np
from collections import Counter

st.set_page_config(
    page_title="AI 알약 분류 시스템",
    page_icon="💊",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "pill_yolov8n_fresh_combined_best.pt"

DISPLAY_NAMES = {
    "rtg_omega3": "종근당건강 20,100 초임계 알티지 오메가3",
    "river_shield": "종근당건강 리버쉴드",
}

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

st.title("AI 기반 알약 분류 및 정보 제공 시스템")
st.write("YOLOv8n을 활용한 알약 10종 탐지 시스템입니다.")

st.info("알약을 한 종류씩 또는 여러 종류 함께 촬영해 주세요.")

if not MODEL_PATH.exists():
    st.error("학습 모델 파일을 찾을 수 없습니다. GitHub에 best.pt 파일을 업로드해 주세요.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"모델 로드 오류: {e}")
    st.stop()

camera_photo = st.camera_input("알약 촬영하기")
uploaded_photo = st.file_uploader(
    "또는 이미지 업로드",
    type=["jpg", "jpeg", "png"]
)

photo = camera_photo if camera_photo is not None else uploaded_photo

if photo is not None:
    image = Image.open(photo).convert("RGB")
    image_array = np.array(image)

    st.subheader("촬영 이미지")
    st.image(image, use_container_width=True)

    if st.button("알약 분석하기", type="primary"):
        with st.spinner("알약을 분석하고 있습니다..."):
            results = model.predict(
                source=image_array,
                conf=0.25,
                imgsz=640,
                verbose=False
            )

        result = results[0]

        st.subheader("AI 탐지 결과")

        annotated = result.plot()[:, :, ::-1]
        st.image(
            annotated,
            caption="YOLOv8n 알약 탐지 결과",
            use_container_width=True
        )

        if result.boxes is None or len(result.boxes) == 0:
            st.warning("알약이 탐지되지 않았습니다. 다시 촬영해 주세요.")
        else:
            detections = []

            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = model.names[class_id]

                detections.append({
                    "name": class_name,
                    "confidence": confidence
                })

            counts = Counter(d["name"] for d in detections)

            st.subheader("탐지된 알약 목록")
            st.write(f"총 탐지 개수: **{len(detections)}개**")

            for name, count in counts.items():
                display_name = DISPLAY_NAMES.get(
                    name, name.replace("_", " ")
                )
                st.write(f"- **{display_name}** : {count}개")

            st.divider()
            st.subheader("알약 상세 정보")

            detected_names = list(counts.keys())

            selected = st.selectbox(
                "정보를 확인할 알약을 선택하세요.",
                detected_names,
                format_func=lambda x: DISPLAY_NAMES.get(
                    x, x.replace("_", " ")
                )
            )

            st.markdown(
                f"### {DISPLAY_NAMES.get(selected, selected)}"
            )

            matching = [
                d["confidence"]
                for d in detections
                if d["name"] == selected
            ]

            st.write(f"탐지 개수: {counts[selected]}개")
            st.write(
                f"탐지 신뢰도: {max(matching) * 100:.2f}% (최고값)"
            )

            if selected in DISPLAY_NAMES:
                st.info(
                    "등록된 제품명입니다. 성분, 효능 및 주의사항은 "
                    "제품 공식 표시정보를 확인한 후 추가해야 합니다."
                )
            else:
                st.info(
                    "현재 모델의 학습 클래스명으로 표시했습니다. "
                    "정확한 제품 정보는 별도 확인이 필요합니다."
                )

            st.caption(
                "본 시스템은 이미지 기반 시제품이며, "
                "외형 인식만으로 약품을 확정하거나 복용을 결정해서는 안 됩니다."
            )
else:
    st.write("카메라로 알약을 촬영하거나 이미지를 업로드해 주세요.")
