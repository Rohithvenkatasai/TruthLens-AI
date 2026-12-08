
import os
import sys
import html
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

# ---------------- PATH CONFIGURATION ----------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_image
from gradcam import generate_gradcam
from report_generator import generate_pdf_report
from video_analyzer import analyze_video
from face_detector import detect_faces
from xception_predictor import XceptionFacePredictor
from face_annotator import annotate_predictions
from io import BytesIO
@st.cache_resource
def load_xception_predictor():
    return XceptionFacePredictor()

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🔍",
    layout="wide",
)


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #f8fafc;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
}

.result-card {
    padding: 22px;
    border-radius: 15px;
    margin-top: 15px;
}

.real-card {
    background-color: #12352b;
    border: 1px solid #22c55e;
}

.fake-card {
    background-color: #3b2027;
    border: 1px solid #ef4444;
}

.history-card {
    background-color: #172033;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding-top: 30px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []
if "video_analysis" not in st.session_state:
    st.session_state.video_analysis = None

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🔍 TruthLens AI")

    st.markdown("---")

    st.subheader("Navigation")
    st.write("🏠 Image Detection")
    st.write("📊 Analysis History")

    st.markdown("---")

    st.subheader("About the Model")
    st.write("Architecture: MobileNetV3-Small")
    st.write("Framework: PyTorch")
    st.write("Device: Apple MPS / CPU")

    st.markdown("---")

    st.caption(
        "Experimental image authenticity classifier. "
        "Currently evaluated on a small animal-image dataset."
    )


# ---------------- MAIN HEADER ----------------
st.title("🔍 TruthLens AI")

st.markdown(
    '<p class="subtitle">'
    'AI-powered image authenticity analysis'
    '</p>',
    unsafe_allow_html=True,
)

st.markdown("---")


# ---------------- MODEL PERFORMANCE ----------------
st.header("📊 Model Performance")

st.caption(
    "Validation results on 40 images. "
    "These are validation metrics, not independent test results."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "80.00%")
col2.metric("Precision", "80.00%")
col3.metric("Recall", "80.00%")
col4.metric("F1 Score", "80.00%")

st.subheader("Confusion Matrix")

confusion_matrix_path = PROJECT_ROOT / "reports" / "confusion_matrix.png"

if confusion_matrix_path.exists():
    st.image(
        str(confusion_matrix_path),
        caption="TruthLens AI - Validation Confusion Matrix",
        use_container_width=True,
    )
else:
    st.warning("Confusion matrix image not found.")


st.divider()


# ---------------- HUMAN FACE DEEPFAKE DETECTION ----------------
st.header("🧑 Human Face Deepfake Detection")

st.caption(
    "Detect human faces and analyze each face individually "
    "using the YuNet detector and Xception model."
)

face_uploaded_file = st.file_uploader(
    "Upload a human face image",
    type=["jpg", "jpeg", "png", "webp"],
    key="face_detection_uploader",
)

if face_uploaded_file is not None:

    face_image = ImageOps.exif_transpose(
        Image.open(face_uploaded_file)
    ).convert("RGB")

    st.image(
        face_image,
        caption="Uploaded image",
        use_container_width=True,
    )

    if st.button(
        "🔍 Analyze Human Faces",
        key="analyze_faces_button",
        use_container_width=True,
        type="primary",
    ):

        with st.spinner("Detecting faces and analyzing them..."):

            try:
                annotated_image, face_crops, face_details = detect_faces(
                    face_image
                )

                if not face_crops:
                    st.warning("No human faces detected in this image.")

                else:
                    predictor = load_xception_predictor()

                    predictions = [
                        predictor.predict_face(face_crop)
                        for face_crop in face_crops
                    ]

                    result_image = annotate_predictions(
                        annotated_image,
                        face_details,
                        predictions,
                    )

                    st.success(
                        f"Analysis completed! "
                        f"{len(face_crops)} face(s) detected."
                    )

                    st.subheader("Annotated Face Analysis")

                    st.image(
                        result_image,
                        caption="Face-level REAL/FAKE predictions",
                        use_container_width=True,
                    )

                    st.subheader("Individual Face Results")

                    for index, result in enumerate(predictions):

                        with st.expander(
                            f'Face {index + 1} — '
                            f'{result["prediction"]} '
                            f'({result["confidence"]:.2f}%)',
                            expanded=True,
                        ):

                            col1, col2 = st.columns(2)

                            col1.metric(
                                "REAL Probability",
                                f'{result["real_probability"]:.2f}%',
                            )

                            col2.metric(
                                "FAKE Probability",
                                f'{result["fake_probability"]:.2f}%',
                            )

                            st.caption(
                                f'Inference device: {result["device"]}'
                            )

                    image_buffer = BytesIO()
                    result_image.save(image_buffer, format="JPEG")

                    st.download_button(
                    label="📥 Download Annotated Image",
                    data=image_buffer.getvalue(),
                    file_name="TruthLens_Face_Analysis.jpg",
                    mime="image/jpeg",
                    use_container_width=True,
                    )

                    st.warning(
                        "Experimental model predictions only. "
                        "They are not definitive forensic proof."
                    )

            except Exception as error:
                st.error(f"Face analysis failed: {error}")


# ---------------- IMAGE UPLOAD ----------------
st.header("🖼️ Image Detection")

uploaded_file = st.file_uploader(
    "Choose an image to analyze",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        left_column, right_column = st.columns(
            [1, 1],
            gap="large",
        )

        with left_column:
            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True,
            )

            st.caption(f"File name: {uploaded_file.name}")

        with right_column:
            st.subheader("Analysis")

            if st.button(
                "🔎 Analyze Image",
                use_container_width=True,
                type="primary",
            ):

                with st.spinner(
                    "Analyzing image with TruthLens AI..."
                ):

                    uploaded_file.seek(0)

                    prediction_result = predict_image(uploaded_file)

                result = prediction_result["prediction"]
                confidence = prediction_result["confidence"]
                probabilities = prediction_result["probabilities"]
                device = prediction_result["device"]

                if result == "real":

                    st.markdown(
                        """
                        <div class="result-card real-card">
                            <h2>✅ REAL IMAGE</h2>
                            <p>Model prediction: Real</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                else:

                    st.markdown(
                        """
                        <div class="result-card fake-card">
                            <h2>⚠️ AI-GENERATED IMAGE</h2>
                            <p>Model prediction: Fake</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("### Prediction Confidence")

                st.metric(
                    label="Model Confidence",
                    value=f"{confidence:.2f}%",
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.markdown("### Class Probabilities")

                probability_col1, probability_col2 = st.columns(2)

                probability_col1.metric(
                    "Real Probability",
                    f"{probabilities['real']:.2f}%",
                )

                probability_col2.metric(
                    "Fake Probability",
                    f"{probabilities['fake']:.2f}%",
                )

                st.caption(f"Inference device: {device}")

                # ---------------- GRAD-CAM EXPLAINABILITY ----------------
                st.markdown("---")
                st.subheader("🔬 Grad-CAM Explainability")

                with st.spinner("Generating visual explanation..."):

                    (
                        original_image,
                        heatmap_image,
                        overlay_image,
                        gradcam_prediction,
                        gradcam_confidence,
                    ) = generate_gradcam(image)

                st.caption(
                    "Visual explanation of the image regions "
                    "that influenced the model prediction."
                )

                gradcam_col1, gradcam_col2, gradcam_col3 = st.columns(3)

                with gradcam_col1:
                    st.image(
                        original_image,
                        caption="Original Image",
                        use_container_width=True,
                    )

                with gradcam_col2:
                    st.image(
                        heatmap_image,
                        caption="Grad-CAM Heatmap",
                        use_container_width=True,
                    )

                with gradcam_col3:
                    st.image(
                        overlay_image,
                        caption="Grad-CAM Overlay",
                        use_container_width=True,
                    )

                
                # ---------------- PDF REPORT DOWNLOAD ----------------
                st.markdown("---")
                st.subheader("📄 Download Analysis Report")

                pdf_report = generate_pdf_report(
                    filename=uploaded_file.name,
                    prediction=result,
                    confidence=confidence,
                    real_probability=probabilities["real"],
                    fake_probability=probabilities["fake"],
                    device=device,
                    original_image=original_image,
                    gradcam_overlay=overlay_image,
                )

                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_report,
                    file_name="TruthLens_AI_Analysis_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )


                st.session_state.history.insert(
                    0,
                    {
                        "filename": uploaded_file.name,
                        "prediction": result.upper(),
                        "confidence": confidence,
                    },
                )

                st.markdown("---")

                st.warning(
                    "Experimental model prediction only. "
                    "This result is not definitive forensic proof."
                )

    except Exception as error:
        st.error(f"Unable to analyze this image: {error}")


# ---------------- VIDEO ANALYSIS ----------------
st.markdown("---")
st.header("🎥 Video Analysis")

st.caption(
    "Upload a video to extract frames and analyze them "
    "using the experimental image classification model."
)

video_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi"],
    key="video_uploader",
)

if video_file is not None:

    st.video(video_file)

    if st.button(
        "🔎 Analyze Video",
        use_container_width=True,
        type="primary",
    ):

        with st.spinner("Extracting and analyzing video frames..."):

            try:
                video_file.seek(0)

                video_result = analyze_video(
                    video_file,
                    frame_interval=2,
                    max_frames=20,
                )

                st.session_state.video_analysis = video_result
                st.success("Video frame analysis completed!")

            except Exception as error:
                st.error(f"Video analysis failed: {error}")


# Display stored results
if st.session_state.get("video_analysis"):

    video_result = st.session_state.video_analysis

    st.subheader("📊 Video Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Frames Analyzed",
        video_result["analyzed_frames"],
    )

    col2.metric(
        "REAL Frames",
        video_result["real_frames"],
    )

    col3.metric(
        "FAKE Frames",
        video_result["fake_frames"],
    )

    st.markdown("### Frame Distribution")

    col1, col2 = st.columns(2)

    col1.metric(
        "REAL Frame Percentage",
        f'{video_result["real_percentage"]:.2f}%',
    )

    col2.metric(
        "FAKE Frame Percentage",
        f'{video_result["fake_percentage"]:.2f}%',
    )

    st.info(video_result["summary"])

    st.caption(
        f'Duration: {video_result["duration"]} seconds | '
        f'FPS: {video_result["fps"]} | '
        f'Total frames: {video_result["total_frames"]}'
    )

    st.subheader("🖼️ Extracted Frame Predictions")

    for index, frame_result in enumerate(video_result["results"]):

        with st.expander(
            f'Frame {index + 1} — '
            f'{frame_result["prediction"].upper()} '
            f'({frame_result["confidence"]:.2f}%)'
        ):

            frame_col1, frame_col2 = st.columns([1, 1])

            with frame_col1:
                st.image(
                    frame_result["image"],
                    caption=f'Timestamp: {frame_result["timestamp"]} seconds',
                    use_container_width=True,
                )

            with frame_col2:
                st.write(
                    f'**Prediction:** {frame_result["prediction"].upper()}'
                )

                st.write(
                    f'**Confidence:** {frame_result["confidence"]:.2f}%'
                )

                st.write(
                    f'**Real probability:** {frame_result["real_probability"]:.2f}%'
                )

                st.write(
                    f'**Fake probability:** {frame_result["fake_probability"]:.2f}%'
                )

    st.warning(
        "Experimental frame-level classification only. "
        "This summary is not a verified video authenticity score."
    )



# ---------------- ANALYSIS HISTORY ----------------
st.markdown("---")

st.header("📊 Analysis History")

if st.session_state.history:

    for item in st.session_state.history:

        safe_filename = html.escape(item["filename"])
        safe_prediction = html.escape(item["prediction"])

        st.markdown(
            f"""
            <div class="history-card">
                <b>Image:</b> {safe_filename}<br>
                <b>Prediction:</b> {safe_prediction}<br>
                <b>Confidence:</b> {item["confidence"]:.2f}%
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("🗑️ Clear History"):

        st.session_state.history = []
        st.rerun()

else:

    st.info(
        "No images analyzed yet. Upload an image to begin."
    )


# ---------------- FOOTER ----------------
st.markdown(
    """
    <div class="footer">
        TruthLens AI | Image Authenticity Detection
        <br>
        Built with Python, PyTorch and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
