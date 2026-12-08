
from pathlib import Path
from PIL import Image

from xception_predictor import XceptionFacePredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

predictor = XceptionFacePredictor()

face_paths = [
    PROJECT_ROOT / "reports" / "detected_face_1.jpg",
    PROJECT_ROOT / "reports" / "detected_face_2.jpg"
]

for face_path in face_paths:

    face = Image.open(face_path).convert("RGB")

    result = predictor.predict_face(face)

    print("\n========== FACE RESULT ==========")
    print("Image:", face_path.name)
    print("Prediction:", result["prediction"])
    print("REAL:", f'{result["real_probability"]:.2f}%')
    print("FAKE:", f'{result["fake_probability"]:.2f}%')
    print("Confidence:", f'{result["confidence"]:.2f}%')
    print("================================")
