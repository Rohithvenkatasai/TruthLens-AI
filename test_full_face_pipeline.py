
from pathlib import Path
from PIL import Image

from face_detector import detect_faces
from xception_predictor import XceptionFacePredictor
from face_annotator import annotate_predictions


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = PROJECT_ROOT / "data" / "face_test.jpg"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "face_prediction_result.jpg"


# Load image
print("Loading image...")
image = Image.open(IMAGE_PATH).convert("RGB")


# Detect faces
print("Detecting faces...")

annotated_image, face_crops, face_details = detect_faces(image)

print("Faces detected:", len(face_crops))


if len(face_crops) == 0:
    print("No faces detected.")
    raise SystemExit


# Load Xception once
print("\nLoading Xception predictor...")
predictor = XceptionFacePredictor()


# Predict each face
predictions = []

for index, face_crop in enumerate(face_crops):

    result = predictor.predict_face(face_crop)

    predictions.append(result)

    print(f"\n========== FACE {index + 1} ==========")
    print("Prediction:", result["prediction"])
    print("REAL:", f'{result["real_probability"]:.2f}%')
    print("FAKE:", f'{result["fake_probability"]:.2f}%')
    print("Confidence:", f'{result["confidence"]:.2f}%')


# Annotate image
print("\nDrawing prediction boxes...")

result_image = annotate_predictions(
    annotated_image,
    face_details,
    predictions
)


# Save result
result_image.save(OUTPUT_PATH)

print("\nFull face analysis completed!")
print("Result saved:", OUTPUT_PATH)
