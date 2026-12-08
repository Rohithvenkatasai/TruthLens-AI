
from pathlib import Path
from face_detector import detect_faces

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Test photograph
IMAGE_PATH = PROJECT_ROOT / "data" / "face_test.jpg"

# Output image
OUTPUT_PATH = PROJECT_ROOT / "reports" / "face_detection_test.jpg"


def main():
    if not IMAGE_PATH.exists():
        print(f"Test image not found: {IMAGE_PATH}")
        return

    print("Loading YuNet face detector...")

    annotated_image, face_crops, face_details = detect_faces(
        str(IMAGE_PATH)
    )

    annotated_image.save(OUTPUT_PATH)

    print("\n========== FACE DETECTION RESULTS ==========")
    print(f"Faces detected: {len(face_crops)}")

    for detail in face_details:
        print(
            f'Face {detail["face_number"]}: '
            f'Box={detail["box"]}, '
            f'Score={detail["detection_score"]:.2f}'
        )

    print(f"\nAnnotated image saved: {OUTPUT_PATH}")

    for index, face in enumerate(face_crops, start=1):
        crop_path = (
            PROJECT_ROOT
            / "reports"
            / f"detected_face_{index}.jpg"
        )
        face.save(crop_path)
        print(f"Face crop saved: {crop_path}")


if __name__ == "__main__":
    main()
