
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# Locate the YuNet model inside the project
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "face_detection_yunet_2023mar.onnx"
)


def load_face_detector(
    score_threshold=0.6,
    nms_threshold=0.3,
    top_k=5000,
):
    """Load the YuNet human-face detector."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {MODEL_PATH}"
        )

    if hasattr(cv2.FaceDetectorYN, "create"):
        detector = cv2.FaceDetectorYN.create(
            str(MODEL_PATH),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )
    else:
        detector = cv2.FaceDetectorYN_create(
            str(MODEL_PATH),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    return detector


def detect_faces(image_input):
    """
    Detect human faces in an image.

    Accepts a PIL image, file-like object, or image path.

    Returns:
        annotated_image: PIL image with face boxes
        face_crops: list of cropped face images
        face_details: list of face locations and scores
    """

    # Convert input into a PIL RGB image
    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")

    elif isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")

    else:
        image_input.seek(0)
        image = Image.open(image_input).convert("RGB")

    # Convert RGB image to OpenCV BGR
    image_array = np.array(image)
    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR,
    )

    height, width = image_bgr.shape[:2]

    detector = load_face_detector()

    detector.setInputSize((width, height))

    _, faces = detector.detect(image_bgr)

    annotated = image_bgr.copy()

    face_crops = []
    face_details = []

    if faces is not None:

        for index, face in enumerate(faces):

            x, y, w, h = face[:4].astype(int)
            score = float(face[-1])

            # Keep crop coordinates inside image boundaries
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            if x2 <= x1 or y2 <= y1:
                continue
            # Add padding around the detected face
            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.20)

            # Keep expanded crop inside image boundaries
            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(width, x2 + pad_x)
            crop_y2 = min(height, y2 + pad_y)

            # Extract expanded face crop
            crop = image_bgr[
            crop_y1:crop_y2,
            crop_x1:crop_x2
            ]

            if crop.size == 0:
               continue

            # Convert face crop to RGB
            crop_rgb = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB,
            )

            face_crops.append(
                Image.fromarray(crop_rgb)
            )

            face_details.append({
                "face_number": index + 1,
                "box": (x1, y1, x2, y2),
                "detection_score": score,
            })

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"Face {index + 1}: {score:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    annotated_rgb = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB,
    )

    annotated_image = Image.fromarray(
        annotated_rgb
    )

    return annotated_image, face_crops, face_details
