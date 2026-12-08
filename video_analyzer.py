
import cv2
import tempfile
import os

from pathlib import Path
from PIL import Image

from predict import predict_image


def analyze_video(video_file, frame_interval=2, max_frames=20):
    """
    Extract and analyze video frames using the existing image classifier.

    Args:
        video_file: Uploaded video file or video path.
        frame_interval: Analyze one frame every N seconds.
        max_frames: Maximum number of frames to analyze.

    Returns:
        Dictionary containing frame predictions and summary.
    """

    results = []
    temp_video_path = None
    cap = None

    try:
        # Save uploaded video temporarily
        if hasattr(video_file, "read"):
            suffix = Path(
                getattr(video_file, "name", "video.mp4")
            ).suffix or ".mp4"

            video_file.seek(0)

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix,
            ) as temp_file:
                temp_file.write(video_file.read())
                temp_video_path = temp_file.name

        else:
            temp_video_path = str(video_file)

        # Open video
        cap = cv2.VideoCapture(temp_video_path)

        if not cap.isOpened():
            raise ValueError(
                "Unable to open video. Please upload a valid video."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video information.")

        duration = total_frames / fps

        frame_step = max(1, int(fps * frame_interval))

        frame_number = 0
        analyzed_count = 0

        while analyzed_count < max_frames:

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

            success, frame = cap.read()

            if not success:
                break

            # Convert OpenCV BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            pil_image = Image.fromarray(rgb_frame)

            # Predict frame
            prediction_result = predict_image(pil_image)

            results.append({
                "frame_number": frame_number,
                "timestamp": round(frame_number / fps, 2),
                "prediction": prediction_result["prediction"],
                "confidence": prediction_result["confidence"],
                "real_probability": prediction_result["probabilities"]["real"],
                "fake_probability": prediction_result["probabilities"]["fake"],
                "image": pil_image,
            })

            analyzed_count += 1
            frame_number += frame_step

        if not results:
            raise ValueError("No frames could be extracted from this video.")

        fake_count = sum(
            1 for item in results
            if item["prediction"] == "fake"
        )

        real_count = len(results) - fake_count

        fake_percentage = fake_count / len(results) * 100
        real_percentage = real_count / len(results) * 100

        return {
            "duration": round(duration, 2),
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "analyzed_frames": len(results),
            "real_frames": real_count,
            "fake_frames": fake_count,
            "real_percentage": round(real_percentage, 2),
            "fake_percentage": round(fake_percentage, 2),
            "results": results,
            "summary": (
                "More frames classified as FAKE"
                if fake_count > real_count
                else "More frames classified as REAL"
                if real_count > fake_count
                else "Equal REAL and FAKE frame counts"
            ),
        }

    finally:
        if cap is not None:
            cap.release()

        if temp_video_path and hasattr(video_file, "read"):
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
