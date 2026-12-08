
from pathlib import Path
import sys
import json
import csv

import torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "test"
MODEL_DIR = PROJECT_ROOT / "models" / "deepfake"
CHECKPOINT_PATH = MODEL_DIR / "xception_best.pth"
REPORT_DIR = PROJECT_ROOT / "reports"

sys.path.insert(0, str(PROJECT_ROOT))

from models.deepfake.xception_config import XCEPTION_CONFIG
from models.deepfake.xception import Xception

# Device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Evaluation device:", DEVICE)

# Class mapping: 0 = REAL, 1 = FAKE
CLASS_NAMES = ["REAL", "FAKE"]

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
    ),
])


def load_model():
    model = Xception(XCEPTION_CONFIG)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = {
        key.replace("backbone.", "", 1): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()

    return model


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    model = load_model()

    y_true = []
    y_pred = []

    misclassified = []
    skipped_images = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        folder = DATASET_DIR / class_name.lower()

        if not folder.exists():
            raise FileNotFoundError(folder)

        files = sorted(
            path for path in folder.iterdir()
            if path.suffix.lower() in
            [".png", ".jpg", ".jpeg", ".webp"]
        )

        print(f"\nEvaluating {class_name}: {len(files)} images")

        for index, image_path in enumerate(files):
            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    tensor = transform(image).unsqueeze(0).to(DEVICE)
                    
                with torch.inference_mode():
                    output, features = model(tensor)

                    probabilities = torch.softmax(output, dim=1)[0]

                    prediction = torch.argmax(
                        probabilities
                    ).item()

                    confidence = probabilities[prediction].item()

                    real_probability = probabilities[0].item()
                    fake_probability = probabilities[1].item()

                y_true.append(class_id)
                y_pred.append(prediction)

                # Save incorrectly classified images
                if prediction != class_id:
                    misclassified.append({
                        "filename": image_path.name,
                        "relative_path": str(
                            image_path.relative_to(PROJECT_ROOT)
                        ),
                        "actual_label": CLASS_NAMES[class_id],
                        "predicted_label": CLASS_NAMES[prediction],
                        "confidence": round(confidence, 6),
                        "real_probability": round(
                            real_probability, 6
                        ),
                        "fake_probability": round(
                            fake_probability, 6
                        ),
                    })

            except Exception as error:
                skipped_images.append({
                    "filename": image_path.name,
                    "actual_label": class_name,
                    "error": str(error),
                })

                print("Skipped:", image_path.name, error)

            if (index + 1) % 100 == 0:
                print(f"Processed {index + 1}/{len(files)}")

    if not y_true:
        raise RuntimeError("No images were evaluated.")

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    # Print results
    print("\n========== XCEPTION EVALUATION ==========")
    print("Images evaluated:", len(y_true))
    print("Misclassified images:", len(misclassified))
    print("Skipped images:", len(skipped_images))

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    print("Confusion Matrix:")
    print(matrix)

    # Save evaluation JSON
    results = {
        "images_evaluated": len(y_true),
        "misclassified_images": len(misclassified),
        "skipped_images": len(skipped_images),
        "accuracy": accuracy,
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": f1,
        "confusion_matrix": matrix.tolist(),
        "class_order": CLASS_NAMES,
    }

    with open(
        REPORT_DIR / "xception_evaluation.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4)

    # Save misclassified image details
    misclassified_path = REPORT_DIR / "xception_misclassified.csv"

    with open(
        misclassified_path,
        "w",
        newline="",
    ) as file:

        fieldnames = [
            "filename",
            "relative_path",
            "actual_label",
            "predicted_label",
            "confidence",
            "real_probability",
            "fake_probability",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(misclassified)

    # Save skipped image details
    skipped_path = REPORT_DIR / "xception_skipped_images.json"

    with open(skipped_path, "w") as file:
        json.dump(skipped_images, file, indent=4)

    # Generate confusion matrix
    plt.figure(figsize=(7, 5))

    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Xception Confusion Matrix")
    plt.colorbar()

    plt.xticks([0, 1], CLASS_NAMES)
    plt.yticks([0, 1], CLASS_NAMES)

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black",
            )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "xception_confusion_matrix.png",
        dpi=300,
    )

    plt.close()

    print("\nEvaluation reports saved in:", REPORT_DIR)
    print("Misclassified images:", misclassified_path)
    print("Skipped image details:", skipped_path)


if __name__ == "__main__":
    main()
