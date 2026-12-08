
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from model import create_model
from preprocessing import get_transforms


# Device selection
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# Load validation dataset
_, val_transform = get_transforms()

val_dataset = ImageFolder(
    "data/split/val",
    transform=val_transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

class_names = [
    name for name, index
    in sorted(
        val_dataset.class_to_idx.items(),
        key=lambda item: item[1]
    )
]

print("Validation images:", len(val_dataset))
print("Class mapping:", val_dataset.class_to_idx)


# Model checkpoints
model_paths = [
    "models/truthlens_baseline.pth",
    "models/truthlens_mobilenetv3.pth",
    "models/truthlens_finetuned.pth",
]

results = []

Path("reports").mkdir(exist_ok=True)

report_path = Path("reports/checkpoint_comparison.txt")

with report_path.open("w") as report:

    report.write("TRUTHLENS AI - MODEL COMPARISON\n")
    report.write("=" * 50 + "\n")

    for model_path in model_paths:

        print("\nEvaluating:", model_path)

        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )

        if checkpoint["class_to_idx"] != val_dataset.class_to_idx:
            raise ValueError(
                f"Class mapping mismatch: {model_path}"
            )

        model = create_model(
            num_classes=2,
            pretrained=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(device)
        model.eval()

        all_labels = []
        all_predictions = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)

                outputs = model(images)

                predictions = outputs.argmax(dim=1)

                all_predictions.extend(
                    predictions.cpu().tolist()
                )

                all_labels.extend(labels.tolist())

        accuracy = accuracy_score(
            all_labels, all_predictions
        )

        precision = precision_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )

        cm = confusion_matrix(
            all_labels,
            all_predictions,
            labels=[0, 1]
        )

        print("Accuracy:", f"{accuracy:.2%}")
        print("Precision:", f"{precision:.2%}")
        print("Recall:", f"{recall:.2%}")
        print("F1 Score:", f"{f1:.2%}")
        print("Confusion Matrix:\n", cm)

        model_name = Path(model_path).stem

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        report.write(f"\nMODEL: {model_name}\n")
        report.write(f"Accuracy: {accuracy:.2%}\n")
        report.write(f"Precision: {precision:.2%}\n")
        report.write(f"Recall: {recall:.2%}\n")
        report.write(f"F1 Score: {f1:.2%}\n")

        report.write("\nConfusion Matrix:\n")
        report.write(str(cm) + "\n")

        report.write("\nClassification Report:\n")
        report.write(
            classification_report(
                all_labels,
                all_predictions,
                labels=[0, 1],
                target_names=class_names,
                zero_division=0
            )
        )

        del model
        del checkpoint

    report.write("\n\nFINAL MODEL COMPARISON\n")

    results.sort(
        key=lambda x: x["f1"],
        reverse=True
    )

    for result in results:

        line = (
            f'{result["model"]}: '
            f'Accuracy={result["accuracy"]:.2%}, '
            f'Precision={result["precision"]:.2%}, '
            f'Recall={result["recall"]:.2%}, '
            f'F1={result["f1"]:.2%}'
        )

        print(line)
        report.write(line + "\n")

    report.write(
        "\nNote: Results are based on the existing "
        "40-image validation dataset.\n"
    )

print("\nComparison completed!")
print("Report saved:", report_path)
