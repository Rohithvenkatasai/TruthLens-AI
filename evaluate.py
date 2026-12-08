
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from model import create_model
from preprocessing import get_transforms


# Select device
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

# Load trained model
checkpoint = torch.load(
    "models/truthlens_finetuned.pth",
    map_location=device,
    weights_only=True
)

model = create_model(num_classes=2, pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()


# Generate predictions
all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu()

        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.tolist())


# Calculate evaluation metrics
accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels, all_predictions, average="macro", zero_division=0
)

recall = recall_score(
    all_labels, all_predictions, average="macro", zero_division=0
)

f1 = f1_score(
    all_labels, all_predictions, average="macro", zero_division=0
)

print("\n========== TRUTHLENS AI EVALUATION ==========")
print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")
print(f"F1 Score:  {f1:.2%}")

# Detailed classification report
report = classification_report(
    all_labels,
    all_predictions,
    target_names=val_dataset.classes,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save report
with open("reports/evaluation_report.txt", "w") as file:
    file.write("TRUTHLENS AI MODEL EVALUATION\n\n")
    file.write(f"Accuracy: {accuracy:.2%}\n")
    file.write(f"Precision: {precision:.2%}\n")
    file.write(f"Recall: {recall:.2%}\n")
    file.write(f"F1 Score: {f1:.2%}\n\n")
    file.write(report)

# Generate confusion matrix
cm = confusion_matrix(all_labels, all_predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=val_dataset.classes
)

display.plot(cmap="Blues", values_format="d")
plt.title("TruthLens AI - Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=300)
plt.show()

print("\nEvaluation completed!")
print("Report saved in reports/evaluation_report.txt")
print("Confusion matrix saved in reports/confusion_matrix.png")
