
import torch
import torch.nn as nn

from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from model import create_model
from preprocessing import get_transforms


# ---------------- CONFIGURATION ----------------
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 0.0001

# ---------------- DEVICE ----------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# ---------------- DATASET ----------------
train_transform, val_transform = get_transforms()

train_dataset = ImageFolder(
    "data/split/train",
    transform=train_transform
)

val_dataset = ImageFolder(
    "data/split/val",
    transform=val_transform
)

print("Class mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- MODEL ----------------
model = create_model(
    num_classes=2,
    pretrained=True
)

# Freeze all feature layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Unfreeze the final 3 feature blocks
for layer in list(model.features.children())[-3:]:
    for parameter in layer.parameters():
        parameter.requires_grad = True

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    filter(
        lambda parameter: parameter.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)


# ---------------- TRAINING ----------------
best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    # ---------------- VALIDATION ----------------
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

    train_accuracy = train_correct / train_total
    validation_accuracy = val_correct / val_total

    average_train_loss = train_loss / train_total
    average_val_loss = val_loss / val_total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {average_train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.2%} "
        f"Val Loss: {average_val_loss:.4f} "
        f"Val Accuracy: {validation_accuracy:.2%}"
    )

    # Save the best model based on validation loss
    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
            },
            "models/truthlens_finetuned.pth"
        )

        print("Best model saved!")


print("\nFine-tuning completed!")
print("Best model saved to models/truthlens_finetuned.pth")
