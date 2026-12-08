import argparse
import torch
from PIL import Image

from model import create_model
from preprocessing import get_transforms


# Select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# Load model
checkpoint = torch.load(
    "models/truthlens_finetuned.pth",
    map_location=device,
    weights_only=True,
)

model = create_model(num_classes=2, pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

class_to_idx = checkpoint["class_to_idx"]
idx_to_class = {value: key for key, value in class_to_idx.items()}

_, val_transform = get_transforms()


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_index = probabilities.argmax(dim=1).item()
    predicted_class = idx_to_class[predicted_index]
    confidence = probabilities[0][predicted_index].item() * 100

    print("\n--- TruthLens AI Prediction ---")
    print(f"Prediction: {predicted_class.upper()}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Device: {device}")
    return predicted_class, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="Path to the image")
    args = parser.parse_args()

    predict_image(args.image_path)