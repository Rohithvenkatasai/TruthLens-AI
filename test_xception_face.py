
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms

from xception import Xception
from xception_config import XCEPTION_CONFIG


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(__file__).resolve().parent / "xception_best.pth"
FACE_PATH = PROJECT_ROOT / "reports" / "detected_face_2.jpg"


# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Loading Xception model...")
print("Device:", device)


# Initialize model
model = Xception(XCEPTION_CONFIG)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

# Remove the backbone prefix
backbone_state = {
    key.replace("backbone.", "", 1): value
    for key, value in checkpoint.items()
}

model.load_state_dict(backbone_state, strict=True)

model.to(device)
model.eval()

print("Model loaded successfully!")


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# Load detected face
image = Image.open(FACE_PATH).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)


# Run prediction
with torch.inference_mode():
    output, features = model(input_tensor)
    probabilities = F.softmax(output, dim=1)[0]


print("\n========== XCEPTION PREDICTION ==========")
print("Input image:", FACE_PATH.name)
print("Output shape:", output.shape)
print("Features shape:", features.shape)

print("\nClass 0 probability:", f"{probabilities[0].item() * 100:.2f}%")
print("Class 1 probability:", f"{probabilities[1].item() * 100:.2f}%")
class_names = ["REAL", "FAKE"]

predicted_class = torch.argmax(probabilities).item()
predicted_label = class_names[predicted_class]
confidence = probabilities[predicted_class].item() * 100

print("\nPredicted class:", predicted_class)
print("Prediction:", predicted_label)
print("Confidence:", f"{confidence:.2f}%")
print("========================================")
