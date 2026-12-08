import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from xception import Xception
from xception_config import XCEPTION_CONFIG

MODEL_PATH = Path("models/deepfake/xception_best.pth")

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Loading Xception model...")

model = Xception(XCEPTION_CONFIG)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

# Remove the "backbone." prefix from checkpoint keys
backbone_state = {
    key.replace("backbone.", "", 1): value
    for key, value in checkpoint.items()
}

# Load the pretrained weights
model.load_state_dict(backbone_state, strict=True)
model.to(device)
model.eval()

print("Model loaded successfully!")
print("Device:", device)

dummy_input = torch.randn(1, 3, 299, 299).to(device)

with torch.inference_mode():
    output, features = model(dummy_input)

print("Output shape:", output.shape)
print("Features shape:", features.shape)