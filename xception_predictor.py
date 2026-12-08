
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "deepfake"

sys.path.insert(0, str(MODEL_DIR))

from xception import Xception
from xception_config import XCEPTION_CONFIG


class XceptionFacePredictor:

    def __init__(self):

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        model_path = MODEL_DIR / "xception_best.pth"

        print("Loading Xception face detector...")

        self.model = Xception(XCEPTION_CONFIG)

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        backbone_state = {
            key.replace("backbone.", "", 1): value
            for key, value in checkpoint.items()
        }

        self.model.load_state_dict(
            backbone_state,
            strict=True
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

        self.class_names = ["REAL", "FAKE"]

        print("Xception loaded successfully!")
        print("Device:", self.device)

    def predict_face(self, face_image):

        if not isinstance(face_image, Image.Image):
            raise TypeError("face_image must be a PIL Image")

        face_image = face_image.convert("RGB")

        input_tensor = (
            self.transform(face_image)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.inference_mode():
            output, features = self.model(input_tensor)

            probabilities = F.softmax(output, dim=1)[0]

        predicted_class = torch.argmax(probabilities).item()

        return {
            "prediction": self.class_names[predicted_class],
            "predicted_class": predicted_class,
            "real_probability": probabilities[0].item() * 100,
            "fake_probability": probabilities[1].item() * 100,
            "confidence": probabilities[predicted_class].item() * 100,
            "device": str(self.device)
        }
