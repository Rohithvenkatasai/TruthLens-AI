
import torch
from pathlib import Path
from PIL import Image

from model import create_model
from preprocessing import get_transforms


# ---------------- DEVICE ----------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


device = get_device()


# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("models/truthlens_finetuned.pth")


# ---------------- MODEL LOADING ----------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    class_to_idx = checkpoint["class_to_idx"]

    if set(class_to_idx.keys()) != {"fake", "real"}:
        raise ValueError(
            f"Unexpected class mapping: {class_to_idx}"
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

    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    return model, idx_to_class


# Load once when this module is imported
model, idx_to_class = load_model()


# ---------------- PREPROCESSING ----------------

_, val_transform = get_transforms()


# ---------------- PREDICTION ----------------

def predict_image(image_input):

    """
    Predict whether an image is classified as real or fake.

    Accepts:
    - Image file path
    - PIL Image
    - Streamlit uploaded file
    """

    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")

    elif hasattr(image_input, "seek"):
        image_input.seek(0)
        image = Image.open(image_input).convert("RGB")

    else:
        image = Image.open(image_input).convert("RGB")

    image_tensor = (
        val_transform(image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    probability_dict = {
        idx_to_class[index]: float(probabilities[index].item())
        for index in idx_to_class
    }

    predicted_index = int(
        probabilities.argmax().item()
    )

    predicted_class = idx_to_class[predicted_index]

    confidence = (
        probability_dict[predicted_class] * 100
    )

    result = {
        "prediction": predicted_class,
        "confidence": confidence,
        "probabilities": {
            "real": probability_dict["real"] * 100,
            "fake": probability_dict["fake"] * 100,
        },
        "device": str(device),
    }

    return result


# ---------------- COMMAND LINE TEST ----------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image_path",
        help="Path to image"
    )

    args = parser.parse_args()

    result = predict_image(args.image_path)

    print("\n===== TRUTHLENS AI RESULT =====")
    print("Prediction:", result["prediction"].upper())
    print("Confidence:", f'{result["confidence"]:.2f}%')
    print("Real probability:", f'{result["probabilities"]["real"]:.2f}%')
    print("Fake probability:", f'{result["probabilities"]["fake"]:.2f}%')
    print("Device:", result["device"])
