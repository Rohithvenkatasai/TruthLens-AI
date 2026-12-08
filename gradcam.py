
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from predict import model, device, val_transform


def generate_gradcam(image_input):
    """
    Generate a Grad-CAM heatmap for the predicted class.

    Returns:
        original_image: Original RGB image
        heatmap_image: Grad-CAM heatmap
        overlay_image: Heatmap blended with original image
        prediction: Predicted class
        confidence: Prediction confidence percentage
    """

    # Load image
    if isinstance(image_input, Image.Image):
        original_image = image_input.convert("RGB")

    elif isinstance(image_input, (str, Path)):
        original_image = Image.open(image_input).convert("RGB")

    else:
        if hasattr(image_input, "seek"):
            image_input.seek(0)

        original_image = Image.open(image_input).convert("RGB")

    # Prepare model input
    input_tensor = val_transform(original_image).unsqueeze(0).to(device)

    # Store activations and gradients
    activations = {}
    gradients = {}

    # MobileNetV3-Small final feature layer
    target_layer = model.features[-1]

    def forward_hook(module, input_data, output):
        activations["value"] = output

        output.register_hook(
            lambda grad: gradients.update({"value": grad})
        )

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad()

        with torch.enable_grad():

            output = model(input_tensor)

            probabilities = torch.softmax(output, dim=1)

            predicted_index = int(
                torch.argmax(probabilities, dim=1).item()
            )

            score = output[0, predicted_index]

            # Calculate gradients
            score.backward()

            # Get activations and gradients
            feature_maps = activations["value"]
            feature_gradients = gradients["value"]

            # Average gradients to obtain channel weights
            weights = feature_gradients.mean(
                dim=(2, 3),
                keepdim=True,
            )

            # Weighted combination of feature maps
            cam = (weights * feature_maps).sum(dim=1)

            # Apply ReLU
            cam = F.relu(cam)

            # Resize heatmap to original image dimensions
            cam = F.interpolate(
                cam.unsqueeze(1),
                size=(original_image.height, original_image.width),
                mode="bilinear",
                align_corners=False,
            )

            cam = cam.squeeze().detach().cpu().numpy()

            # Normalize heatmap
            cam = cam - cam.min()

            if cam.max() > 0:
                cam = cam / cam.max()

            # Convert to 8-bit image
            heatmap_array = np.uint8(cam * 255)

            # Create heatmap using OpenCV
            import cv2

            heatmap = cv2.applyColorMap(
                heatmap_array,
                cv2.COLORMAP_JET,
            )

            heatmap = cv2.cvtColor(
                heatmap,
                cv2.COLOR_BGR2RGB,
            )

            heatmap_image = Image.fromarray(heatmap)

            # Blend original image and heatmap
            overlay_image = Image.blend(
                original_image,
                heatmap_image,
                alpha=0.4,
            )

            # Prediction details
            class_names = ["fake", "real"]

            prediction = class_names[predicted_index]

            confidence = (
                probabilities[0, predicted_index].item() * 100
            )

            return (
                original_image,
                heatmap_image,
                overlay_image,
                prediction,
                confidence,
            )

    finally:
        hook.remove()
        model.zero_grad()
