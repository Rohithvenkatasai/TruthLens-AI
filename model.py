import torch.nn as nn
from torchvision import models


def create_model(num_classes=2, pretrained=True):
    """
    Create a MobileNetV3-Small model for real/fake image classification.
    """

    weights = (
        models.MobileNet_V3_Small_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.mobilenet_v3_small(weights=weights)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        num_classes
    )

    return model
