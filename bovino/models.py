"""Arquitectura y preprocesamiento idénticos para entrenamiento e inferencia."""
import torch.nn as nn
from torchvision import models, transforms

from bovino.common import LABELS

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def classifier(pretrained=False, dropout=.2):
    """Crear la red y cambiar su salida para reconocer cinco clases."""
    if pretrained:
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = models.mobilenet_v3_small(weights=weights, dropout=dropout)

    # [-1] significa «la última capa».
    input_features = model.classifier[-1].in_features
    number_of_classes = len(LABELS)
    model.classifier[-1] = nn.Linear(input_features, number_of_classes)
    return model


def image_transform(training=False):
    operations = []
    operations.append(transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR))
    if training:
        # Los aumentos se aplican solamente al entrenamiento.
        operations.append(transforms.RandomHorizontalFlip())
        operations.append(transforms.RandomRotation(8, fill=127))
        operations.append(transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.1))

    # ToTensor convierte los píxeles a números entre 0 y 1.
    operations.append(transforms.ToTensor())
    operations.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(operations)

