"""Funciones auxiliares para preparar el entrenamiento y dibujar sus gráficas."""
import random

import numpy as np
import torch

from bovino.common import LABELS, require


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def select_records(records, split):
    selected = []
    for record in records:
        if record["split"] == split:
            selected.append(record)
    return selected


def create_class_weights(records, device):
    """Dar más peso a las clases que tienen menos fotos de entrenamiento."""
    counts = []
    for label in LABELS:
        count = 0
        for record in records:
            if record["label"] == label:
                count = count + 1
        require(count > 0, "Todas las clases deben aparecer en entrenamiento")
        counts.append(count)

    weights = []
    number_of_classes = len(LABELS)
    for count in counts:
        weight = len(records) / (number_of_classes * count)
        weights.append(weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def create_optimizer(model, learning_rate, weight_decay):
    trainable_parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)

    # weight_decay es la regularización que limita el crecimiento de los pesos.
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    return optimizer


def plot_learning_curves(history, output_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = []
    train_loss = []
    val_loss = []
    train_accuracy = []
    val_accuracy = []
    for epoch in history:
        epochs.append(epoch["epoch"])
        train_loss.append(epoch["train_loss"])
        val_loss.append(epoch["val_loss"])
        train_accuracy.append(epoch["train_accuracy"])
        val_accuracy.append(epoch["val_accuracy"])

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    axes[1].plot(epochs, train_accuracy, label="train")
    axes[1].plot(epochs, val_accuracy, label="val")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_file, dpi=160)
    plt.close(figure)
