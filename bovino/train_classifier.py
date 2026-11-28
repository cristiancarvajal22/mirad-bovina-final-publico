"""Entrenar el clasificador paso a paso con Python y PyTorch.

Lee learning_step, train_epoch, validate_epoch y run, en ese orden.
"""
import argparse
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bovino.common import LABELS, ROOT, new_directory, read_json, require
from bovino.common import sha256, write_json, verify_prepared_data
from bovino.models import classifier, image_transform
from bovino.training_helpers import choose_device, create_class_weights, create_optimizer
from bovino.training_helpers import plot_learning_curves, select_records, set_seed


class Images(Dataset):
    """Estos tres métodos permiten a PyTorch leer las fotos por lotes."""

    def __init__(self, root, records, training=False):
        self.root = Path(root)
        self.records = records
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = self.root / record["path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        label_number = LABELS.index(record["label"])
        return tensor, label_number


def first_trainable_parameter(model):
    for parameter in model.parameters():
        if parameter.requires_grad:
            return parameter
    raise ValueError("La red no tiene parámetros habilitados para entrenar")


def learning_step(model, images, targets, loss_fn, optimizer):
    """Aprender con un lote y comprobar que los pesos cambiaron."""
    # Guardar una copia de un peso para compararlo después de aprender.
    parameter = first_trainable_parameter(model)
    weights_before = parameter.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    predictions = model(images)          # 1. FORWARD: hacer una predicción.
    loss = loss_fn(predictions, targets) # 2. ERROR: compararla con la etiqueta real.
    loss.backward()                     # 3. BACKWARD: calcular los gradientes.

    gradient_norm = float(parameter.grad.detach().norm())
    optimizer.step()                    # 4. ACTUALIZAR los pesos con AdamW.

    weight_change = parameter.detach() - weights_before
    loss_value = float(loss.detach())
    evidence = {
        "loss": loss_value,
        "gradient_norm": gradient_norm,
        "weight_change_norm": float(weight_change.norm()),
        "input_shape": list(images.shape),
        "output_shape": list(predictions.shape),
        "normalized_input_min": float(images.min()),
        "normalized_input_max": float(images.max()),
    }
    return predictions.detach(), loss_value, evidence


def train_epoch(model, batches, device, loss_fn, optimizer, train_base):
    model.train()
    if not train_base:
        # La base congelada mantiene sus estadísticas de BatchNorm.
        model.features.eval()

    total_loss = 0.0
    correct = 0
    samples = 0
    first_evidence = None
    for batch_number, batch in enumerate(batches):
        images, targets = batch
        images = images.to(device)
        targets = targets.to(device)

        predictions, loss, evidence = learning_step(model, images, targets, loss_fn, optimizer)
        predicted_labels = predictions.argmax(dim=1)
        correct = correct + int((predicted_labels == targets).sum())
        total_loss = total_loss + loss * len(targets)
        samples = samples + len(targets)
        if batch_number == 0:
            first_evidence = evidence

    result = {
        "loss": total_loss / samples,
        "accuracy": correct / samples,
    }
    return result, first_evidence


def validate_epoch(model, batches, device, loss_fn):
    model.eval()
    total_loss = 0.0
    correct = 0
    samples = 0

    # Validar hace predicciones, pero no calcula gradientes ni cambia pesos.
    with torch.no_grad():
        for images, targets in batches:
            images = images.to(device)
            targets = targets.to(device)
            predictions = model(images)
            loss = loss_fn(predictions, targets)

            predicted_labels = predictions.argmax(dim=1)
            correct = correct + int((predicted_labels == targets).sum())
            total_loss = total_loss + float(loss) * len(targets)
            samples = samples + len(targets)

    result = {
        "loss": total_loss / samples,
        "accuracy": correct / samples,
    }
    return result


def run(data, out, config=ROOT / "configs/training.json"):
    """Preparar los datos, entrenar en dos etapas y guardar los resultados."""
    data = Path(data)
    config = read_json(config)
    manifest = verify_prepared_data(data)
    require(manifest["labels"] == LABELS, "Las clases del dataset no coinciden")
    require(manifest.get("review_sha256"), "Primero revisa y prepara las imágenes")
    out = new_directory(out)

    # 1. Preparar los lotes de entrenamiento y validación.
    set_seed(config["seed"])
    device = choose_device()
    settings = config["classifier"]
    require(settings["image_size"] == 224, "El clasificador móvil requiere 224 × 224")
    train_records = select_records(manifest["records"], "train")
    val_records = select_records(manifest["records"], "val")
    require(train_records and val_records, "Faltan entrenamiento o validación")

    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    train_images = Images(data, train_records, training=True)
    val_images = Images(data, val_records, training=False)
    train_batches = DataLoader(train_images, batch_size=settings["batch_size"], shuffle=True,
                               num_workers=0, generator=generator)
    val_batches = DataLoader(val_images, batch_size=settings["batch_size"], num_workers=0)

    # 2. Crear la red y la función que mide el error.
    model = classifier(pretrained=True, dropout=settings["dropout"])
    model = model.to(device)
    class_weights = create_class_weights(train_records, device)
    train_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    val_loss_fn = nn.CrossEntropyLoss()

    # 3. Aprender primero la salida nueva y después ajustar toda la red.
    stages = [
        {"name": "head", "epochs": settings["head_epochs"], "lr": settings["head_lr"], "train_base": False},
        {"name": "fine_tune", "epochs": settings["fine_tune_epochs"], "lr": settings["fine_tune_lr"], "train_base": True},
    ]
    history = []
    gradients = []
    best_loss = float("inf")
    best_epoch = 0
    started = time.time()
    manifest_hash = sha256(data / "manifest.json")

    for stage in stages:
        for parameter in model.features.parameters():
            parameter.requires_grad = stage["train_base"]
        optimizer = create_optimizer(model, stage["lr"], settings["weight_decay"])
        epochs_without_improvement = 0

        for stage_epoch in range(stage["epochs"]):
            train_result, evidence = train_epoch(model, train_batches, device, train_loss_fn,
                                                 optimizer, stage["train_base"])
            val_result = validate_epoch(model, val_batches, device, val_loss_fn)
            epoch_number = len(history) + 1
            epoch = {
                "epoch": epoch_number,
                "stage": stage["name"],
                "stage_epoch": stage_epoch + 1,
                "train_loss": train_result["loss"],
                "train_accuracy": train_result["accuracy"],
                "val_loss": val_result["loss"],
                "val_accuracy": val_result["accuracy"],
                "lr": stage["lr"],
            }
            history.append(epoch)
            evidence["stage"] = stage["name"]
            evidence["epoch"] = epoch_number
            evidence["lr"] = stage["lr"]
            gradients.append(evidence)

            checkpoint = {
                "state_dict": model.state_dict(),
                "labels": LABELS,
                "config": config,
                "epoch": epoch_number,
                "manifest_sha256": manifest_hash,
            }
            last_checkpoint = checkpoint.copy()
            last_checkpoint["optimizer"] = optimizer.state_dict()
            torch.save(last_checkpoint, out / "last.pt")

            # Parada temprana: escoger por validación, nunca por prueba.
            if val_result["loss"] < best_loss:
                best_loss = val_result["loss"]
                best_epoch = epoch_number
                epochs_without_improvement = 0
                torch.save(checkpoint, out / "best.pt")
            else:
                epochs_without_improvement = epochs_without_improvement + 1

            write_json(out / "history.json", history)
            write_json(out / "gradients.json", gradients)
            print(epoch, flush=True)
            if epochs_without_improvement >= settings["patience"]:
                break

        best_checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best_checkpoint["state_dict"])

    # 4. Guardar la información para evaluar y exportar al celular.
    summary = {
        "architecture": "MobileNetV3 Small",
        "initial_weights": "ImageNet IMAGENET1K_V1",
        "config": config,
        "best_epoch": best_epoch,
        "manifest_sha256": manifest_hash,
        "seconds": time.time() - started,
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "class_weights": class_weights.cpu().tolist(),
        "checkpoint_sha256": sha256(out / "best.pt"),
        "label_review": manifest.get("label_review", {}),
    }
    write_json(out / "training.json", summary)
    plot_learning_curves(history, out / "learning_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    args = parser.parse_args()
    run(args.data, args.out, args.config)


if __name__ == "__main__":
    main()

