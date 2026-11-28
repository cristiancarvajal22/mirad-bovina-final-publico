"""Evaluación final independiente: no modifica pesos ni ajusta umbrales con test."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from bovino.common import LABELS, new_directory, read_json, require, sha256, write_json, verify_prepared_data
from bovino.models import classifier
from bovino.train_classifier import Images
from bovino.training_helpers import select_records


def evaluate_classifier(checkpoint, data, out):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(saved["manifest_sha256"] == sha256(data / "manifest.json"), "El checkpoint pertenece a otra partición")
    manifest = verify_prepared_data(data)
    rows = select_records(manifest["records"], "test")
    require(rows, "Falta prueba independiente")
    model = classifier(dropout=saved["config"]["classifier"]["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    predicted = []
    actual = []
    scores = []
    with torch.no_grad():
        for images, labels in DataLoader(Images(data, rows), batch_size=32):
            probabilities = model(images).softmax(1)
            predicted += probabilities.argmax(1).tolist()
            actual += labels.tolist()
            scores += probabilities.tolist()
    report = classification_report(actual, predicted, labels=list(range(5)), target_names=LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=list(range(5))).tolist()
    write_json(out / "evaluation.json", {"task": "classification", "split": "test", "samples": len(rows),
        "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(data / "manifest.json"),
        "metrics": report, "confusion_matrix": matrix,
        "label_review": manifest.get("label_review", {}),
        "limitation": manifest.get("independence", "Evaluación interna")})
    predictions = []
    for index in range(len(rows)):
        prediction = {
            "id": rows[index]["id"],
            "actual": LABELS[actual[index]],
            "predicted": LABELS[predicted[index]],
            "scores": scores[index],
        }
        predictions.append(prediction)
    write_json(out / "predictions.json", predictions)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    figure, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(np.array(matrix), display_labels=LABELS).plot(ax=ax, xticks_rotation=35, colorbar=False)
    figure.tight_layout()
    figure.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    return report


def run(task, checkpoint, data, out):
    """Evaluar el clasificador o el detector con las imágenes de prueba."""
    require(task in ("classifier", "detector"), "Elige classifier o detector")
    checkpoint = Path(checkpoint)
    data = Path(data)
    out = new_directory(out)
    if task == "classifier":
        print(evaluate_classifier(checkpoint, data, out))
    else:
        from ultralytics import YOLO
        manifest = verify_prepared_data(data, detection=True)
        training = read_json(checkpoint.parent.parent / "training.json")
        require(training["manifest_sha256"] == sha256(data / "manifest.json"), "La partición cambió")
        metrics = YOLO(checkpoint).val(data=str((data / "data.yaml").resolve()), split="test",
            imgsz=training["config"]["detector"]["image_size"], project=str(out), name="plots", plots=True,
            device="cpu", workers=0)
        test_records = select_records(manifest["records"], "test")
        write_json(out / "evaluation.json", {"task": "detection", "split": "test",
            "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(data / "manifest.json"),
            "samples": len(test_records),
            "metrics": {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
                        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr)}})
        print(metrics.results_dict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("classifier", "detector"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.task, args.checkpoint, args.data, args.out)


if __name__ == "__main__":
    main()
