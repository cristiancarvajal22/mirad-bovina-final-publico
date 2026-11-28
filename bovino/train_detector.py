"""Entrenar el detector de lesiones de LSD con transferencia de aprendizaje."""
import argparse
import inspect
from pathlib import Path

import torch
from ultralytics import YOLO, __version__
from ultralytics.engine.trainer import BaseTrainer

from bovino.common import ROOT, read_json, require, sha256, write_json, verify_prepared_data
from bovino.detector_evidence import EvidenceTrainer


def run(data, out, config=ROOT / "configs/training.json"):
    data = Path(data)
    out = Path(out)

    # 1. Leer la configuración y comprobar las cajas revisadas.
    manifest = verify_prepared_data(data, detection=True)
    require(manifest.get("annotation_scope") == "individual_lesions_reviewed",
            "Falta verificar las cajas de lesiones")
    require(not out.exists(), "Usa una carpeta nueva para conservar los resultados anteriores")
    config = read_json(config)
    settings = config["detector"]
    require(settings["image_size"] == 640, "El detector móvil requiere 640 × 640")

    if torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"

    # 2. Cargar una red general y entrenarla con nuestras lesiones.
    model = YOLO(settings["initial_weights"])
    model.train(
        trainer=EvidenceTrainer,
        data=str((data / "data.yaml").resolve()),
        project=str(out.resolve().parent),
        name=out.name,
        exist_ok=False,
        epochs=settings["epochs"],
        imgsz=settings["image_size"],
        batch=settings["batch_size"],
        optimizer=settings["optimizer"],
        lr0=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        patience=settings["patience"],
        seed=config["seed"],
        deterministic=True,
        workers=0,
        device=device,
        amp=False,
        mosaic=0.0,
        mixup=0.0,
        fliplr=0.5,
        degrees=8.0,
        scale=0.2,
        hsv_h=0.01,
        hsv_s=0.15,
        hsv_v=0.15,
        plots=True,
    )

    # 3. Guardar las evidencias del entrenamiento realmente ejecutado.
    framework_code = inspect.getsource(BaseTrainer._do_train)
    (out / "framework_training_source.txt").write_text(framework_code, encoding="utf-8")
    summary = {
        "architecture": "YOLO11n",
        "config": config,
        "initial_weights": settings["initial_weights"],
        "ultralytics": __version__,
        "torch": torch.__version__,
        "manifest_sha256": sha256(data / "manifest.json"),
        "checkpoint_sha256": sha256(out / "weights/best.pt"),
        "source_url": manifest["source_url"],
        "declared_license": manifest["declared_license"],
    }
    write_json(out / "training.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    args = parser.parse_args()
    run(args.data, args.out, args.config)


if __name__ == "__main__":
    main()

