"""Continuar el experimento guardado: detector, prueba y exportación Android.

Ejecutar en Colab, después de subir detector-continuacion.zip e instalar requisitos.
No vuelve a entrenar ni cambia la partición del clasificador guardado.
"""
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bovino.common import ARCHIVES, read_json, require, sha256, verify_prepared_data
from bovino.restore_data import restore_classification


def run(project, work):
    project, work = Path(project), Path(work)
    output = work / "runs/experimento_001"
    detector_output = output / "detector-final"
    detector_test = output / "detector-final-test"
    export_output = output / "export-final"
    require((output / "classifier/best.pt").is_file(), "Falta el clasificador ya entrenado en Drive")
    classification = work / "classification"
    detection = project / "detection"
    cls_manifest = read_json(classification / "manifest.json")
    det_manifest = verify_prepared_data(detection, detection=True)
    require(det_manifest["classification_manifest_sha256"] == sha256(classification / "manifest.json"),
            "La división del detector pertenece a otro clasificador")

    # Leer imágenes desde el disco rápido de Colab.
    local_root = Path("/content/mirada-training-data")
    local_root.mkdir(exist_ok=True)
    local_classification = local_root / ("classification-restored-" + sha256(classification / "manifest.json")[:12])
    if not (local_classification / "manifest.json").exists():
        local_archives = local_root / "original-zips"
        local_archives.mkdir(exist_ok=True)
        for name in ARCHIVES:
            print("Copiando ZIP original:", name, flush=True)
            shutil.copy2(work / "inputs" / name, local_archives / name)
        restore_classification(classification / "manifest.json", local_archives, local_classification)
    else:
        verify_prepared_data(local_classification)
    specification = yaml.safe_load((detection / "data.yaml").read_text())
    specification["path"] = str(detection.resolve())
    (detection / "data.yaml").write_text(yaml.safe_dump(specification, sort_keys=False))
    print("Clasificador:", len(cls_manifest["records"]), "Detector:", len(det_manifest["records"]))

    # El modelo inicial aprende con nuestras cajas: forward, backward y AdamW.
    if not (detector_output / "training.json").exists():
        require(torch.cuda.is_available(), "Conecta una GPU T4 antes de entrenar el detector")
        if detector_output.exists():
            number = 1
            previous = output / f"detector-incompleto-{number:03d}"
            while previous.exists():
                number += 1
                previous = output / f"detector-incompleto-{number:03d}"
            detector_output.rename(previous)
            print("Intento anterior conservado en:", previous, flush=True)
        from bovino.train_detector import run as train
        train(detection, detector_output, project / "configs/training.json")
    if not (detector_test / "evaluation.json").exists():
        from bovino.evaluate import run as evaluate
        evaluate("detector", detector_output / "weights/best.pt", detection, detector_test)
    print(read_json(detector_test / "evaluation.json"))

    # Conservar la partición y el paquete antes de convertir.
    shutil.copy2(detection / "manifest.json", output / "detection-manifest.json")
    if not (export_output / "android-models.zip").exists():
        from bovino.export_models import run as export
        export(output / "classifier/best.pt", detector_output / "weights/best.pt",
               output / "classifier-test/evaluation.json", detector_test / "evaluation.json",
               local_classification, detection, export_output)
    print("Modelos Android:", export_output / "android-models.zip")
    return export_output / "android-models.zip"


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
