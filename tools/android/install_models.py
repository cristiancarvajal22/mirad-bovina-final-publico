"""Instalar un paquete validado de Colab en los assets del APK."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bovino.common import LABELS, require


def validate_bundle(contents):
    require(set(contents) == {"metadata.json", "classifier.tflite", "lsd_detector.tflite"}, "Paquete incompleto o con archivos inesperados")
    meta = json.loads(contents["metadata.json"])
    require(meta["schema_version"] == 1 and meta["labels"] == LABELS, "Versión o clases incompatibles")
    require(meta["classifier"]["input_shape"] == [1, 3, 224, 224] and meta["classifier"]["output_shape"] == [1, 5], "Contrato de clasificación inválido")
    require(meta["detector"]["input_shape"] == [1, 3, 640, 640] and meta["detector"]["output_shape"][:2] == [1, 5], "Contrato del detector inválido")
    for task, name in (("classifier", "classifier.tflite"), ("detector", "lsd_detector.tflite")):
        require(meta[task]["file"] == name, "Nombre de modelo inválido")
        require(hashlib.sha256(contents[name]).hexdigest() == meta[task]["sha256"], "La huella de los pesos no coincide")
        require(len(contents[name]) >= 8 and contents[name][4:8] == b"TFL3", "El archivo no es un modelo LiteRT")
    for task in ("classifier", "detector"):
        require(meta["evaluations"][task]["split"] == "test" and meta["evaluations"][task]["samples"] > 0,
                "Falta evaluación final")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="android-models.zip exportado por bovino.export_models")
    parser.add_argument("--replace", action="store_true", help="Reemplazar un paquete previo después de validar el nuevo")
    args = parser.parse_args()
    with ZipFile(args.bundle) as archive:
        require(len(archive.namelist()) == 3, "El ZIP debe contener exactamente tres archivos")
        require(sum(i.file_size for i in archive.infolist()) < 100_000_000, "Paquete demasiado grande")
        contents = {name: archive.read(name) for name in archive.namelist()}
    validate_bundle(contents)
    target = ROOT / "android/app/src/main/assets/models"
    require(args.replace or not (target / "metadata.json").exists(), "Ya hay modelos; usa --replace para cambiarlos")
    # Validar todo ANTES de modificar assets. Evitar rutas proporcionadas por el ZIP.
    target.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        (target / name).write_bytes(data)
    print(f"Instalados dos modelos evaluados en {target}. Compila el APK para incluirlos.")


if __name__ == "__main__":
    main()
