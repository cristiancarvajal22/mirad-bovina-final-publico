"""Recuperar las mismas imágenes preparadas leyendo cinco ZIP, no miles de archivos de Drive."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

from bovino.common import ARCHIVES, read_json, require, sha256, verify_prepared_data
from bovino.data import decoded


def restore_classification(manifest_path, archives, out):
    manifest_path, archives, out = Path(manifest_path), Path(archives), Path(out).resolve()
    manifest = read_json(manifest_path)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        require(sha256(out / "manifest.json") == sha256(manifest_path), "La copia pertenece a otra partición")
        verify_prepared_data(out)
        return out

    for archive in sorted({row["archive"] for row in manifest["records"]}):
        require(archive in ARCHIVES, "Archivo original no reconocido")
        print("Recuperando", archive, flush=True)
        with ZipFile(archives / archive) as package:
            for row in manifest["records"]:
                if row["archive"] != archive:
                    continue
                raw = package.read(row["member"])
                require(hashlib.sha256(raw).hexdigest() == row["file_sha256"], "Una foto original cambió")
                target = (out / row["path"]).resolve()
                require(target.is_relative_to(out), "Ruta de imagen fuera del dataset")
                target.parent.mkdir(parents=True, exist_ok=True)
                decoded(raw).save(target, quality=95)
                require(sha256(target) == row["prepared_sha256"], "La imagen recuperada no coincide con la entrenada")
    (out / "manifest.json").write_bytes(manifest_path.read_bytes())
    verify_prepared_data(out)
    return out
