"""Descarga un candidato YOLO; no lo declara válido ni modifica sus etiquetas.

ROBOFLOW_API_KEY se lee del entorno o de getpass. Nunca se guarda en archivos.
"""
import argparse
import getpass
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

from bovino.common import ROOT, read_json, require, sha256, write_json


def extract_safe(archive, destination):
    destination = Path(destination).resolve()
    with ZipFile(archive) as z:
        require(sum(i.file_size for i in z.infolist()) < 2_000_000_000, "El ZIP supera 2 GB")
        for info in z.infolist():
            target = (destination / info.filename.replace("\\", "/")).resolve()
            require(target.is_relative_to(destination), "El ZIP contiene una ruta fuera del destino")
            require((info.external_attr >> 16) & 0o170000 != 0o120000, "No se admiten enlaces simbólicos")
        z.extractall(destination)


def run(candidate, out, zip_path=None, api_key=None):
    """Importar un ZIP local o descargarlo con la clave privada del usuario."""
    require(candidate in (1, 2), "Elige el candidato 1 o 2")
    spec = read_json(ROOT / "configs/detection-sources.json")["sources"][candidate-1]
    out = Path(out).resolve()
    require(not out.exists(), "Usa una carpeta de destino nueva")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent)).resolve()
    try:
        archive = zip_path
        if archive is None:
            key = api_key
            if not key:
                key = os.environ.get("ROBOFLOW_API_KEY")
            if not key:
                key = getpass.getpass("API key de Roboflow (no se guarda): ")
            require(bool(key), "Falta una API key o un ZIP exportado en formato YOLOv8")
            endpoint = f"https://api.roboflow.com/{spec['workspace']}/{spec['project']}/{spec['version']}/yolov8"
            with urlopen(Request(endpoint, headers={"Authorization": f"Bearer {key}"}), timeout=90) as response:
                payload = json.load(response)
            link = payload.get("export", {}).get("link", "")
            require(urlparse(link).scheme == "https", "La exportación aún no está lista o no ofrece un enlace HTTPS")
            archive = stage / "download.zip"
            with urlopen(link, timeout=120) as response, archive.open("wb") as target:
                size = 0
                block = response.read(1024 * 1024)
                while block:
                    size += len(block)
                    require(size < 1_000_000_000, "La descarga supera 1 GB")
                    target.write(block)
                    block = response.read(1024 * 1024)
        extract_safe(archive, stage / "dataset")
        source_info = spec.copy()
        source_info["archive_sha256"] = sha256(archive)
        source_info["status"] = "downloaded_not_reviewed"
        write_json(stage / "source.json", source_info)
        if (stage / "download.zip").exists():
            (stage / "download.zip").unlink()
        # La carpeta temporal y el destino están verificados dentro del mismo padre.
        require(stage.parent == out.parent and not out.exists(), "Destino fuera del directorio previsto")
        # OneDrive/antivirus pueden retener brevemente la carpeta en Windows.
        for attempt in range(4):
            try:
                stage.rename(out)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.3 * (attempt + 1))
        print(f"Descargado/importado en {out / 'dataset'}. Requiere auditoría y revisión de las lesiones.")
    except HTTPError as exc:
        raise RuntimeError(f"Roboflow devolvió HTTP {exc.code}. Comprueba el acceso o importa un ZIP local.") from None
    except Exception as exc:
        # Las excepciones de red pueden incluir URLs firmadas o claves; no imprimirlas.
        raise RuntimeError(f"No se completó la importación ({type(exc).__name__}). No se guardaron credenciales.") from None
    finally:
        if stage.exists():
            require(stage.parent == out.parent and stage.name.startswith(f".{out.name}-"), "Limpieza fuera de la carpeta prevista")
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=int, choices=(1, 2), default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", type=Path, help="Importar un ZIP local sin usar API")
    args = parser.parse_args()
    try:
        run(args.candidate, args.out, zip_path=args.zip)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
