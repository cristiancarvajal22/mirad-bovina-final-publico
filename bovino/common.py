import hashlib
import json
from pathlib import Path

LABELS = ["PielSana", "PielConLSD", "NoValido", "OjoRosado", "OjoSano"]
ARCHIVES = {
    "PielSana-samples.zip": "PielSana",
    "PielConLSD-samples.zip": "PielConLSD",
    "NoValida-samples.zip": "NoValido",
    "OjoRosado-samples.zip": "OjoRosado",
    "OjoSano-samples.zip": "OjoSano",
}
ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_prepared_data(root, detection=False):
    """Verifica los archivos derivados, no solo la huella del ZIP original."""
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    for row in manifest["records"]:
        path = (root / row["prepared_path" if detection else "path"]).resolve()
        require(path.is_relative_to(root), "El manifiesto apunta fuera del dataset")
        require(sha256(path) == row["prepared_sha256"], f"Cambió una imagen preparada: {path.name}")
        if detection:
            label = root / row["split"] / "labels" / (row["id"] + ".txt")
            require(sha256(label) == row["prepared_label_sha256"], f"Cambió una anotación preparada: {label.name}")
    return manifest

