"""Empaquetar código para Colab; opcionalmente incluir tus cinco ZIP originales."""
import argparse
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bovino.common import ARCHIVES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, help="Incluir los cinco ZIP para subirlos junto al código")
    args = parser.parse_args()
    out = ROOT / "dist/mirada-bovina-colab.zip"
    out.parent.mkdir(exist_ok=True)
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for folder in ("bovino", "configs", "contracts", "tests", "notebooks", "tools", "docs"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    z.write(path, path.relative_to(ROOT).as_posix())
        for name in ("requirements-colab.txt", "requirements-training.txt", "pyproject.toml", "README.md", "THIRD_PARTY.md"):
            z.write(ROOT / name, name)
        if args.datasets:
            for name in ARCHIVES:
                z.write(args.datasets / name, "inputs/" + name)
    print(f"Paquete Colab: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

