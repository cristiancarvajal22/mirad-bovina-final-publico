"""Ejecutar las pruebas y conservar evidencia de la versión comprobada."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-ml", action="store_true", help="Fallar si faltan PyTorch/TorchVision")
    args = parser.parse_args()
    ml = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"))
    if args.require_ml and not ml:
        parser.exit(1, "Faltan PyTorch/TorchVision; usa el entorno de entrenamiento.\n")
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    verification = ROOT / "work/verification"
    verification.mkdir(parents=True, exist_ok=True)
    (verification / "python-tests.txt").write_text(output.getvalue(), encoding="utf-8")
    sources = []
    for folder in ("bovino", "tests", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            sources.append(path)
    sources.append(ROOT / "configs/training.json")
    report = {"executed_utc": datetime.now(timezone.utc).isoformat(), "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
        "success": result.wasSuccessful(), "pytorch_available": ml, "python": sys.version,
        "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if "torch" in sys.modules:
        report["torch"] = str(sys.modules["torch"].__version__)
    (verification / "python-tests.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output.getvalue())
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
