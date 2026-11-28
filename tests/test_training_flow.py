"""Comprobar ambas etapas con imágenes sintéticas y sin descargar pesos."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from bovino.common import LABELS, ROOT, read_json, sha256, write_json


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "Instala dependencias de entrenamiento")
class TrainingFlow(unittest.TestCase):
    def test_two_stages_keep_checkpoint_and_evidence_formats(self):
        import torch
        from bovino.models import classifier
        from bovino.train_classifier import run

        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            data = folder / "data"
            data.mkdir()
            rng = np.random.default_rng(42)
            records = []
            for split in ("train", "val", "test"):
                for label in LABELS:
                    identifier = split + "_" + label
                    image = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
                    path = data / (identifier + ".png")
                    image.save(path)
                    records.append({
                        "id": identifier,
                        "path": path.name,
                        "label": label,
                        "split": split,
                        "prepared_sha256": sha256(path),
                    })
            write_json(data / "manifest.json", {
                "labels": LABELS,
                "review_sha256": "synthetic-test-only",
                "records": records,
            })
            config = read_json(ROOT / "configs/training.json")
            config["classifier"]["head_epochs"] = 1
            config["classifier"]["fine_tune_epochs"] = 1
            config["classifier"]["batch_size"] = 5
            config_path = folder / "config.json"
            write_json(config_path, config)

            def local_model(pretrained, dropout):
                self.assertTrue(pretrained)  # Producción solicita transferencia de aprendizaje.
                return classifier(pretrained=False, dropout=dropout)

            # La prueba usa la red real con inicialización aleatoria. Nunca
            # guarda sus pesos como modelos de producción ni realiza descargas.
            with patch("bovino.train_classifier.classifier", side_effect=local_model):
                with patch("bovino.train_classifier.choose_device", return_value=torch.device("cpu")):
                    with patch("bovino.train_classifier.plot_learning_curves"):
                        run(data, folder / "result", config_path)

            result = folder / "result"
            history = read_json(result / "history.json")
            evidence = read_json(result / "gradients.json")
            summary = read_json(result / "training.json")
            self.assertEqual([row["stage"] for row in history], ["head", "fine_tune"])
            self.assertEqual([row["epoch"] for row in history], [1, 2])
            self.assertEqual(len(evidence), 2)
            for row in evidence:
                self.assertGreater(row["gradient_norm"], 0)
                self.assertGreater(row["weight_change_norm"], 0)
            best = torch.load(result / "best.pt", map_location="cpu", weights_only=True)
            last = torch.load(result / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(best["labels"], LABELS)
            self.assertEqual(best["manifest_sha256"], sha256(data / "manifest.json"))
            self.assertEqual(summary["checkpoint_sha256"], sha256(result / "best.pt"))
            self.assertEqual(summary["train_samples"], 5)
            self.assertEqual(summary["val_samples"], 5)
            self.assertIn("optimizer", last)
            self.assertEqual(last["epoch"], 2)
