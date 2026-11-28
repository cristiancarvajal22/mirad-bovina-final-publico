"""Comprobar el registro con un backward y un paso de optimizador reales."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from bovino.common import read_json


@unittest.skipUnless(importlib.util.find_spec("ultralytics") and importlib.util.find_spec("torch"),
                     "Instala las dependencias de entrenamiento")
class DetectorEvidence(unittest.TestCase):
    def test_named_losses_record_gradient_and_weight_update(self):
        import torch
        from bovino.detector_evidence import EvidenceTrainer

        with tempfile.TemporaryDirectory() as temporary:
            trainer = EvidenceTrainer.__new__(EvidenceTrainer)
            trainer.model = torch.nn.Linear(2, 1)
            trainer.device = torch.device("cpu")
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=.01)
            trainer.scaler = torch.amp.GradScaler("cuda", enabled=False)
            trainer.ema = None
            trainer.save_dir = Path(temporary)
            trainer.epoch = 0
            loss = trainer.model(torch.ones(2, 2)).square().mean()
            trainer.loss_items = {"box_loss": loss.detach()}
            loss.backward()
            trainer.optimizer_step()
            evidence = read_json(trainer.save_dir / "gradients.json")
            self.assertEqual(len(evidence), 1)
            self.assertGreater(evidence[0]["gradient_norm_before_clipping"], 0)
            self.assertGreater(evidence[0]["weight_change_norm"], 0)
            self.assertAlmostEqual(evidence[0]["loss_components"]["box_loss"], float(loss.detach()))
