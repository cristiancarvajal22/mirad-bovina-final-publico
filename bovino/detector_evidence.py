"""Registrar cómo cambian los pesos durante el entrenamiento de YOLO.

El entrenamiento principal está en train_detector.py. Este archivo guarda las
mediciones de gradientes que podrás mostrar en tu presentación.
"""
from ultralytics.models.yolo.detect import DetectionTrainer

from bovino.common import write_json


class EvidenceTrainer(DetectionTrainer):
    def optimizer_step(self):
        parameter = None
        for candidate in self.model.parameters():
            if candidate.requires_grad and candidate.grad is not None:
                parameter = candidate
                break

        if parameter is None:
            super().optimizer_step()
            return

        weights_before = parameter.detach().clone()
        scale = self.scaler.get_scale()
        gradient_norm = float(parameter.grad.detach().float().norm()) / scale

        # El entrenador de YOLO actualiza los pesos aquí.
        super().optimizer_step()

        # Crear el registro la primera vez que se llama a esta función.
        if not hasattr(self, "_gradient_evidence"):
            self._gradient_evidence = []
            self._evidence_epoch = -1

        # Guardar una muestra por época.
        if self._evidence_epoch != self.epoch:
            self._evidence_epoch = self.epoch
            weight_change = parameter.detach() - weights_before
            # Ultralytics 8.4 devuelve un diccionario de pérdidas por nombre.
            if isinstance(self.loss_items, dict):
                losses = {name: float(value.detach().cpu()) for name, value in self.loss_items.items()}
            else:
                losses = self.loss_items.detach().cpu().tolist()
            evidence = {
                "epoch": int(self.epoch) + 1,
                "gradient_norm_before_clipping": gradient_norm,
                "weight_change_norm": float(weight_change.norm()),
                "loss_components": losses,
            }
            self._gradient_evidence.append(evidence)
            write_json(self.save_dir / "gradients.json", self._gradient_evidence)
