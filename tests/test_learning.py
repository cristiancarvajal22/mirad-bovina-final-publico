"""Prueba corta con datos sintéticos: comprueba cálculo, nunca genera pesos para la app."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "Instala dependencias de entrenamiento")
class Learning(unittest.TestCase):
    def test_preprocessing_uses_rgb_and_imagenet_normalization(self):
        import torch
        from PIL import Image
        from bovino.models import image_transform
        value = image_transform()(Image.new("RGB", (300, 250), (255, 0, 0)))
        self.assertEqual(list(value.shape), [3, 224, 224])
        torch.testing.assert_close(value[:, 0, 0], torch.tensor([(1-.485)/.229, -.456/.224, -.406/.225]))

    def test_forward_backward_changes_weights(self):
        import torch
        from bovino.models import classifier
        from bovino.train_classifier import learning_step
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = classifier(pretrained=False)
        for param in model.features.parameters(): param.requires_grad = False
        model.features.eval()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
        predictions, loss, evidence = learning_step(model, torch.randn(2, 3, 224, 224), torch.tensor([0, 1]),
                                                   torch.nn.CrossEntropyLoss(), optimizer)
        self.assertEqual(list(predictions.shape), [2, 5])
        self.assertGreater(evidence["gradient_norm"], 0)
        self.assertGreater(evidence["weight_change_norm"], 0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
