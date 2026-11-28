import copy
import hashlib
import json
import unittest

from bovino.common import LABELS
from tools.android.install_models import validate_bundle


class Bundle(unittest.TestCase):
    def valid_fixture(self):
        # Solo cabeceras sintéticas para comprobar el importador. No son modelos ejecutables.
        cls, det = b"\0\0\0\0TFL3classifier-fixture", b"\0\0\0\0TFL3detector-fixture"
        meta = {"schema_version": 1, "labels": LABELS,
            "classifier": {"file": "classifier.tflite", "sha256": hashlib.sha256(cls).hexdigest(),
                           "input_shape": [1,3,224,224], "output_shape": [1,5]},
            "detector": {"file": "lsd_detector.tflite", "sha256": hashlib.sha256(det).hexdigest(),
                         "input_shape": [1,3,640,640], "output_shape": [1,5,8400]},
            "evaluations": {"classifier": {"split":"test", "samples":5}, "detector": {"split":"test", "samples":5}}}
        return {"classifier.tflite": cls, "lsd_detector.tflite": det, "metadata.json": json.dumps(meta).encode()}

    def test_detects_corrupt_weights_before_installing(self):
        content = self.valid_fixture()
        validate_bundle(content)
        content["classifier.tflite"] += b"changed"
        with self.assertRaises(ValueError): validate_bundle(content)

    def test_requires_complete_package_and_fixed_class_order(self):
        content = self.valid_fixture()
        with self.assertRaises(ValueError): validate_bundle({"metadata.json": content["metadata.json"]})
        metadata = json.loads(content["metadata.json"])
        metadata["labels"] = list(reversed(LABELS))
        content["metadata.json"] = json.dumps(metadata).encode()
        with self.assertRaises(ValueError): validate_bundle(content)

    def test_does_not_accept_training_metrics_as_test_evidence(self):
        content = self.valid_fixture()
        metadata = json.loads(content["metadata.json"])
        metadata["evaluations"]["detector"]["split"] = "train"
        content["metadata.json"] = json.dumps(metadata).encode()
        with self.assertRaises(ValueError): validate_bundle(content)
