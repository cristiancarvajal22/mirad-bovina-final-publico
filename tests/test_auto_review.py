"""La limpieza automática conserva las etiquetas de origen y su procedencia."""
import csv
import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from bovino.auto_review import run
from bovino.common import ARCHIVES, LABELS, read_json, sha256, verify_prepared_data
from bovino.data import audit, prepare
from bovino.review import save_reviews


class AutoReview(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        rng = np.random.default_rng(909)
        shared = self.photo_bytes(rng, 96)
        for archive_index, archive in enumerate(ARCHIVES):
            with ZipFile(self.source / archive, "w") as output:
                for index in range(8):
                    output.writestr(f"photo-{index}.png", self.photo_bytes(rng, 96))
                if archive_index < 2:
                    output.writestr("conflict.png", shared)
                if archive_index == 0:
                    output.writestr("tiny.png", self.photo_bytes(rng, 32))
                    output.writestr("broken.jpg", b"not an image")
        self.audit = self.root / "audit"
        audit(self.source, self.audit)
        self.manual = self.audit / "review.csv"
        rows = self.read_rows(self.manual)
        rows[0]["decision"] = "reject"
        rows[0]["notes"] = "Decisión manual que debe conservarse"
        save_reviews(self.manual, rows)

    @staticmethod
    def photo_bytes(rng, size):
        image = Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    @staticmethod
    def read_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))

    def test_filters_conflicts_and_size_preserves_manual_and_provenance(self):
        original = self.manual.read_bytes()
        output = run(self.audit)
        self.assertEqual(self.manual.read_bytes(), original)
        rows = self.read_rows(output)
        self.assertEqual(rows[0]["decision"], "reject")
        self.assertEqual(rows[0]["review_method"], "manual")
        self.assertEqual(rows[0]["notes"], "Decisión manual que debe conservarse")
        records = {row["id"]: row for row in read_json(self.audit / "audit.json")["records"]}
        for row in rows:
            record = records[row["id"]]
            self.assertEqual(row["label"], record["label"])
            if record["label_conflict"]:
                self.assertEqual(row["decision"], "reject")
                self.assertEqual(row["review_reason"], "conflicting_labels")
            elif record["width"] == 32:
                self.assertEqual(row["review_reason"], "too_small")
        summary = read_json(output.with_suffix(".json"))
        self.assertEqual(summary["excluded_unreadable"], 1)
        self.assertEqual(summary["generated_review_sha256"], sha256(output))
        self.assertIn("diagnóstico", summary["limitation"])
        with self.assertRaises(ValueError):
            run(self.audit)
        with self.assertRaises(ValueError):
            run(self.audit, self.manual)

    def test_prepared_data_remembers_automatic_labels_and_has_three_splits(self):
        review = run(self.audit)
        output = self.root / "classification"
        prepare(self.audit, review, output)
        manifest = verify_prepared_data(output)
        self.assertEqual(manifest["label_review"]["automatic_images"], len(manifest["records"]))
        self.assertEqual(manifest["label_review"]["manual_images"], 0)
        self.assertIn("sin verificar", manifest["label_review"]["limitation"])
        for label in LABELS:
            splits = {row["split"] for row in manifest["records"] if row["label"] == label}
            self.assertEqual(splits, {"train", "val", "test"})
        self.assertTrue(all(row["review_method"] == "automatic" for row in manifest["records"]))

    def test_source_changes_and_manual_label_edits_are_rejected(self):
        rows = self.read_rows(self.manual)
        rows[0]["label"] = "invented-label"
        save_reviews(self.manual, rows)
        with self.assertRaises(ValueError):
            run(self.audit)
        self.assertFalse((self.audit / "automatic-review.csv").exists())
        archive = self.source / next(iter(ARCHIVES))
        archive.write_bytes(archive.read_bytes() + b"changed")
        with self.assertRaises(ValueError):
            run(self.audit)
