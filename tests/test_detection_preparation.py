import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from bovino.common import LABELS, read_json, sha256, write_json
from bovino.data import image_identity
from bovino.detection import audit, prepare


def approve_synthetic_review(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["decision"] = "keep"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class DetectionPreparation(unittest.TestCase):
    def test_shared_photos_keep_split_and_reviewed_healthy_become_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls = root / "classification"
            cls.mkdir()
            source = root / "source"
            (source / "train/images").mkdir(parents=True)
            (source / "train/labels").mkdir()
            (source / "data.yaml").write_text("names: [lesion_lsd]\n")
            rng = np.random.default_rng(910)
            records = []
            for label in LABELS:
                for split in ("train", "val", "test"):
                    identifier = label + "_" + split
                    image = Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
                    path = cls / (identifier + ".png")
                    image.save(path)
                    pixels, dhash = image_identity(image)
                    records.append({"id": identifier, "path": path.name, "label": label,
                        "split": split, "group": identifier, "pixel_sha256": pixels, "dhash": f"{dhash:016x}",
                        "file_sha256": sha256(path), "prepared_sha256": sha256(path), "width": 96, "height": 96, "animal_id": ""})
                    if label == "PielConLSD":
                        (source / "train/images" / path.name).write_bytes(path.read_bytes())
                        (source / "train/labels" / (path.stem + ".txt")).write_text("0 .5 .5 .1 .1\n")
            write_json(cls / "manifest.json", {"labels": LABELS, "review_sha256": "synthetic-review", "records": records})
            audited = root / "audit"
            audit(source, audited, "https://example.test/synthetic", "synthetic test fixture")
            approve_synthetic_review(audited / "review.csv")
            output = root / "detection"
            prepare(audited, audited / "review.csv", output, True, cls)
            prepared = read_json(output / "manifest.json")
            self.assertEqual(prepared["classification_manifest_sha256"], sha256(cls / "manifest.json"))
            negatives = [r for r in prepared["records"] if r.get("negative_reviewed")]
            self.assertEqual(len(negatives), 3)
            for row in prepared["records"]:
                source_row = next(r for r in records if r["file_sha256"] == row["file_sha256"])
                self.assertEqual(row["split"], source_row["split"])
                if not row["boxes"]:
                    labels = output / row["split"] / "labels" / (row["id"] + ".txt")
                    self.assertEqual(labels.read_text(), "")
            # Las etiquetas automáticas no certifican fotos sin lesiones.
            for row in records:
                row["review_method"] = "automatic"
            write_json(cls / "manifest.json", {"labels": LABELS, "review_sha256": "synthetic-review", "records": records})
            automatic_output = root / "detection-automatic-classification"
            prepare(audited, audited / "review.csv", automatic_output, True, cls)
            automatic_records = read_json(automatic_output / "manifest.json")["records"]
            self.assertEqual(len(automatic_records), 3)
            self.assertTrue(all(row["boxes"] and not row.get("negative_reviewed") for row in automatic_records))
            for row in records:
                row["review_method"] = "manual"
            write_json(cls / "manifest.json", {"labels": LABELS, "review_sha256": "synthetic-review", "records": records})
            # Una caja de lesión sobre una foto revisada como sana debe bloquearse.
            healthy = next(r for r in records if r["label"] == "PielSana")
            healthy_path = cls / healthy["path"]
            (source / "train/images" / healthy_path.name).write_bytes(healthy_path.read_bytes())
            (source / "train/labels" / (healthy_path.stem + ".txt")).write_text("0 .5 .5 .1 .1\n")
            conflict_audit = root / "conflict-audit"
            audit(source, conflict_audit, "https://example.test/synthetic", "synthetic test fixture")
            approve_synthetic_review(conflict_audit / "review.csv")
            with self.assertRaises(ValueError):
                prepare(conflict_audit, conflict_audit / "review.csv", root / "blocked", True, cls)
            self.assertFalse((root / "blocked").exists())
            # No rotar la foto silenciosamente dejando cajas en coordenadas anteriores.
            rotated = Image.open(healthy_path)
            exif = rotated.getexif()
            exif[274] = 6
            rotated.save(source / "train/images/rotated.jpg", exif=exif)
            (source / "train/labels/rotated.txt").write_text("0 .5 .5 .1 .1\n")
            exif_audit = root / "exif-audit"
            audit(source, exif_audit, "https://example.test/synthetic", "synthetic test fixture")
            self.assertTrue(any("EXIF" in e["error"] for e in read_json(exif_audit / "audit.json")["errors"]))
            # EXIF 0 significa orientación indefinida, sin transformación de píxeles.
            exif[274] = 0
            rotated.save(source / "train/images/undefined.jpg", exif=exif)
            rotated.close()
            (source / "train/labels/undefined.txt").write_text("0 .5 .5 .1 .1\n")
            undefined_audit = root / "undefined-audit"
            audit(source, undefined_audit, "https://example.test/synthetic", "synthetic test fixture")
            self.assertTrue(any(Path(r["path"]).name == "undefined.jpg" for r in read_json(undefined_audit / "audit.json")["records"]))
