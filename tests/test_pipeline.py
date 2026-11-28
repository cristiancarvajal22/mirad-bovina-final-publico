import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from bovino.common import ARCHIVES, LABELS, ROOT, write_json, verify_prepared_data
from bovino.data import audit, prepare, split_groups, group_images
from bovino.detection import read_boxes
from bovino.fetch_detection import extract_safe, run as import_detection_dataset
from bovino.inference import decision, decode_detections, letterbox_geometry


class Decisions(unittest.TestCase):
    def test_shared_contract(self):
        cases = json.loads((ROOT / "contracts/decision_cases.json").read_text())
        for case in cases:
            with self.subTest(case["name"]):
                self.assertEqual(decision(case["scores"], case["mode"]),
                                 {"label": case["label"], "run_detector": case["run_detector"]})

    def test_rotated_geometry_and_box_reprojection(self):
        self.assertEqual(letterbox_geometry(1280, 640)["top"], 160)
        self.assertEqual(letterbox_geometry(640, 1280)["left"], 160)
        geo = letterbox_geometry(1001, 667)
        self.assertEqual((geo["width"], geo["height"], geo["top"]), (640, 426, 107))
        raw = np.array([[[320, 322, 400], [320, 322, 350], [100, 100, 40], [80, 80, 40], [.9, .8, .1]]])
        boxes = decode_detections(raw, 1280, 640)
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0]["box"], [540, 240, 740, 400])

    def test_outside_boxes_and_nan_are_rejected(self):
        raw = np.array([[[100, np.nan], [10, 100], [20, 20], [10, 20], [.9, .9]]])
        self.assertEqual(decode_detections(raw, 1280, 640), [])


class DataSafety(unittest.TestCase):
    def test_optional_orientation_hash_connects_copy_to_anchor(self):
        rows = [{"pixel_sha256": "one", "dhash": "ffffffffffffffff",
                 "dhash_variants": ["ffffffffffffffff", "0000000000000000"]},
                {"pixel_sha256": "two", "dhash": "0000000000000001"},
                {"pixel_sha256": "three", "dhash": "aaaaaaaaaaaaaaaa"}]
        group_images(rows)
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        self.assertNotEqual(rows[0]["group"], rows[2]["group"])

    def test_local_zip_import_keeps_provenance_and_rejects_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "dataset.zip"
            with ZipFile(archive, "w") as zip_file:
                zip_file.writestr("data.yaml", "names: [lesion_lsd]\n")
            target = root / "imported"
            import_detection_dataset(1, target, zip_path=archive)
            self.assertTrue((target / "dataset/data.yaml").is_file())
            source = json.loads((target / "source.json").read_text(encoding="utf-8"))
            self.assertEqual(source["status"], "downloaded_not_reviewed")
            self.assertEqual(source["project"], "lumpy-skin-lesion-detection")

            unsafe_archive = root / "unsafe.zip"
            with ZipFile(unsafe_archive, "w") as zip_file:
                zip_file.writestr("../outside.txt", "not allowed")
            with self.assertRaises(RuntimeError):
                import_detection_dataset(1, root / "rejected", zip_path=unsafe_archive)
            self.assertFalse((root / "rejected").exists())
            self.assertFalse((root / "outside.txt").exists())

    def test_split_respects_fixed_partition_from_other_model(self):
        rows = [{"id":"a", "group":"shared", "label":"lesion_lsd", "fixed_split":"test"},
                {"id":"b", "group":"shared", "label":"lesion_lsd"}]
        self.assertEqual(split_groups(rows), {"a":"test", "b":"test"})
        rows[1]["fixed_split"] = "train"
        with self.assertRaises(ValueError): split_groups(rows)

    def test_split_keeps_animal_together(self):
        rows = [{"id": str(i), "group": f"g{i}", "label": "PielSana", "animal_id": "same" if i < 2 else ""}
                for i in range(12)]
        assignment = split_groups(rows)
        self.assertEqual(assignment["0"], assignment["1"])
        self.assertEqual(set(assignment.values()), {"train", "val", "test"})
        self.assertEqual(assignment, split_groups(rows))

    def test_missing_and_bad_detection_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "label.txt"
            with self.assertRaises(ValueError): read_boxes(path)
            path.write_text("0 .5 .5 .4 .2\n")
            self.assertEqual(len(read_boxes(path)), 1)
            for content in ("0 .1 .1 .9 .9", "0 nan .5 .1 .1", "0 .5 .5 0 .1", "0 .5 .5 .1 .1 .7"):
                path.write_text(content)
                with self.assertRaises(ValueError): read_boxes(path)
            path.write_text("")
            self.assertEqual(read_boxes(path), [])  # Negativa explícita y revisada, no etiqueta ausente.

    def test_rotated_variants_with_same_source_stay_together(self):
        rows = []
        for index in range(12):
            rows.append({"id": str(index), "group": f"different-visual-group-{index}",
                         "label": "lesion_lsd", "source_image_id": "same-photo" if index < 3 else str(index)})
        assignment = split_groups(rows)
        self.assertEqual(assignment["0"], assignment["1"])
        self.assertEqual(assignment["0"], assignment["2"])
        self.assertEqual(set(assignment.values()), {"train", "val", "test"})

    def test_prevents_zip_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "evil.zip"
            with ZipFile(archive, "w") as z: z.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError): extract_safe(archive, Path(tmp) / "out")
            self.assertFalse((Path(tmp) / "escape.txt").exists())

    def test_audit_and_review_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            rng = np.random.default_rng(13)
            for archive in ARCHIVES:
                with ZipFile(source / archive, "w") as z:
                    for i in range(8):
                        image = Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
                        stream = io.BytesIO()
                        image.save(stream, format="JPEG")
                        z.writestr(f"{i}.jpg", stream.getvalue())
            audit(source, root / "audit")
            review = root / "audit/review.csv"
            with self.assertRaises(ValueError): prepare(root / "audit", review, root / "not_ready")
            self.assertFalse((root / "not_ready").exists())
            with review.open(encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
            for row in rows: row["decision"] = "keep"
            with review.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            prepare(root / "audit", review, root / "data")
            manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
            for label in LABELS:
                self.assertEqual({r["split"] for r in manifest["records"] if r["label"] == label}, {"train", "val", "test"})
            verify_prepared_data(root / "data")
            changed = root / "data" / manifest["records"][0]["path"]
            changed.write_bytes(changed.read_bytes() + b"changed")
            with self.assertRaises(ValueError): verify_prepared_data(root / "data")
            with self.assertRaises(FileExistsError): prepare(root / "audit", review, root / "data")


if __name__ == "__main__":
    unittest.main()

