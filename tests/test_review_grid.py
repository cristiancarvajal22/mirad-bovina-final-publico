"""Comprobar las decisiones del visor con widgets reales y archivos temporales."""
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from bovino.review import ReviewSession
from bovino.review_grid import BatchReviewSession


HAS_WIDGETS = importlib.util.find_spec("ipywidgets") is not None


@unittest.skipUnless(HAS_WIDGETS, "Instala requirements-colab.txt para comprobar el visor")
class ReviewGrid(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "previews").mkdir()
        image = Image.new("RGB", (800, 600), "orange")
        original = io.BytesIO()
        image.save(original, format="JPEG")
        image.thumbnail((64, 64))
        records = []
        rows = []
        with ZipFile(self.root / "photos.zip", "w") as archive:
            for index in range(15):
                preview = f"previews/{index}.jpg"
                image.save(self.root / preview)
                archive.writestr(f"{index}.jpg", original.getvalue())
                records.append({"id": str(index), "archive": "photos.zip", "member": f"{index}.jpg"})
                rows.append({"id": str(index), "label": "PielSana", "group": f"g{index}",
                             "label_conflict": str(index == 2),
                             "decision": "reject" if index == 1 else "",
                             "animal_id": "animal-3" if index == 3 else "", "notes": "",
                             "preview": preview})
        self.path = self.root / "review.csv"
        with self.path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (self.root / "audit.json").write_text(
            json.dumps({"source": str(self.root), "records": records}), encoding="utf-8")
        self.display = patch("IPython.display.display").start()
        self.addCleanup(patch.stopall)

    def read_rows(self):
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))

    def test_bulk_keep_only_marks_visible_undecided_and_requires_save(self):
        session = BatchReviewSession(self.root)
        self.assertEqual(len(session.controls), 12)
        self.assertEqual(self.read_rows()[0]["decision"], "")
        # Pulsar el botón real de la vista, sin sustituir los widgets.
        view = self.display.call_args.args[0]
        view.children[2].children[0].click()
        self.assertEqual(session.controls[0]["choice"].value, "keep")
        self.assertEqual(session.controls[1]["choice"].value, "reject")
        self.assertEqual(session.controls[2]["choice"].value, "")
        self.assertEqual(self.read_rows()[0]["decision"], "")
        session.controls[0]["choice"].value = "reject"
        session.save_page()
        rows = self.read_rows()
        self.assertEqual(rows[0]["decision"], "reject")
        self.assertEqual(rows[1]["decision"], "reject")
        self.assertEqual(rows[2]["decision"], "")
        self.assertEqual(rows[3]["animal_id"], "animal-3")
        self.assertEqual(rows[11]["decision"], "keep")
        self.assertEqual(rows[12]["decision"], "")

    def test_resume_last_page_complete_and_reject_preserves_existing_keep(self):
        session = BatchReviewSession(self.root)
        session.keep_undecided()
        session.controls[2]["choice"].value = "reject"
        session.next_pending()
        self.assertEqual(session.start, 12)
        self.assertEqual(len(session.controls), 3)
        resumed = BatchReviewSession(self.root)
        self.assertEqual(resumed.start, 12)
        resumed.controls[0]["choice"].value = "keep"
        resumed.reject_undecided()
        self.assertEqual(resumed.controls[0]["choice"].value, "keep")
        resumed.next_pending()
        self.assertIn("Revisión completa", resumed.message.value)
        self.assertIn("15 decisiones guardadas", resumed.info.value)
        self.assertTrue(all(row["decision"] in {"keep", "reject"} for row in self.read_rows()))

    def test_partial_review_keeps_notes_and_navigation_saves(self):
        session = BatchReviewSession(self.root)
        session.controls[0]["animal"].value = " bovino-7 "
        session.controls[0]["notes"].value = "Comprobar especie y etiqueta"
        session.controls[0]["choice"].value = "reject"
        session.next_pending()
        session.controls[0]["choice"].value = "reject"
        session.previous_page()
        self.assertEqual(session.start, 0)
        self.assertEqual(self.read_rows()[12]["decision"], "reject")
        # Continuar otra sesión conserva también los metadatos de la primera página.
        reopened = BatchReviewSession(self.root)
        self.assertEqual(reopened.controls[0]["animal"].value, "bovino-7")
        self.assertEqual(reopened.controls[0]["notes"].value, "Comprobar especie y etiqueta")
        self.assertFalse(self.path.with_suffix(".csv.tmp").exists())

    def test_enlarge_reads_original_without_changing_decisions(self):
        session = BatchReviewSession(self.root)
        before = self.path.read_bytes()
        session.enlarge(SimpleNamespace(image_index=0))
        photo = bytes(session.enlarged.children[1].value)
        with Image.open(io.BytesIO(photo)) as image:
            self.assertEqual(image.size, (800, 600))
        self.assertEqual(self.path.read_bytes(), before)

    def test_individual_viewer_still_saves_same_csv(self):
        session = ReviewSession(self.root)
        session.choice.value = "reject"
        session.animal.value = "vaca-1"
        session.save_current()
        self.assertEqual(self.read_rows()[0]["decision"], "reject")
        self.assertEqual(self.read_rows()[0]["animal_id"], "vaca-1")

    def test_automatic_labels_only_become_manual_after_edit_or_confirmation(self):
        rows = self.read_rows()
        for row in rows:
            row["decision"] = "reject" if row["label_conflict"] == "True" else "keep"
            row["review_method"] = "automatic"
            row["review_reason"] = "original_label_not_verified"
        from bovino.review import save_reviews
        automatic = self.root / "automatic-review.csv"
        save_reviews(automatic, rows)
        session = BatchReviewSession(self.root, review_file=automatic.name)
        session.save_page()
        with automatic.open(encoding="utf-8-sig", newline="") as source:
            saved = list(csv.DictReader(source))
        self.assertEqual(saved[0]["review_method"], "automatic")
        session.controls[0]["choice"].value = "reject"
        session.save_page()
        with automatic.open(encoding="utf-8-sig", newline="") as source:
            saved = list(csv.DictReader(source))
        self.assertEqual(saved[0]["review_method"], "manual")
        self.assertEqual(saved[1]["review_method"], "automatic")
        session.confirm_page()
        with automatic.open(encoding="utf-8-sig", newline="") as source:
            saved = list(csv.DictReader(source))
        self.assertTrue(all(row["review_method"] == "manual" for row in saved[:12]))
        self.assertTrue(all(row["review_method"] == "automatic" for row in saved[12:]))
