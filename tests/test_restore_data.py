import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from bovino.common import sha256, write_json
from bovino.data import decoded
from bovino.restore_data import restore_classification


class RestoreData(unittest.TestCase):
    def test_restores_exact_bytes_and_rejects_changed_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_file = io.BytesIO()
            Image.new("RGB", (90, 80), "green").save(raw_file, format="PNG")
            raw = raw_file.getvalue()
            prepared = root / "prepared.jpg"
            decoded(raw).save(prepared, quality=95)
            archive = root / "PielSana-samples.zip"
            with ZipFile(archive, "w") as package:
                package.writestr("cow.png", raw)
            manifest = root / "manifest.json"
            write_json(manifest, {"records": [{"archive": archive.name, "member": "cow.png",
                "path": "train/PielSana/cow.jpg", "file_sha256": hashlib.sha256(raw).hexdigest(),
                "prepared_sha256": sha256(prepared)}]})
            out = restore_classification(manifest, root, root / "restored")
            self.assertEqual((out / "train/PielSana/cow.jpg").read_bytes(), prepared.read_bytes())
            self.assertEqual((out / "manifest.json").read_bytes(), manifest.read_bytes())
            with ZipFile(archive, "w") as package:
                package.writestr("cow.png", b"changed")
            with self.assertRaisesRegex(ValueError, "original cambió"):
                restore_classification(manifest, root, root / "changed")
