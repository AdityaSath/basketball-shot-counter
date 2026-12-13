"""ZIP cleanup must retain extracted data and preserve sources on failure."""

import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location(
    "prepare_data", Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py")
prepare_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_data)


class PreparationTests(unittest.TestCase):
    def make_archive(self, root, name="test"):
        sensor = "time,seconds_elapsed,z,y,x\n100,0,3,2,1\n200,0.01,6,5,4\n"
        archive = root / f"{name}.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            for filename in ("Accelerometer.csv", "Gyroscope.csv"):
                stream.writestr(filename, sensor)
            stream.writestr("Metadata.csv", "device name\nTest\n")
            stream.writestr("Annotation.csv", "")
        return archive, sensor

    def test_removes_duplicate_zip_after_success_and_keeps_inventory_history(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            archive, sensor = self.make_archive(root)
            prepare_data.prepare(root)
            self.assertFalse(archive.exists())
            self.assertEqual((root / "raw/test/Accelerometer.csv").read_text(), sensor)
            prepare_data.prepare(root)  # No new ZIPs is a harmless repeat.
            self.make_archive(root, "second")
            prepare_data.prepare(root)
            inventory = (root / "raw/inventory.csv").read_text()
            self.assertIn("test,", inventory)
            self.assertIn("second,", inventory)
            self.assertFalse(list(root.glob("*.zip")))

    def test_keeps_zip_when_existing_extracted_content_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, _ = self.make_archive(root)
            destination = root / "raw/test"
            destination.mkdir(parents=True)
            (destination / "Accelerometer.csv").write_text("changed content")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                prepare_data.prepare(root)
            self.assertTrue(archive.exists())
            self.assertEqual((destination / "Accelerometer.csv").read_text(), "changed content")
