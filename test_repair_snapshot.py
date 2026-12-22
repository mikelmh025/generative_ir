import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ChatIR.round_files import round_path
from repair_snapshot import repair


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = self.root / "image_000007"
        self.images = self.sample / "generated_images"
        self.images.mkdir(parents=True)
        self.flat = self.root / "generated_images"
        self.flat.mkdir()

    def test_nested_lookup_and_legacy_argument(self):
        image = self.images / "generated_0.jpg"
        image.write_bytes(b"initial")
        for directory in (self.root, self.flat):
            self.assertEqual(round_path(directory, "000007", 0), str(image))
            self.assertIsNone(round_path(directory, "000007", 1))
            self.assertIsNone(round_path(directory, "7", 0))

    def test_old_flat_folder(self):
        image = self.flat / "000007_1.jpg"
        image.write_bytes(b"one")
        self.assertEqual(round_path(self.root, "000007", 1), str(image))
        self.flat.rename(self.root / "custom")
        custom = self.root / "custom"
        self.assertEqual(round_path(custom, "000007", 1), str(custom / image.name))

    def test_no_overwrite(self):
        (self.images / "generated_0.jpg").write_bytes(b"first")
        other = self.flat / "000007_0.jpg"
        other.write_bytes(b"keep")
        self.assertEqual(repair(self.root, True)["paths_to_restore"], 0)
        self.assertEqual(other.read_bytes(), b"keep")
        other.write_bytes(b"")
        self.assertEqual(repair(self.root, True)["blocked_existing"], 1)
        self.assertEqual(other.read_bytes(), b"")
        self.assertEqual(
            round_path(self.flat, "000007", 0), str(self.images / "generated_0.jpg")
        )

    def test_preview_and_idempotence(self):
        (self.images / "generated_0.jpg").write_bytes(b"zero")
        (self.flat / "000007_2.jpg").write_bytes(b"two")
        report = repair(self.root)
        self.assertEqual(report["paths_to_restore"], 2)
        self.assertFalse((self.flat / "000007_0.jpg").exists())
        self.assertEqual(report["missing_image_rounds"]["000007"], [1, *range(3, 11)])
        repair(self.root, True)
        self.assertEqual((self.images / "generated_2.jpg").read_bytes(), b"two")
        self.assertEqual((self.flat / "000007_0.jpg").read_bytes(), b"zero")
        self.assertEqual(repair(self.root, True)["paths_to_restore"], 0)

    def test_dialogue_text_and_comparison_index(self):
        doc = {
            "image_id": "000007",
            "rounds": [
                {"round": 0, "caption": "initial", "comparison": None},
                {"round": 1, "caption": "revised", "comparison": "feedback"},
            ],
        }
        (self.sample / "dialogue.json").write_text(json.dumps(doc))
        self.assertEqual(repair(self.root, True)["from_dialogue"], 6)
        self.assertEqual(
            (self.root / "comparisons/000007_comparison_0.txt").read_text(), "feedback"
        )
        self.assertEqual(
            (self.sample / "captions/caption_1.txt").read_text(), "revised"
        )
        self.assertEqual(
            round_path(self.root, "000007", 1, "caption"),
            str(self.sample / "captions/caption_1.txt"),
        )
        self.assertFalse((self.sample / "comparisons/comparison_1.txt").exists())

    def test_wrong_id(self):
        (self.sample / "dialogue.json").write_text('{"image_id":"8","rounds":[]}')
        with self.assertRaises(ValueError):
            repair(self.root)


if __name__ == "__main__":
    unittest.main()
