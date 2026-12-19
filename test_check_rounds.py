"""CLI regression tests using tiny directories, with no model or dataset downloads."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CheckRoundsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def frame(self, image_id, number, content=b"example"):
        path = self.root / f"image_{image_id}" / "generated_images"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"generated_{number}.jpg").write_bytes(content)

    def cli(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("check_rounds.py")), str(self.root), *args],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result

    def test_existing_plain_output(self):
        for i in range(11):
            self.frame("0001", i)
        self.assertEqual(self.cli().stdout, "1 folders checked, 0 incomplete\n")
        self.frame("0002", 0)
        self.frame("0002", 1, b"")
        result = self.cli("--rounds", "2", status=1)
        self.assertEqual(result.stdout, "image_0002 missing rounds 1, 2\n2 folders checked, 1 incomplete\n")

    def test_report_separates_missing_folders_and_missing_rounds(self):
        self.frame("007", 0)
        self.frame("008", 1)
        ids = self.root / "ids.txt"
        ids.write_text("007\n\n009\n009\n")
        result = self.cli("--rounds", "0", "--expected-ids", str(ids), "--json", status=1)
        self.assertEqual(json.loads(result.stdout), {
            "rounds": 0, "folders_checked": 2, "incomplete_folders": 1,
            "missing_folders": ["image_009"], "missing_rounds": {"image_008": [0]},
        })

    def test_query_list_checks_empty_snapshot_and_preserves_padding(self):
        ids = self.root / "queries.json"
        ids.write_text(json.dumps([{"img": "unlabeled2017/000000503420.jpg"}]))
        args = ["--expected-ids", str(ids), "--rounds", "0"]
        self.assertIn("image_000000503420 missing folder", self.cli(*args, status=1).stdout)
        self.frame("000000503420", 0)
        report = json.loads(self.cli(*args, "--json").stdout)
        self.assertEqual(report["missing_folders"], [])

    def test_bad_inputs_use_argparse_errors(self):
        self.cli(status=2)
        self.cli("--rounds", "-1", status=2)
        ids = self.root / "ids.json"
        self.cli("--expected-ids", str(ids), status=2)
        for invalid in ("{}", "[1]", "[]", "not JSON", '["../other"]'):
            ids.write_text(invalid)
            self.cli("--expected-ids", str(ids), status=2)


if __name__ == "__main__":
    unittest.main()
