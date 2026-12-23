"""Regression coverage for the standalone OCR output cleaner."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "dots_ocr" / "utils" / "output_cleaner.py"


class OutputCleanerTest(unittest.TestCase):
    def test_cleaned_jsonl_preserves_unicode(self):
        sample = {
            "predict": [
                {"bbox": [0, 0, 10, 10], "category": "Text", "text": "中文识别结果 🧪"}
            ]
        }

        for utf8_mode in ("0", "1"):
            with self.subTest(python_utf8=utf8_mode), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                (directory / "output_with_failcase.jsonl").write_text(
                    json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                env = {
                    **os.environ,
                    "LC_ALL": "C",
                    "PYTHONUTF8": utf8_mode,
                    "PYTHONCOERCECLOCALE": "0",
                    # Keep console logging separate from file encoding.
                    "PYTHONIOENCODING": "utf-8",
                }
                result = subprocess.run(
                    [sys.executable, str(SCRIPT)],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                output = directory / "output_with_failcase_filtered.jsonl"
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(rows, [{**sample, "predict_resized": sample["predict"]}])


if __name__ == "__main__":
    unittest.main()
