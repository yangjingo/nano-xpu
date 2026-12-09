from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from code_budget import measure


class BudgetTests(unittest.TestCase):
    def test_first_party_vendor_and_build_glue_count(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, body in {"nanoxpu/core.py": "x = 1\n\n# comment\n",
                               "vendor/adapter.cu": "int x;\n",
                               ".github/ci/build.sh": "echo ok\n",
                               "tests/test_core.py": "test = 1\n",
                               "docs/demo.py": "x = 1\n"}.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body, encoding="utf-8")
            report = measure(root)
            self.assertEqual(report["count"], 4)
            self.assertEqual(set(report["files"]), {"nanoxpu/core.py", "vendor/adapter.cu", ".github/ci/build.sh"})
