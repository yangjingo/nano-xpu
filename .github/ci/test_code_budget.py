from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import unittest

from code_budget import LIMIT, measure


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

    def test_budget_command_exits_nonzero_on_overflow(self):
        script = Path(__file__).with_name("code_budget.py")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / ".github/ci/code_budget.py"
            target.parent.mkdir(parents=True)
            target.write_bytes(script.read_bytes())
            (root / "overflow.py").write_text("value = 1\n" * (LIMIT + 1), encoding="utf-8")
            result = subprocess.run([sys.executable, str(target)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(LIMIT, 12_000)
            self.assertIn('"limit": 12000', result.stdout)
