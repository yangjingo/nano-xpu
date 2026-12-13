"""Deterministic feedback fixture, not a coding model. Emit one trusted CPU GQA edit."""
import json
from pathlib import Path
import sys


def main():
    request = json.load(sys.stdin)
    assert request["schema_version"] == 1 and request["atom"] == "cpu_gqa"
    previous = request["previous"]
    if previous is None:
        print('''from nanoxpu.atoms import Bound
from nanoxpu.vendor.cpu import CPUAttentionOps

class BrokenGQA(CPUAttentionOps):
    def prefill(self, *args, **kwargs):
        raise ValueError("injected GQA prefill failure")

def build(deps):
    return Bound(BrokenGQA())
''')
    elif (previous["outcome"] == "rejected" and previous["baseline_verified"]
          and "injected GQA prefill failure" in previous["error"]):
        print(Path(__file__).with_name("cpu_gqa_page_view.py").read_text(encoding="utf-8"))
    else:
        raise RuntimeError("missing verified rollback feedback")


if __name__ == "__main__":
    main()
