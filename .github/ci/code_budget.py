"""First-party physical nonblank line budget (conservative, includes comments)."""
import json
from pathlib import Path
import sys

LIMIT = 10_000
SOURCE = {".py", ".pyi", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh",
          ".sh", ".ps1", ".rs", ".go", ".cmake", ".toml", ".yaml", ".yml"}
EXCLUDE = {"tests", "docs", "assets", "examples", ".git", ".venv", "venv", "dist",
           "build", "__pycache__", ".pytest_cache", ".ruff_cache", ".cpu-deps", ".venv-server",
           ".mypy_cache", "artifacts"}


def measure(root):
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if set(rel.parts) & EXCLUDE or any(x.endswith(".egg-info") for x in rel.parts):
            continue
        if p.name.startswith("test_") or (p.suffix not in SOURCE and p.name not in ("Makefile", "CMakeLists.txt")):
            continue
        files[rel.as_posix()] = sum(bool(line.strip()) for line in p.read_text(encoding="utf-8").splitlines())
    return {"count": sum(files.values()), "limit": LIMIT, "files": files,
            "metric": "physical nonblank lines, including comments and build/config glue"}


if __name__ == "__main__":
    result = measure(Path(__file__).resolve().parents[2])
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result["count"] <= LIMIT else 1)
