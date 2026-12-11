"""Check a paused two-rank transaction and confirm a missing resume barrier is detected."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(java, jar):
    spec = Path(__file__).with_name("RankChange.tla").resolve()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        local_spec = root / spec.name
        local_spec.write_bytes(spec.read_bytes())
        for guard in ("TRUE", "FALSE"):
            cfg = root / (guard + ".cfg")
            cfg.write_text("SPECIFICATION Spec\nINVARIANT ConsistentResume\nCONSTANTS\n"
                           "Ranks = {r0, r1}\nRequireAllAcks = " + guard + "\n", encoding="utf-8")
            p = subprocess.run([java, "-cp", str(Path(jar).resolve()), "tlc2.TLC", "-deadlock",
                                "-workers", "1", "-metadir", str(root / guard), "-config", str(cfg), str(local_spec)],
                               cwd=root, capture_output=True, text=True, timeout=120)
            print(p.stdout, p.stderr)
            if guard == "TRUE" and (p.returncode or "No error has been found" not in p.stdout):
                raise RuntimeError("transaction invariant failed")
            if guard == "FALSE" and (not p.returncode or "Invariant ConsistentResume is violated" not in p.stdout):
                raise RuntimeError("checker missed the one-round resume mutant")


if __name__ == "__main__":
    main(*sys.argv[1:])
