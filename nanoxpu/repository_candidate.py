"""Run repository candidates in a fresh interpreter and a disposable checkout.

This is process/environment separation, not a security sandbox. Only reviewed,
trusted repository code may be built or tested.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from nanoxpu.deployment.state import atomic_json
from nanoxpu.repository_snapshot import verify_snapshot
from nanoxpu.native_build import build_locked_cargo


def environment_identity():
    from importlib.metadata import distributions
    import platform
    versions = sorted((d.metadata.get("Name", ""), d.version) for d in distributions())
    return sha256(json.dumps({"python": sys.version, "platform": platform.platform(),
                             "dependencies": versions}, sort_keys=True).encode()).hexdigest()


def verify_candidate(snapshot, receipt, *, timeout=300, baseline=None):
    """Fixed CPU gate; run outside the active engine, do not install candidate."""
    python = sys.executable
    source = Path(snapshot).resolve()
    record = verify_snapshot(source)
    base = verify_snapshot(baseline) if baseline is not None else None
    receipt = Path(receipt).resolve()
    if receipt.is_relative_to(source) or (baseline is not None and receipt.is_relative_to(Path(baseline).resolve())):
        raise ValueError("receipt must live outside immutable snapshot")
    receipt.unlink(missing_ok=True)  # A failed rerun cannot reuse an old receipt.
    started = time.monotonic()
    native = None
    with tempfile.TemporaryDirectory(prefix="nano-candidate-") as tmp:
        work = Path(tmp) / "checkout"
        shutil.copytree(source, work)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(work)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env["NANO_XPU_STATE_DIR"] = str(Path(tmp) / "state")
        env.pop("PYTEST_ADDOPTS", None)
        env.pop("PYTEST_PLUGINS", None)
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        checks = [
            ("source", [python, "-c",
                "from pathlib import Path; import nanoxpu; assert Path(nanoxpu.__file__).resolve().is_relative_to(Path.cwd())"]),
            ("budget", [python, ".github/ci/code_budget.py"]),
            ("compile", [python, "-m", "compileall", "-q", "nanoxpu", "tests"]),
            ("inventory", [python, "-m", "nanoxpu", "inspect", "inventory"]),
            ("cpu", [python, "-m", "pytest", "-q", "tests", "--ignore=tests/integration",
                       "--strict-markers", "--junitxml=" + str(Path(tmp) / "cpu.xml")]),
            ("report", [python, ".github/ci/check_junit.py", str(Path(tmp) / "cpu.xml")]),
        ]
        if "pyproject.toml" in record["files"]:
            # Package the candidate in the disposable checkout. The receipt
            # records the actual wheel hash; deployment still uses the reviewed
            # checkout and does not install a wheel over a running engine.
            checks.append(("wheel", [python, "-m", "build", "--wheel", "--no-isolation",
                                      "--outdir", str(Path(tmp) / "wheel")]))
        if base is not None:
            # Run the baseline budget implementation against the candidate tree.
            # Its script computes the root relative to __file__, so place a
            # verified copy at the same relative path in the regression tree.
            # Run the trusted baseline suite against candidate code as a separate
            # gate, not candidate-modified tests alone. Copy into a second tree
            # to preserve the candidate's test and fixture paths.
            regression = Path(tmp) / "regression"
            shutil.copytree(work, regression)
            shutil.rmtree(regression / "tests")
            shutil.copytree(Path(baseline) / "tests", regression / "tests")
            shutil.copyfile(Path(baseline) / ".github/ci/code_budget.py", regression / ".github/ci/code_budget.py")
            checks += [
                ("baseline_budget", [python, ".github/ci/code_budget.py"]),
                ("baseline_cpu", [python, "-m", "pytest", "-q", "tests", "--ignore=tests/integration",
                                  "--strict-markers", "--junitxml=" + str(Path(tmp) / "base.xml")]),
                ("baseline_report", [python, str(Path(baseline).resolve() / ".github/ci/check_junit.py"), str(Path(tmp) / "base.xml")]),
            ]
        evidence = []
        for name, args in checks:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("candidate verification exceeded deadline")
            cwd = regression if name.startswith("baseline_") else work
            check_env = {**env, "PYTHONPATH": str(cwd)}
            result = subprocess.run(args, cwd=cwd, env=check_env, capture_output=True,
                                    timeout=remaining, text=True, errors="replace")
            evidence.append({"check": name, "returncode": result.returncode,
                             "output_sha256": sha256((result.stdout + result.stderr).encode()).hexdigest()})
            if result.returncode:
                raise RuntimeError(f"candidate {name} failed: {result.stdout[-2000:]} {result.stderr[-1000:]}")
        if "native-build.json" in record["files"]:
            spec = json.loads((work / "native-build.json").read_text(encoding="utf-8"))
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("candidate verification exceeded deadline")
            native = build_locked_cargo(work, Path(tmp) / "native-binary", timeout=remaining, **spec)
        # compileall creates bytecode; compare original tracked files explicitly.
        for path, expected in record["files"].items():
            file = work / path
            if not file.is_file() or file.is_symlink() or sha256(file.read_bytes()).hexdigest() != expected["sha256"]:
                raise RuntimeError("candidate test modified tracked input")
        wheel_hash = None
        if "pyproject.toml" in record["files"]:
            wheels = list((Path(tmp) / "wheel").glob("*.whl"))
            if len(wheels) != 1:
                raise RuntimeError("expected exactly one candidate wheel")
            wheel_hash = sha256(wheels[0].read_bytes()).hexdigest()
        verify_snapshot(source)
        if base is not None:
            verify_snapshot(baseline)
    receipt_data = {"schema_version": 1, "snapshot": record["identity"],
                    "revision": record["revision"], "environment": environment_identity(),
                    "baseline": base["identity"] if base else None,
                    "baseline_revision": base["revision"] if base else None,
                    "wheel_sha256": wheel_hash,
                    "checks": evidence, "status": "cpu_verified"}
    if native is not None:
        receipt_data["native"] = native
    atomic_json(receipt, receipt_data)
    return receipt_data


def read_receipt(snapshot, receipt):
    record = verify_snapshot(snapshot)
    result = json.loads(Path(receipt).read_text(encoding="utf-8"))
    expected_checks = ["source", "budget", "compile", "inventory", "cpu", "report"]
    if "pyproject.toml" in record["files"]:
        expected_checks.append("wheel")
        if not isinstance(result.get("wheel_sha256"), str) or len(result["wheel_sha256"]) != 64:
            raise ValueError("candidate wheel evidence missing")
    if "native-build.json" in record["files"]:
        spec = json.loads((Path(snapshot) / "native-build.json").read_text(encoding="utf-8"))
        native = result.get("native") or {}
        if (native.get("cargo_lock_sha256") != spec["lock_sha256"]
                or any(native.get(key) != spec[key] for key in ("binary", "toolchain"))
                or native.get("features") != spec.get("features", "")
                or len(native.get("sha256", "")) != 64):
            raise ValueError("candidate native build evidence missing or mismatched")
    if result.get("baseline") is not None:
        expected_checks += ["baseline_budget", "baseline_cpu", "baseline_report"]
    if (result.get("schema_version") != 1 or result.get("snapshot") != record["identity"]
            or result.get("revision") != record["revision"] or result.get("status") != "cpu_verified"
            or [c.get("check") for c in result.get("checks", [])] !=
               expected_checks
            or any(c.get("returncode") != 0 for c in result["checks"])):
        raise ValueError("candidate verification receipt mismatch")
    return result
