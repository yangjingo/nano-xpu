"""Build a trusted Cargo binary against a pinned toolchain and lockfile."""
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

from nanoxpu.utils.hashing import sha256_file


def build_locked_cargo(source, output, *, toolchain, binary, lock_sha256, features="", timeout=600):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", toolchain):
        raise ValueError("native toolchain must be a pinned Rust version")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", binary):
        raise ValueError("invalid Cargo binary name")
    source = Path(source).resolve()
    lock = source / "Cargo.lock"
    if lock.is_symlink() or not lock.is_file() or sha256_file(lock) != lock_sha256:
        raise ValueError("native build lock does not match the expected digest")
    with TemporaryDirectory(prefix="nano-native-") as target:
        command = ["cargo", "+" + toolchain, "build", "--locked", "--bin", binary,
                   "--target-dir", target]
        if features:
            command += ["--features", features]
        subprocess.run(command, cwd=source, timeout=timeout, check=True)
        if sha256_file(lock) != lock_sha256:
            raise RuntimeError("native build changed the reviewed lock")
        suffix = ".exe" if platform.system() == "Windows" else ""
        artifact = Path(target) / "debug" / (binary + suffix)
        if not artifact.is_file() or artifact.is_symlink():
            raise RuntimeError("native build did not produce the expected binary")
        import shutil
        shutil.copy2(artifact, output)
    return {"toolchain": toolchain, "binary": binary, "features": features,
            "cargo_lock_sha256": lock_sha256, "sha256": sha256_file(output)}
