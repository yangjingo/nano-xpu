from hashlib import sha256
from pathlib import Path

import pytest

from nanoxpu.native_build import build_locked_cargo


def test_native_build_checks_lock_before_running_and_hashes_artifact(tmp_path, monkeypatch):
    (tmp_path / "Cargo.lock").write_bytes(b"pinned dependencies")
    digest = sha256(b"pinned dependencies").hexdigest()
    destination = tmp_path / "output"
    commands = []

    def cargo(command, **kwargs):
        commands.append(command)
        target = Path(command[command.index("--target-dir") + 1])
        artifact = target / "debug" / "sample"
        artifact.parent.mkdir()
        artifact.write_bytes(b"native binary")

    monkeypatch.setattr("nanoxpu.native_build.platform.system", lambda: "Linux")
    monkeypatch.setattr("nanoxpu.native_build.subprocess.run", cargo)
    with pytest.raises(ValueError, match="lock"):
        build_locked_cargo(tmp_path, destination, toolchain="1.95.0", binary="sample", lock_sha256="bad")
    assert not commands
    result = build_locked_cargo(tmp_path, destination, toolchain="1.95.0", binary="sample", lock_sha256=digest)
    assert "--locked" in commands[0] and commands[0][0] == "cargo"
    assert result["sha256"] == sha256(destination.read_bytes()).hexdigest()
