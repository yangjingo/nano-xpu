from pathlib import Path

from nanoxpu.atom_inventory import inventory


def test_every_source_has_an_explicit_boundary():
    report = inventory(Path(__file__).resolve().parents[1])
    assert not report["unclassified"], report["unclassified"]
    assert not report["stale"], report["stale"]
    assert not report["overlap"], report["overlap"]
    assert report["source_count"] == report["atom_owned_count"] + report["stable_count"]


def test_inventory_detects_unclassified_sources(tmp_path):
    package = tmp_path / "nanoxpu"
    package.mkdir()
    (package / "unregistered.py").touch()
    assert inventory(tmp_path)["unclassified"] == ["nanoxpu/unregistered.py"]
