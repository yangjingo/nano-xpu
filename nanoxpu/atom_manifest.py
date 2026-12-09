"""Strict JSON manifest loading. No import or code execution from manifests."""
import json
from pathlib import Path
from nanoxpu.atoms import Atom, resolve


def parse_manifest(document):
    if not isinstance(document, dict) or set(document) != {"schema_version", "capabilities", "atoms"}:
        raise ValueError("invalid manifest fields")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported manifest schema")
    if not isinstance(document["capabilities"], (list, tuple)) or not isinstance(document["atoms"], (list, tuple)):
        raise ValueError("manifest capabilities and atoms must be arrays")
    atoms = []
    fields = {"id", "kind", "impl", "provides", "requires", "owner", "capabilities", "tests", "sources", "startup_only"}
    for item in document["atoms"]:
        if not isinstance(item, dict) or not {"id", "kind", "impl", "provides"} <= item.keys() or not item.keys() <= fields:
            raise ValueError("invalid atom manifest fields")
        values = dict(item)
        for key in ("provides", "requires", "capabilities", "tests", "sources", "startup_only"):
            if key in values:
                if not isinstance(values[key], (list, tuple)):
                    raise ValueError(f"{key} must be an array")
                values[key] = tuple(values[key])
        atoms.append(Atom(**values))
    return resolve(atoms, document["capabilities"])


def read_manifest(path):
    with Path(path).open("rb") as file:
        data = file.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("manifest exceeds 1 MiB")
    return parse_manifest(json.loads(data))
