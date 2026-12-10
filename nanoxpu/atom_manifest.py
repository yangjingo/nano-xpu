"""Strict JSON manifest loading. No import or code execution from manifests."""
import ast
import json
import re
from pathlib import Path
from nanoxpu.atoms import Atom, resolve


def parse_manifest(document):
    if not isinstance(document, dict) or set(document) != {"schema_version", "capabilities", "atoms"}:
        raise ValueError("invalid manifest fields")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported manifest schema")
    if not isinstance(document["capabilities"], (list, tuple)) or not isinstance(document["atoms"], (list, tuple)):
        raise ValueError("manifest capabilities and atoms must be arrays")
    return resolve((parse_atom(item) for item in document["atoms"]), document["capabilities"])


def parse_atom(item):
    fields = {"id", "kind", "impl", "provides", "requires", "owner", "capabilities", "tests", "sources", "startup_only", "by_address", "by_value"}
    if not isinstance(item, dict) or not {"id", "kind", "impl", "provides"} <= item.keys() or not item.keys() <= fields:
        raise ValueError("invalid atom manifest fields")
    values = dict(item)
    for key in ("provides", "requires", "capabilities", "tests", "sources", "startup_only", "by_address", "by_value"):
        if key in values:
            if not isinstance(values[key], (list, tuple)):
                raise ValueError(f"{key} must be an array")
            values[key] = tuple(values[key])
    return Atom(**values)


def read_unit(name):
    """Read a data-only Python literal; never import or execute unit declarations."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid unit manifest name")
    path = Path(__file__).parent / "units" / (name + ".py")
    with path.open("rb") as file:
        data = file.read(64 * 1024 + 1)
    if len(data) > 64 * 1024:
        raise ValueError("unit manifest exceeds limit")
    return parse_atom(ast.literal_eval(data.decode("utf-8")))


def read_manifest(path):
    with Path(path).open("rb") as file:
        data = file.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("manifest exceeds 1 MiB")
    return parse_manifest(json.loads(data))
