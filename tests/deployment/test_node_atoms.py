from types import SimpleNamespace
from nanoxpu.atom_catalog import node_plan
from nanoxpu.deployment.helper import NodeAgent


def test_node_command_atom_dispatches_explicit_handler():
    calls = []
    agent = NodeAgent("root", {"status": lambda req, root: calls.append((req.action, root)) or {"phase": "ABSENT"}})
    assert agent.dispatch(SimpleNamespace(action="status")) == {"phase": "ABSENT"}
    assert calls == [("status", "root")]
    plan = node_plan()
    start = next(a for a in plan.atoms if a.id == "node_start")
    assert start.requires == ("node.status@1",)
    assert plan.atoms[-1].id == "node_agent"
