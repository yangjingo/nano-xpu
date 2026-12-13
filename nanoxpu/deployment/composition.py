"""Compose architecture and router contracts in both planning and deployment."""
from nanoxpu.atom_catalog import topology_plan
from nanoxpu.atom_registry import bind_registered
from nanoxpu.atoms import Bound
from nanoxpu.deployment.topology import topology_for
from nanoxpu.deployment.router import RouterAdapter


def topology_factories(mode):
    return {
        "topology": lambda _: Bound(topology_for(mode)),
        "router_adapter": lambda deps: Bound(RouterAdapter(deps["architecture.topology@1"])),
    }


def bind_topology(mode):
    return bind_registered(topology_plan(mode), topology_factories(mode)).start()
