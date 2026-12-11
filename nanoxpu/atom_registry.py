"""Trusted, explicit factory registration; manifests select, never import code."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from nanoxpu.atoms import Atom, Bindings, Bound, Plan, resolve


@dataclass(frozen=True)
class Provider:
    atom: Atom
    factory: Callable[..., Bound]


class ProviderRegistry:
    def __init__(self, providers=()):
        entries = {}
        for provider in providers:
            key = (provider.atom.id, provider.atom.impl)
            if key in entries:
                raise ValueError(f"duplicate provider {key}")
            entries[key] = provider
        self.entries = MappingProxyType(entries)

    @classmethod
    def from_plan(cls, plan, factories):
        if set(factories) != {a.id for a in plan.atoms}:
            raise ValueError("registry factories must match plan")
        return cls(Provider(a, factories[a.id]) for a in plan.atoms)

    def factories(self, plan: Plan, *, available_capabilities):
        if resolve(plan.atoms, plan.capabilities) != plan:
            raise ValueError("registry requires a resolved plan")
        if not set(plan.capabilities) <= set(available_capabilities):
            raise ValueError("manifest requests unavailable capabilities")
        result = {}
        for atom in plan.atoms:
            provider = self.entries.get((atom.id, atom.impl))
            if provider is None or provider.atom != atom:
                raise ValueError(f"untrusted or mismatched provider {atom.id}:{atom.impl}")
            result[atom.id] = provider.factory
        return result

    def bind(self, plan, *, available_capabilities, config_store=None, flags=None, resources=None):
        return Bindings(plan, self.factories(plan, available_capabilities=available_capabilities),
                        config_store=config_store, flags=flags, resources=resources)


def select_factories(default: Plan, factories, *, selected: Plan | None = None, alternatives=()):
    """Compose a scope using explicitly registered providers.

    All original slots, their interface and ownership are mandatory; only
    implementations registered by trusted Python code may be selected. General
    topology changes require a different scope plan, not a forged manifest.
    """
    target = default if selected is None else selected
    original = {a.id: a for a in default.atoms}
    desired = {a.id: a for a in target.atoms}
    if set(original) != set(desired):
        raise ValueError("manifest changes required scope slots")
    for key, atom in desired.items():
        old = original[key]
        fixed = ("kind", "provides", "requires", "owner", "startup_only", "by_address", "by_value")
        if any(getattr(atom, field) != getattr(old, field) for field in fixed):
            raise ValueError("manifest changes scope contract or ownership")
    base = ProviderRegistry.from_plan(default, factories)
    registry = ProviderRegistry((*base.entries.values(), *alternatives))
    return target, registry.factories(target, available_capabilities=default.capabilities)


def bind_registered(default: Plan, factories, *, selected: Plan | None = None, alternatives=(),
                    config_store=None, flags=None, resources=None):
    target, bound_factories = select_factories(default, factories, selected=selected, alternatives=alternatives)
    return Bindings(target, bound_factories, config_store=config_store, flags=flags, resources=resources)
