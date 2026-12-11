from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

ROOT: Final = Path(__file__).resolve().parents[2]
CONTRACT_JSON: Final = ROOT / "litellm/rust/crates/callbacks-v3/contract.json"
CONTRACT_PY: Final = ROOT / "litellm/integrations/custom_logger_v3/contract.py"
COMMAND: Final = "python litellm/scripts/generate_callbacks_v3_contract.py"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SurfaceRow(_Frozen):
    name: str
    writable: bool


class RecordRow(_Frozen):
    name: str
    writable_in: tuple[str, ...]


class HookValueRow(_Frozen):
    name: str
    writable: bool


class HookRow(_Frozen):
    name: str
    request_path: bool
    writes: tuple[str, ...]
    hook_value: HookValueRow | None
    outcomes: tuple[str, ...]
    v2: tuple[str, ...]


class CapabilityKindRow(_Frozen):
    name: str
    namespaced: bool


class Contract(_Frozen):
    surfaces: tuple[SurfaceRow, ...]
    records: tuple[RecordRow, ...]
    hooks: tuple[HookRow, ...]
    lifecycle_kinds: tuple[str, ...]
    outcomes: tuple[str, ...]
    capability_kinds: tuple[CapabilityKindRow, ...]
    fail_policies: tuple[str, ...]
    activations: tuple[str, ...]


def load_contract(path: Path = CONTRACT_JSON) -> Contract:
    return Contract.model_validate_json(path.read_text())


def member(value: str) -> str:
    return value.replace(".", "_")


def enum_class(name: str, values: Iterable[str]) -> str:
    members: Final = "".join(f'    {member(value)} = "{value}"\n' for value in values)
    return f"class {name}(str, Enum):\n{members}"


def frozenset_literal(enum: str, values: tuple[str, ...], indent: str) -> str:
    if len(values) <= 1:
        return f"frozenset({{{', '.join(f'{enum}.{member(value)}' for value in values)}}})" if values else "frozenset()"
    items: Final = "".join(f"{indent}        {enum}.{member(value)},\n" for value in values)
    return f"frozenset(\n{indent}    {{\n{items}{indent}    }}\n{indent})"


def hook_spec(hook: HookRow, surfaces: frozenset[str]) -> str:
    indent: Final = "        "
    written: Final = tuple(name for name in hook.writes if name in surfaces)
    value: Final = (
        "None"
        if hook.hook_value is None
        else f'HookValueSpec(name="{hook.hook_value.name}", writable={hook.hook_value.writable})'
    )
    return (
        f"    Hook.{member(hook.name)}: HookSpec(\n"
        f"{indent}request_path={hook.request_path},\n"
        f"{indent}writes={frozenset_literal('Surface', written, indent)},\n"
        f"{indent}writes_error={'error' in hook.writes},\n"
        f"{indent}hook_value={value},\n"
        f"{indent}outcomes={frozenset_literal('OutcomeKind', hook.outcomes, indent)},\n"
        "    ),\n"
    )


def v2_rows(contract: Contract) -> Iterator[tuple[str, str]]:
    for hook in contract.hooks:
        yield from ((v2, hook.name) for v2 in hook.v2)


def v2_entry(v2: str, hook: str, lifecycle_kinds: frozenset[str]) -> str:
    kind: Final = f"LifecycleKind.{member(v2)}" if v2 in lifecycle_kinds else "None"
    return f"    V2Hook.{member(v2)}: (Hook.{member(hook)}, {kind}),\n"


def render(contract: Contract) -> str:
    surfaces: Final = frozenset(surface.name for surface in contract.surfaces)
    lifecycle_kinds: Final = frozenset(contract.lifecycle_kinds)
    v2: Final = tuple(v2_rows(contract))
    enums: Final = (
        enum_class("Surface", (surface.name for surface in contract.surfaces)),
        enum_class("Record", (record.name for record in contract.records)),
        enum_class("Hook", (hook.name for hook in contract.hooks)),
        enum_class("V2Hook", (name for name, _ in v2)),
        enum_class("LifecycleKind", contract.lifecycle_kinds),
        enum_class("OutcomeKind", contract.outcomes),
        enum_class("CapabilityKind", (kind.name for kind in contract.capability_kinds)),
        enum_class("FailPolicy", contract.fail_policies),
        enum_class("Activation", contract.activations),
    )
    hook_specs: Final = "".join(hook_spec(hook, surfaces) for hook in contract.hooks)
    v2_hooks: Final = "".join(v2_entry(name, hook, lifecycle_kinds) for name, hook in v2)
    writable: Final = "".join(
        f"    Surface.{member(surface.name)}: {surface.writable},\n" for surface in contract.surfaces
    )
    namespaced: Final = tuple(kind.name for kind in contract.capability_kinds if kind.namespaced)
    return (
        f"# Generated from contract.json by `{COMMAND}`. Do not edit.\n"
        "from collections.abc import Mapping\n"
        "from dataclasses import dataclass\n"
        "from enum import Enum\n"
        "from types import MappingProxyType\n"
        "from typing import Final\n\n\n" + "\n\n".join(enums) + "\n\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class HookValueSpec:\n"
        "    name: str\n"
        "    writable: bool\n\n\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class HookSpec:\n"
        "    request_path: bool\n"
        "    writes: frozenset[Surface]\n"
        "    writes_error: bool\n"
        "    hook_value: HookValueSpec | None\n"
        "    outcomes: frozenset[OutcomeKind]\n\n\n"
        f"HOOK_SPECS: Final[Mapping[Hook, HookSpec]] = MappingProxyType(\n    {{\n{indented(hook_specs)}    }}\n)\n"
        "V2_HOOKS: Final[Mapping[V2Hook, tuple[Hook, LifecycleKind | None]]] = MappingProxyType(\n"
        f"    {{\n{indented(v2_hooks)}    }}\n)\n"
        f"SURFACE_WRITABLE: Final[Mapping[Surface, bool]] = MappingProxyType(\n    {{\n{indented(writable)}    }}\n)\n"
        f"NAMESPACED_CAPABILITIES: Final[frozenset[CapabilityKind]] = "
        f"{frozenset_literal('CapabilityKind', namespaced, '')}\n"
    )


def indented(block: str) -> str:
    return "".join(f"    {line}\n" for line in block.splitlines())


class Arguments(_Frozen):
    check: bool


def main(argv: Sequence[str] | None = None) -> int:
    parser: Final = argparse.ArgumentParser(description="Regenerate the custom callbacks v3 contract for Python")
    parser.add_argument("--check", action="store_true", help="exit non-zero when contract.py is stale")
    arguments: Final = Arguments.model_validate(vars(parser.parse_args(argv)))
    content: Final = render(load_contract())
    if CONTRACT_PY.exists() and CONTRACT_PY.read_text() == content:
        return 0
    if arguments.check:
        sys.stderr.write(f"stale: {CONTRACT_PY.relative_to(ROOT)}, run `{COMMAND}`\n")
        return 1
    CONTRACT_PY.write_text(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
