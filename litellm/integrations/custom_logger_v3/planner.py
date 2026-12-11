from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.integrations.custom_logger_v3.contract import Hook
from litellm.integrations.custom_logger_v3.manifest import Grants, Manifest, grants_to_wire, manifest_to_wire
from litellm.integrations.custom_logger_v3.plan import HookPlan


@dataclass(frozen=True, slots=True)
class PlanSet:
    plans: Mapping[Hook, HookPlan]


@dataclass(frozen=True, slots=True)
class InvalidManifest:
    message: str


class _Planned(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    ok: Mapping[Hook, HookPlan]


class _Rejected(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    error: str


_ANSWER: Final = TypeAdapter[_Planned | _Rejected](_Planned | _Rejected)


def plan_callbacks(manifests: Sequence[Manifest], grants: Grants) -> PlanSet | InvalidManifest:
    from litellm.rust_bridge._rust import plan_callbacks_v3

    manifests_json: Final = "[" + ",".join(manifest_to_wire(manifest) for manifest in manifests) + "]"
    answer: Final = _ANSWER.validate_json(plan_callbacks_v3(manifests_json, grants_to_wire(grants)))
    match answer:
        case _Planned(ok=plans):
            return PlanSet(plans=MappingProxyType(dict(plans)))
        case _Rejected(error=message):
            return InvalidManifest(message=message)
