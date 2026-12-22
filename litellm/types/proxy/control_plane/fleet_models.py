import re
from collections.abc import Mapping
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, JsonValue, model_validator

from litellm.types.llms.base_model import LiteLLMBaseModel, LiteLLMFrozenBaseModel
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail

FleetModelId: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")]
_ENV_REFERENCE: Final = re.compile(r"os\.environ/[A-Za-z_][A-Za-z0-9_]*")
_SENSITIVE_FIELD: Final = re.compile(
    r"(^|_)(auth|authorization|cookie|credential|credentials|key|password|secret|token)(_|$)"
)
_CREDENTIAL_NAME: Final = "litellm_credential_name"


def _normalized_field(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower().replace("-", "_")


def _is_credential_reference(value: JsonValue) -> bool:
    return isinstance(value, str) and _ENV_REFERENCE.fullmatch(value) is not None


def _is_sensitive_field(key: str) -> bool:
    return key != _CREDENTIAL_NAME and _SENSITIVE_FIELD.search(_normalized_field(key)) is not None


def _contains_literal_credential(value: JsonValue) -> bool:
    pending: Final[list[JsonValue]] = [value]  # mutable-ok: traversal stack

    def inspect_next() -> bool:
        current: Final = pending.pop()
        if isinstance(current, dict):
            for key, item in current.items():
                if (
                    isinstance(item, (str, dict, list))
                    and _is_sensitive_field(key)
                    and not _is_credential_reference(item)
                ):
                    return True
                pending.append(item)
        elif isinstance(current, list):
            pending.extend(current)
        return False

    while pending:
        if inspect_next():
            return True
    return False


class FleetModelConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    model_name: str = Field(min_length=1, max_length=256)
    litellm_params: Mapping[str, JsonValue]
    tpm: int | None = Field(default=None, strict=True, ge=0)
    rpm: int | None = Field(default=None, strict=True, ge=0)

    @model_validator(mode="after")
    def validate_params(self) -> "FleetModelConfig":
        if not isinstance(self.litellm_params.get("model"), str) or not self.litellm_params["model"]:
            raise ValueError("A provider model is required in litellm_params.model.")
        if {"tpm", "rpm"}.intersection(self.litellm_params):
            raise ValueError("Set TPM and RPM at the top level.")
        if _contains_literal_credential(dict(self.litellm_params)):
            raise ValueError("Credential fields must use an environment reference or a named LiteLLM credential.")
        credential_name: Final = self.litellm_params.get(_CREDENTIAL_NAME)
        if credential_name is not None and (
            not isinstance(credential_name, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", credential_name) is None
        ):
            raise ValueError("Invalid LiteLLM credential name.")
        return self

    def managed_params(self) -> Mapping[str, JsonValue]:
        return {
            **self.litellm_params,
            **({"tpm": self.tpm} if "tpm" in self.model_fields_set else {}),
            **({"rpm": self.rpm} if "rpm" in self.model_fields_set else {}),
        }


class ModelTargets(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataplanes: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_targets(self) -> "ModelTargets":
        if len(frozenset(self.dataplanes)) != len(self.dataplanes):
            raise ValueError("Dataplane IDs must be distinct.")
        return self


class FleetModelPut(FleetModelConfig, ModelTargets):
    pass


class FleetModelAdoption(ModelTargets):
    model_name: str = Field(min_length=1, max_length=256)
    fleet_model_id: FleetModelId | None = None


class ModelAdoptionConflict(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    reason: str


class ModelAdoptionProblem(ProblemDetail):
    conflicts: tuple[ModelAdoptionConflict, ...]


class ManagedFleetModel(LiteLLMFrozenBaseModel, frozen=True):
    fleet_model_id: str
    model_name: str
    revision: str
    tpm: int | None = None
    rpm: int | None = None
    deleted: bool = False


class FleetModelSummary(ManagedFleetModel, frozen=True):
    dataplanes: tuple[str, ...]


class FleetModelDetail(FleetModelSummary, frozen=True):
    desired: FleetModelConfig | None


class ModelDataplaneStatus(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    model_id: str
    desired_revision: str | None
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    state: Literal["pending", "unreachable", "applied", "drifted", "error", "deleted"]


class FleetModelStatus(ManagedFleetModel, frozen=True):
    dataplanes: tuple[ModelDataplaneStatus, ...]


class TeamModelRenameInfo(LiteLLMFrozenBaseModel, frozen=True):
    id: str | None
    db_model: bool
    member_auto_router: bool


class ModelComparison(LiteLLMFrozenBaseModel, frozen=True):
    exists: bool
    name_differs: bool = False
    team_id: str | None = None
    differing_params: tuple[str, ...] = ()
    ownership_matches: bool = False
    team_model_info: TeamModelRenameInfo | None = Field(default=None, exclude_if=lambda value: value is None)


def model_public_name(model_name: str, team_id: str | None, team_public_model_name: str | None) -> str:
    return (team_public_model_name or model_name) if team_id is not None else model_name


class ModelComparisonRequest(LiteLLMFrozenBaseModel, frozen=True):
    desired: FleetModelConfig | None = None
    ownership_marker: str | None = None
