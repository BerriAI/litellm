from typing import Annotated, Literal, TypeAlias

from pydantic import ConfigDict, Field, model_validator

from litellm.types.llms.base_model import LiteLLMBaseModel, LiteLLMFrozenBaseModel
from litellm.types.proxy.control_plane.fleet_models import ModelTargets
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail

FleetKeyId: TypeAlias = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
KeyAlias: TypeAlias = Annotated[str, Field(min_length=1)]


class FleetKeyLimits(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    tpm_limit: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    rpm_limit: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    models: tuple[Annotated[str, Field(min_length=1)], ...] = ()
    max_budget: float | None = Field(default=None, strict=True, ge=0, allow_inf_nan=False)


class FleetKeyPut(FleetKeyLimits, ModelTargets):
    @model_validator(mode="after")
    def validate_managed_fields(self) -> "FleetKeyPut":
        if self.model_fields_set == {"dataplanes"}:
            raise ValueError("At least one managed field is required.")
        return self


class FleetKeyAdoption(ModelTargets):
    key_alias: KeyAlias
    fleet_key_id: FleetKeyId | None = None


class KeyAdoptionConflict(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    reason: str


class KeyAdoptionProblem(ProblemDetail):
    conflicts: tuple[KeyAdoptionConflict, ...]


class ManagedFleetKey(LiteLLMFrozenBaseModel, frozen=True):
    fleet_key_id: FleetKeyId
    key_alias: str
    revision: str
    deleted: bool = False


class FleetKeySummary(ManagedFleetKey, frozen=True):
    dataplanes: tuple[str, ...]


class FleetKeyDetail(FleetKeySummary, frozen=True):
    adopted_dataplanes: tuple[str, ...]
    desired: FleetKeyLimits | None


class KeyDataplaneStatus(LiteLLMFrozenBaseModel, frozen=True):
    dataplane_id: str
    desired_revision: str | None
    applied_revision: str | None
    attempted_revision: str | None
    last_error: str | None
    state: Literal["pending", "unreachable", "applied", "drifted", "error", "deleted"]


class FleetKeyStatus(ManagedFleetKey, frozen=True):
    dataplanes: tuple[KeyDataplaneStatus, ...]


class RegionalFleetKey(FleetKeyLimits):
    key_id: str


class RegionalFleetKeySelector(LiteLLMFrozenBaseModel, frozen=True):
    key_id: str = Field(min_length=1)


class RegionalFleetKeyRef(LiteLLMFrozenBaseModel, frozen=True):
    key_id: str
    key_alias: str | None


class RegionalFleetKeyPage(LiteLLMFrozenBaseModel, frozen=True):
    keys: tuple[RegionalFleetKeyRef, ...]
    next_after: str | None
