from collections.abc import Mapping
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from litellm.models.budget import BudgetLimits, BudgetRolloverCap
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.common_utils.timezone_utils import budget_duration_error
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.request_base import GenerateRequestBase
from litellm.types.utils import LiteLLMPydanticObjectBase


class NewUserRequestTeam(LiteLLMPydanticObjectBase):
    team_id: str
    max_budget_in_team: float | None = None
    user_role: Literal["user", "admin"] = "user"


def _validate_custom_user_id(value: str) -> str:
    normalized: Final = value.strip()
    if not normalized:
        raise ValueError("user_id must not be empty or contain only whitespace")
    if "\x00" in normalized:
        raise ValueError("user_id must not contain NUL characters")
    return normalized


class NewUserRequest(GenerateRequestBase):
    user_id: Annotated[str, AfterValidator(_validate_custom_user_id)] | None = None
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    max_budget: float | None = None
    rollover_max_budget: BudgetRolloverCap | None = None
    user_email: str | None = None
    user_alias: str | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]
        | None
    ) = None
    teams: list[str] | list[NewUserRequestTeam] | None = None
    auto_create_key: bool = True  # flag used for returning a key as part of the /user/new response
    send_invite_email: bool | None = None
    sso_user_id: str | None = None
    organizations: list[str] | None = None
    password: str | None = None

    @field_validator("password")
    @classmethod
    def password_not_supported(cls, value: str | None) -> str | None:
        if value is not None:
            raise ValueError(
                "password cannot be set via /user/new. Users set their own password through an "
                "invitation link (POST /invitation/new)."
            )
        return value


class UpdateUserRequestNoUserIDorEmail(GenerateRequestBase):  # shared with BulkUpdateUserRequest
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    # repr=False keeps the plaintext out of management-endpoint alerts, which str() the request model
    password: str | None = Field(default=None, repr=False)
    spend: float | None = None
    metadata: dict[object, object] | None = None
    user_alias: str | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]
        | None
    ) = None
    max_budget: float | None = None
    rollover_max_budget: BudgetRolloverCap | None = None


class UpdateUserRequest(UpdateUserRequestNoUserIDorEmail):
    # Note: the defaults of all Params here MUST BE NONE
    # else they will get overwritten
    user_id: str | None = None
    user_email: str | None = None

    @model_validator(mode="before")
    @classmethod
    def check_user_info(cls, values: Mapping[str, object] | bytes) -> Mapping[str, object] | bytes:
        if isinstance(values, bytes):
            return values
        if values.get("user_id") is None and values.get("user_email") is None:
            raise ValueError("Either user id or user email must be provided")
        return values


def _persistable_budget_duration(value: str) -> str:
    error: Final = budget_duration_error(value)
    if error is not None:
        raise PydanticCustomError("budget_duration", "{error}", {"error": error})
    return value


class DefaultInternalUserBudgets(LiteLLMPydanticObjectBase):
    model_config = ConfigDict(frozen=True, extra="ignore")

    budget_duration: Annotated[str, AfterValidator(_persistable_budget_duration)] | None = None
    budget_limits: BudgetLimits | None = None


def default_internal_user_params_error(params: object) -> str | None:
    if not isinstance(params, Mapping):
        return "default_internal_user_params: Input should be an object"
    try:
        _ = DefaultInternalUserBudgets.model_validate(params)
    except ValidationError as error:
        return "; ".join(
            f"default_internal_user_params.{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
            for detail in error.errors(include_url=False)
        )
    return None


def refused_budget_keys(params: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        key
        for key in DefaultInternalUserBudgets.model_fields
        if default_internal_user_params_error({key: params.get(key)}) is not None
    )


def internal_user_budget_duration_error(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return "internal_user_budget_duration: Input should be a valid string"
    error: Final = budget_duration_error(value)
    return None if error is None else f"internal_user_budget_duration: {error}"


class LiteLLM_UserTableWithKeyCount(LiteLLM_UserTable):
    key_count: int = 0
