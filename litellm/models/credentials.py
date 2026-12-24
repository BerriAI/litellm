"""
Credential table models.

These are the canonical credential types for the proxy. They live in the model
layer; ``litellm.types.utils`` re-exports them for backwards compatibility.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, TypeAlias

from pydantic import ConfigDict, Field, model_validator

from litellm.constants import GITHUB_COPILOT_DEFAULT_HOST
from litellm.types.llms.base import LiteLLMBaseModel

CredentialSource: TypeAlias = Literal["db", "config"]


class CredentialBase(LiteLLMBaseModel):
    credential_name: str
    display_name: str | None = None
    credential_info: dict


class CredentialItem(CredentialBase):
    credential_values: dict[  # mutable-ok: values are decrypted and merged in place
        str, object
    ]
    # PATCH-only instruction naming keys to drop from the stored credential_values. It describes an
    # edit rather than the credential, so it stays out of dumps: those feed config loading, the DB
    # write, and the in-memory list, none of which have a place for it.
    credential_values_to_delete: tuple[str, ...] | None = Field(default=None, exclude=True)
    source: CredentialSource = Field(default="db", exclude=True)

    @property
    def written_values(self) -> Mapping[str, object]:
        """The values as written, before any ``os.environ/`` reference in them was read."""
        return self.credential_values


class ResolvedCredentialItem(CredentialItem):
    """A credential whose ``os.environ/`` references were read into ``credential_values``."""

    model_config = ConfigDict(frozen=True)

    references: Mapping[str, str] = Field(exclude=True)

    @property
    def written_values(self) -> Mapping[str, object]:
        return MappingProxyType({**self.credential_values, **self.references})


class CredentialView(CredentialBase):
    model_config = ConfigDict(frozen=True)

    credential_values: Mapping[str, object]
    source: CredentialSource


class CreateCredentialItem(CredentialBase):
    credential_values: dict | None = None
    model_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def check_credential_params(cls, values):
        if isinstance(values, bytes):
            return values
        if not values.get("credential_values") and not values.get("model_id"):
            raise ValueError("Either credential_values or model_id must be set")
        return values


class UpdateCredentialItem(LiteLLMBaseModel):
    credential_name: str | None = None
    display_name: str | None = None
    credential_info: Mapping[str, object]
    credential_values: Mapping[str, object] | None = None
    model_id: str | None = None
    credential_values_to_delete: tuple[str, ...] | None = None


class ClaudeCodeIdentity(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class ClaudeCodeConnectionRequest(ClaudeCodeIdentity):
    action: Literal["connect", "check"]


class ClaudeCodeConnectionResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    connected: bool


class UserProviderConnection(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    credential_name: str
    provider: str
    connected: bool
    github_login: str | None = None
    connected_at: str | None = None


class UserProviderConnectionsResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    connections: list[UserProviderConnection]  # mutable-ok: pydantic response model field


class UserConnectionStartResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_code: str
    verification_uri: str
    expires_in: int
    interval: int
    flow_handle: str


class UserConnectionPollRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    flow_handle: str


class UserConnectionFlowHandle(LiteLLMBaseModel):
    """The stateless device-flow ticket: the pending ``device_code`` travels
    encrypted inside ``flow_handle`` instead of a worker-local cache entry, so a
    poll landing on any worker can complete the connection.``"""

    model_config = ConfigDict(frozen=True)

    user_id: str
    credential_name: str
    github_host: str = GITHUB_COPILOT_DEFAULT_HOST
    device_code: str = Field(repr=False)
    interval: int
    expires_at: float


UserConnectionPollStatus: TypeAlias = Literal[
    "pending", "slow_down", "expired", "denied", "connected", "no_copilot_seat"
]


class UserConnectionPollResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: UserConnectionPollStatus
    interval: int | None = None
    github_login: str | None = None


class UserConnectionDeleteResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: str


class ChatGPTLoginStartRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    owner_team_id: str | None = None
    owner_key_hash: str | None = None
    display_name: str | None = None


class ChatGPTLoginFlowHandle(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    credential_name: str
    device_auth_id: str = Field(repr=False)
    user_code: str = Field(repr=False)
    owner_team_id: str | None = None
    owner_key_hash: str | None = None
    display_name: str | None = None
    interval: int
    expires_at: float


ChatGPTLoginPollStatus: TypeAlias = Literal["pending", "connected"]


class ChatGPTLoginPollResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: ChatGPTLoginPollStatus
    interval: int | None = None
    account_id: str | None = None
