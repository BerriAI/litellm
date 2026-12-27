"""Typed surfaces for the passthrough managed-ID rewriter."""

from __future__ import annotations

from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

from pydantic import JsonValue

if TYPE_CHECKING:
    from litellm.models.managed_files import LiteLLM_ManagedFileTable
    from litellm.types.llms.openai import OpenAIFileObject
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

ResourceKind: TypeAlias = Literal["files", "batches"]


class ManagedResourceRow(Protocol):
    """Columns shared by ``LiteLLM_ManagedFileTable`` and ``LiteLLM_ManagedObjectTable`` rows."""

    @property
    def created_by(self) -> str | None: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def created_at(self) -> datetime | None: ...
    @property
    def file_object(self) -> JsonValue: ...


class ManagedFileRow(ManagedResourceRow, Protocol):
    @property
    def unified_file_id(self) -> str: ...


class ManagedObjectRow(ManagedResourceRow, Protocol):
    @property
    def unified_object_id(self) -> str: ...


@runtime_checkable
class ManagedFileIdReader(Protocol):
    """Row lookup on the enterprise managed-files hook.

    The proxy hook registry is untyped and hands back a bare ``CustomLogger``,
    so this protocol is an ``isinstance`` target: the rewriter checks the method
    is really there before calling it.  It is kept separate from
    ``ManagedFileIdWriter`` so a hook implementing only one of the two is
    narrowed on exactly the capability about to be used.
    """

    async def get_unified_file_id(
        self,
        file_id: str,
        litellm_parent_otel_span: object = None,
    ) -> LiteLLM_ManagedFileTable | None: ...


@runtime_checkable
class ManagedFileIdWriter(Protocol):
    """Row persistence on the enterprise managed-files hook."""

    async def store_unified_file_id(
        self,
        file_id: str,
        file_object: OpenAIFileObject | None,
        litellm_parent_otel_span: object,
        model_mappings: dict[str, str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None: ...


@runtime_checkable
class ManagedFileIdForgetter(Protocol):
    """Removes a recorded upload's ownership row and its cached copy."""

    async def forget_unified_file_id(self, file_id: str, litellm_parent_otel_span: object) -> None: ...


class ManagedListResponse(TypedDict):
    """OpenAI-style paginated list body served from the managed-resource tables."""

    object: Literal["list"]
    data: list[dict[str, JsonValue]]
    first_id: str | None
    last_id: str | None
    has_more: bool
