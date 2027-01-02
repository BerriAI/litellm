"""
Rewrite passthrough-managed IDs in pass-through endpoint requests and responses.

OUTPUT (response) path
----------------------
``rewrite_response_ids()`` is called after the upstream response is received.
It looks up the (provider, method, path) combination in ``BUILTIN_OUTPUT_ID_FIELD_MAP``,
mints a managed ID for each listed field whose raw provider value is present,
stores / reuses a DB row (dedup), and swaps the value in the body before the
response is returned to the client.

INPUT (request) path
--------------------
``rewrite_path_ids()``, ``rewrite_query_ids()``, and ``rewrite_body_ids()``
are called just before the request is forwarded upstream.  Each one walks its
respective location (URL path, query params, JSON body) and calls
``_resolve_one()`` for every string that looks like a passthrough managed ID
(decode-first detection).  ``_resolve_one()`` enforces:

  1. Cross-route check: the provider embedded in the ID must match the current
     route's provider, else HTTPException(404).
  2. DB existence check: unknown / forged IDs raise HTTPException(404); the
     raw string is NEVER forwarded to upstream.
  3. Access check: ``can_access_resource()`` raises HTTPException(403) on
     mismatch.

When a value does not decode as a passthrough managed ID it is passed through
untouched (deliberate opt-out for raw OpenAI IDs).
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Final,
    TypeVar,
    cast,  # noqa: TID251  # prisma stubs type Json columns as fields.Json but de-serialize them on read
    overload,
)
from urllib.parse import quote, unquote

from fastapi import HTTPException
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.managed_resources.isolation import (
    build_owner_filter,
    can_access_resource,
    resolve_resource_owner_id,
)
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.batches_endpoints.common_utils import validate_batch_list_limit
from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.repositories.table_repositories import ManagedObjectRepository
from litellm.types.llms.openai import BATCH_GUARDRAIL_RESPONSE_FIELD, OpenAIFileObject
from litellm.types.passthrough_endpoints.managed_id_rewriter import (
    ManagedFileIdReader,
    ManagedFileIdWriter,
    ManagedFileRow,
    ManagedFileTable,
    ManagedListResponse,
    ManagedObjectRow,
    ManagedObjectTable,
    ManagedResourceRow,
    ManagedTable,
    PrismaWhere,
    PrismaWhereValue,
    ResourceKind,
    SortOrder,
)

from .managed_id_codec import ManagedIdPayload, decode, is_managed, new_managed_id

if TYPE_CHECKING:
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.utils import PrismaClient

_RowT = TypeVar("_RowT", bound=ManagedResourceRow)

# ---------------------------------------------------------------------------
# Field map
# ---------------------------------------------------------------------------

_FieldSpec = tuple[str, str]  # (field_name, expected_raw_id_prefix)
_MapKey = tuple[str, str, str]  # (provider, HTTP_METHOD, canonical_path)

_RESPONSE_ID_PREFIX: Final = "resp_"
_CHAT_COMPLETION_ID_PREFIX: Final = "chatcmpl-"
_CHAT_COMPLETION_FILE_PURPOSE: Final = "chat_completion"

# ``canonical_path`` uses ``/v1/...`` form without any ``/openai/`` prefix.
# Both ``/openai/...`` and ``/openai_passthrough/...`` are normalised by
# ``_canonical_path()`` before the lookup so only one set of entries is needed.
BUILTIN_OUTPUT_ID_FIELD_MAP: Final[dict[_MapKey, list[_FieldSpec]]] = {
    # ------------------------------------------------------------------ files
    ("openai", "POST", "/v1/files"): [
        ("id", "file-"),
    ],
    ("openai", "GET", "/v1/files/{file_id}"): [
        ("id", "file-"),
    ],
    ("openai", "DELETE", "/v1/files/{file_id}"): [
        ("id", "file-"),
    ],
    # ----------------------------------------------------------------- batches
    ("openai", "POST", "/v1/batches"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    ("openai", "GET", "/v1/batches/{batch_id}"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    ("openai", "POST", "/v1/batches/{batch_id}/cancel"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    # --------------------------------------------------------------- responses
    ("openai", "POST", "/v1/responses"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    ("openai", "GET", "/v1/responses/{response_id}"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    ("openai", "DELETE", "/v1/responses/{response_id}"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    # ------------------------------------------------- stored chat completions
    ("openai", "POST", "/v1/chat/completions"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("openai", "GET", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("openai", "POST", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("openai", "DELETE", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    # ================================================================ azure
    # Azure OpenAI exposes the same files/batches/responses/chat-completions
    # surface as OpenAI. IDs are scoped to "azure" so they are never confused
    # with "openai" ones.
    # ------------------------------------------------------------------ files
    ("azure", "POST", "/v1/files"): [
        ("id", "file-"),
    ],
    ("azure", "GET", "/v1/files/{file_id}"): [
        ("id", "file-"),
    ],
    ("azure", "DELETE", "/v1/files/{file_id}"): [
        ("id", "file-"),
    ],
    # ----------------------------------------------------------------- batches
    ("azure", "POST", "/v1/batches"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    ("azure", "GET", "/v1/batches/{batch_id}"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    ("azure", "POST", "/v1/batches/{batch_id}/cancel"): [
        ("id", "batch_"),
        ("input_file_id", "file-"),
        ("output_file_id", "file-"),
        ("error_file_id", "file-"),
    ],
    # --------------------------------------------------------------- responses
    ("azure", "POST", "/v1/responses"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    ("azure", "GET", "/v1/responses/{response_id}"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    ("azure", "DELETE", "/v1/responses/{response_id}"): [
        ("id", _RESPONSE_ID_PREFIX),
    ],
    # ------------------------------------------------- stored chat completions
    ("azure", "POST", "/v1/chat/completions"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("azure", "GET", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("azure", "POST", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
    ("azure", "DELETE", "/v1/chat/completions/{completion_id}"): [
        ("id", _CHAT_COMPLETION_ID_PREFIX),
    ],
}

# Create routes that only persist a provider-side object when the request sets
# ``"store": true``. When ``store`` is absent or false, responses pass through
# untouched with no ownership row written.
_STORE_GATED_CREATE_ROUTES: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("POST", "/v1/chat/completions"),
    }
)

# Prefixes that live in the *file* table rather than the object table.
_FILE_PREFIXES: Final[frozenset[str]] = frozenset({"file-"})

# Raw provider-ID prefixes that live in the object table (batches, responses,
# stored chat completions).
_OBJECT_PREFIXES: Final[frozenset[str]] = frozenset({"batch_", _RESPONSE_ID_PREFIX, _CHAT_COMPLETION_ID_PREFIX})

_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, JsonValue])


def _raw_id_prefix(raw_id: str) -> str:
    for prefix in (*_FILE_PREFIXES, *_OBJECT_PREFIXES):
        if raw_id.startswith(prefix):
            return prefix.rstrip("_-")
    return raw_id.split("_", 1)[0].split("-", 1)[0]


def _is_stored_request(request_body: Mapping[str, object] | None) -> bool:
    return isinstance(request_body, Mapping) and request_body.get("store") is True


def _object_purpose_for_raw_id(raw_value: str) -> str:
    if raw_value.startswith("batch_"):
        return "batch"
    if raw_value.startswith(_CHAT_COMPLETION_ID_PREFIX):
        return _CHAT_COMPLETION_FILE_PURPOSE
    return "response"


def _snapshot_with_request_metadata(
    snapshot: Mapping[str, JsonValue],
    request_body: Mapping[str, object] | None,
) -> Mapping[str, JsonValue]:
    if "metadata" in snapshot or not isinstance(request_body, Mapping):
        return snapshot
    raw_metadata: Final = request_body.get("metadata")
    if not isinstance(raw_metadata, Mapping):
        return snapshot
    try:
        validated_metadata: Final = _JSON_OBJECT_ADAPTER.validate_python(raw_metadata)
    except ValidationError:
        return snapshot
    return {**snapshot, "metadata": validated_metadata}


# Guards request-body rewriting against stack exhaustion from adversarially
# deep payloads. Real OpenAI files/batches bodies nest only a few levels.
_MAX_BODY_REWRITE_DEPTH: Final = 64

# Caps the distinct raw-provider-id guard lookups issued per request. A raw
# file-id guard is an array-containment lookup over LiteLLM_ManagedFileTable,
# so a body packed with id-shaped strings could otherwise amplify one request
# into thousands of lookups. Legitimate callers reference managed IDs (resolved via an
# indexed lookup, never the guard), so guarding more raw ids than this only
# happens under abuse; the request is rejected rather than skipping the guard.
_MAX_RAW_ID_GUARD_LOOKUPS: Final = 100


class _RawIdGuardBudget:
    """Per-request de-dupe + cap for raw-provider-id guard DB lookups."""

    __slots__ = ("_remaining", "_seen")

    def __init__(self, limit: int = _MAX_RAW_ID_GUARD_LOOKUPS) -> None:
        self._remaining = limit
        self._seen: set[str] = set()

    def reserve(self, raw_id: str) -> bool:
        """Return True when a guard lookup for *raw_id* should run. Returns
        False for a raw id already checked this request (de-dupe). Raises
        ``HTTPException(400)`` once the per-request lookup budget is exhausted."""
        if raw_id in self._seen:
            return False
        if self._remaining <= 0:
            raise HTTPException(
                status_code=400,
                detail="Too many resource identifiers in request.",
            )
        self._remaining -= 1
        self._seen.add(raw_id)
        return True


# ---------------------------------------------------------------------------
# List routes — GET requests that return a paginated {object:"list", data:[…]}
# These are intercepted and served entirely from the DB rather than forwarded
# to the upstream provider, so each caller only sees IDs they own.
# ---------------------------------------------------------------------------

# Maps (provider, canonical_path) -> "files" | "batches" | "chat_completions"
_LIST_ROUTE_TABLE: Final[dict[tuple[str, str], ResourceKind]] = {
    ("openai", "/v1/files"): "files",
    ("openai", "/v1/batches"): "batches",
    ("openai", "/v1/chat/completions"): "chat_completions",
    ("azure", "/v1/files"): "files",
    ("azure", "/v1/batches"): "batches",
    ("azure", "/v1/chat/completions"): "chat_completions",
}


# Sentinel model_id written to model_mappings for passthrough-created rows.
# Prevents the unified-endpoint deployment-resolution path from ever finding a
# real deployment, so a passthrough ID replayed on a unified endpoint fails
# cleanly (no silent raw-ID leak).
def _passthrough_sentinel_model_id(provider: str) -> str:
    return f"_passthrough_{provider}"


def passthrough_file_model_id(provider: str) -> str | None:
    if (provider, "/v1/files") not in _LIST_ROUTE_TABLE:
        return None
    return _passthrough_sentinel_model_id(provider)


# Key under which the provider marker is stored in a file row's model_mappings.
# Its value lands in flat_model_file_ids (built from model_mappings.values()),
# giving the file table a DB-queryable provider scope it otherwise lacks.
_PASSTHROUGH_PROVIDER_MARKER_KEY: Final = "_passthrough_provider_marker"


def _passthrough_provider_marker(provider: str) -> str:
    return f"_passthrough_provider:{provider}"


def _managed_id_matches_provider(unified_id: str, provider: str) -> bool:
    payload: Final = decode(unified_id)
    return payload is not None and payload.provider == provider


# Strip /openai or /openai_passthrough prefix to produce canonical /v1/... path.
# Strips provider-specific passthrough prefixes before the /v1/... path:
#   /openai_passthrough/v1/files  -> /v1/files
#   /openai/v1/files              -> /v1/files
#   /azure/openai/files           -> /files  (_canonical_path then prepends /v1/)
#   /azure_ai/openai/files        -> /files
_PASSTHROUGH_PREFIX_RE: Final = re.compile(r"^/(?:azure(?:_ai)?/)?openai(?:_passthrough)?(?=/|$)")


def _canonical_path(route: str) -> str:
    """
    Normalise a passthrough route to a bare /v1/... path for map lookup.

    Examples:
      /openai_passthrough/v1/files   -> /v1/files
      /openai/v1/files               -> /v1/files
      /azure/openai/files            -> /v1/files   (Azure omits /v1/)
      /azure/openai/batches/batch_x  -> /v1/batches/batch_x
    """
    stripped = _PASSTHROUGH_PREFIX_RE.sub("", route) or "/"
    # Azure API paths don't include /v1/ — add it so they match the map keys.
    if not stripped.startswith("/v1/") and stripped != "/":
        stripped = "/v1" + stripped
    return stripped


# ---------------------------------------------------------------------------
# Shared resolver — used by all INPUT path extractors
# ---------------------------------------------------------------------------


def _file_table(prisma_client: PrismaClient) -> ManagedFileTable:
    return cast(  # cast-ok: stub-only mismatch, prisma returns real lists and de-serialized Json
        ManagedFileTable, ManagedFileRepository(prisma_client).table
    )


def _object_table(prisma_client: PrismaClient) -> ManagedObjectTable:
    return cast(  # cast-ok: stub-only mismatch, prisma returns real lists and de-serialized Json
        ManagedObjectTable, ManagedObjectRepository(prisma_client).table
    )


async def _resolve_one(
    managed_id: str,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> str:
    """
    Resolve a single value that may be a passthrough managed ID.

    Returns the raw provider ID on success.
    Returns *managed_id* unchanged when it is NOT a managed ID so callers
    need not pre-filter.
    Raises ``HTTPException(403)`` on access denial.
    Raises ``HTTPException(404)`` on unknown / forged managed IDs — never
    forwarded upstream as a literal string.
    """
    payload: Final[ManagedIdPayload | None] = decode(managed_id)
    if payload is None:
        return managed_id  # not a passthrough managed ID; pass through
    verbose_proxy_logger.debug(
        "managed_id_rewriter: resolving managed id provider=%s raw_prefix=%s",
        provider,
        _raw_id_prefix(payload.raw_provider_id),
    )

    # 1. Cross-route (cross-provider) check
    if payload.provider != provider:
        raise HTTPException(
            status_code=404,
            detail=(f"Managed ID was minted for provider '{payload.provider}', not '{provider}'."),
        )

    row_created_by: str | None = None
    row_team_id: str | None = None
    found = False

    raw_id: Final = payload.raw_provider_id

    # 2. DB lookup — pick table based on raw ID prefix
    if any(raw_id.startswith(p) for p in _FILE_PREFIXES):
        # File table — use hook's internal cache for speed when available
        if isinstance(managed_files_hook, ManagedFileIdReader):
            try:
                file_row: Final = await managed_files_hook.get_unified_file_id(
                    managed_id,
                    litellm_parent_otel_span=None,
                )
                if file_row is not None:
                    row_created_by = file_row.created_by
                    row_team_id = file_row.team_id
                    found = True
            except Exception:
                verbose_proxy_logger.debug(
                    "managed_id_rewriter._resolve_one: file hook lookup failed",
                    exc_info=True,
                )
        if not found and prisma_client is not None:
            try:
                db_row: Final = await _file_table(prisma_client).find_first(where={"unified_file_id": managed_id})
                if db_row is not None:
                    row_created_by = db_row.created_by
                    row_team_id = db_row.team_id
                    found = True
            except Exception:
                verbose_proxy_logger.debug(
                    "managed_id_rewriter._resolve_one: file DB lookup failed",
                    exc_info=True,
                )
    else:
        # Object table (batches, responses)
        if prisma_client is not None:
            try:
                obj_row: Final = await _object_table(prisma_client).find_first(where={"unified_object_id": managed_id})
                if obj_row is not None:
                    row_created_by = obj_row.created_by
                    row_team_id = obj_row.team_id
                    found = True
            except Exception:
                verbose_proxy_logger.debug(
                    "managed_id_rewriter._resolve_one: object DB lookup failed",
                    exc_info=True,
                )

    # 3. Hard 404 for unknown / forged IDs — NEVER forward to upstream
    if not found:
        raise HTTPException(
            status_code=404,
            detail="Managed resource not found.",
        )

    # 4. Access check
    if not can_access_resource(user_api_key_dict, row_created_by, row_team_id):
        raise HTTPException(
            status_code=403,
            detail="Access denied to managed resource.",
        )

    return payload.raw_provider_id


async def _guard_raw_provider_id(
    raw_id: str,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    budget: _RawIdGuardBudget | None = None,
) -> None:
    """Deny a raw provider ID that maps to a managed resource the caller does
    not own, before it is forwarded upstream.

    Clients only ever receive managed IDs (response bodies are rewritten), so a
    raw provider ID for another tenant's managed resource can only have been
    recovered by decoding that tenant's managed ID.  Raw IDs are otherwise
    forwarded untouched (deliberate opt-out), which on a retrieve / cancel /
    delete would execute upstream before the response-side ownership check ever
    runs.  Resolving the access check here, on input, keeps the raw fallback
    from becoming a cross-tenant bypass.  Genuinely unmanaged raw IDs (no DB
    row) are left untouched; ``HTTPException(404)`` mirrors the managed-ID
    resolver so callers cannot probe which raw IDs exist.
    """
    if prisma_client is None:
        return

    if any(raw_id.startswith(p) for p in _FILE_PREFIXES):
        if budget is not None and not budget.reserve(raw_id):
            return
        # File rows have no provider column, so fetch every row holding this raw
        # id and scope to the current provider in the application layer (same as
        # _mint_or_reuse_file's dedup).
        try:
            candidates: Final = await _file_table(prisma_client).find_many(
                where={"flat_model_file_ids": {"has": raw_id}},
            )
        except Exception:
            verbose_proxy_logger.debug("managed_id_rewriter: raw file-id guard lookup failed", exc_info=True)
            return
        provider_rows: Final = [
            row for row in (candidates or []) if _managed_id_matches_provider(row.unified_file_id, provider)
        ]
        if provider_rows and not any(
            can_access_resource(user_api_key_dict, row.created_by, row.team_id) for row in provider_rows
        ):
            raise HTTPException(status_code=404, detail="Managed resource not found.")
        return

    if any(raw_id.startswith(p) for p in _OBJECT_PREFIXES):
        if budget is not None and not budget.reserve(raw_id):
            return
        # Object rows store model_object_id as "passthrough:{provider}:{raw}", so
        # the lookup is exact and already provider-scoped.
        try:
            existing: Final = await _object_table(prisma_client).find_first(
                where={"model_object_id": f"passthrough:{provider}:{raw_id}"}
            )
        except Exception:
            verbose_proxy_logger.debug("managed_id_rewriter: raw object-id guard lookup failed", exc_info=True)
            return
        if existing is not None and not can_access_resource(user_api_key_dict, existing.created_by, existing.team_id):
            raise HTTPException(status_code=404, detail="Managed resource not found.")


# ---------------------------------------------------------------------------
# OUTPUT path — helpers for minting and storing managed IDs
# ---------------------------------------------------------------------------


def _build_managed_file_object(snapshot: Mapping[str, JsonValue] | None, managed_id: str) -> OpenAIFileObject | None:
    """Build an ``OpenAIFileObject`` (with the managed ID swapped in) from an
    upstream file response so the DB-served list returns the same metadata as a
    direct file GET.  Returns ``None`` when no usable snapshot is available, in
    which case the row is stored without metadata (previous behaviour)."""
    if not snapshot:
        return None
    try:
        return OpenAIFileObject.model_validate({**snapshot, "id": managed_id})
    except Exception:
        verbose_proxy_logger.debug(
            "managed_id_rewriter: file object snapshot incomplete; storing file row without list metadata",
            exc_info=True,
        )
        return None


async def _mint_or_reuse_file(
    raw_id: str,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
    file_object_snapshot: Mapping[str, JsonValue] | None = None,
    is_create_route: bool = True,
) -> str:
    """Return an existing managed file ID or mint + store a new one."""
    if prisma_client is None and managed_files_hook is None:
        return raw_id  # no persistence available; leave raw

    # Dedup + cross-tenant guard.  Look up existing passthrough rows for this
    # raw id WITHOUT scoping to the caller, so a raw file id that belongs to a
    # different tenant is denied rather than re-minted under the caller.  A raw
    # id only reaches this OUTPUT path by skipping the managed-id input gate (raw
    # provider ids are opt-out), so a row owned by someone else means the caller
    # is touching another tenant's upstream file.  flat_model_file_ids uses array
    # containment (no index, acceptable at the scale managed-file features run).
    #
    # The file table has no provider column, so the same raw id can map to one
    # row per provider (OpenAI and Azure both use the ``file-`` format).  Fetch
    # all matches and filter to this provider in the application layer, picking
    # the oldest match deterministically so two providers issuing the same raw id
    # reuse a stable row instead of minting duplicate rows on every call.
    if prisma_client is not None:
        candidates: list[ManagedFileRow]
        try:
            candidates = await _file_table(prisma_client).find_many(
                where={"flat_model_file_ids": {"has": raw_id}},
                order={"created_at": "asc"},
            )
        except Exception:
            candidates = []
            verbose_proxy_logger.debug("managed_id_rewriter: file dedup lookup failed", exc_info=True)
        provider_rows: Final = [
            row for row in (candidates or []) if _managed_id_matches_provider(row.unified_file_id, provider)
        ]
        owned_row: Final = next(
            (row for row in provider_rows if can_access_resource(user_api_key_dict, row.created_by, row.team_id)),
            None,
        )
        if owned_row is not None:
            verbose_proxy_logger.debug(
                "managed_id_rewriter: reusing existing managed file id for raw prefix=%s",
                raw_id.split("-", 1)[0],
            )
            return owned_row.unified_file_id
        if provider_rows:
            if not is_create_route:
                # Retrieve / delete: the caller supplied another owner's raw file
                # id, so deny instead of minting a fresh managed id that would
                # grant them cross-tenant access.
                raise HTTPException(
                    status_code=404,
                    detail="Managed resource not found.",
                )
            # Create only: the caller's own upstream upload reused a raw id a
            # different owner already holds (two upstream accounts under one
            # provider name); the file is the caller's, so leave it unmanaged.
            verbose_proxy_logger.debug(
                "managed_id_rewriter: file dedup hit different owner on create; leaving raw id unmanaged for prefix=%s",
                raw_id.split("-", 1)[0],
            )
            return raw_id

    # No existing row — mint a new managed ID and store it.
    managed_id: Final = new_managed_id(provider, raw_id)
    verbose_proxy_logger.debug(
        "managed_id_rewriter: minted new managed file id for raw prefix=%s",
        raw_id.split("-", 1)[0],
    )
    if managed_files_hook is not None:
        if not isinstance(managed_files_hook, ManagedFileIdWriter):
            return raw_id
        try:
            await managed_files_hook.store_unified_file_id(
                file_id=managed_id,
                file_object=_build_managed_file_object(file_object_snapshot, managed_id),
                litellm_parent_otel_span=None,
                model_mappings={
                    _passthrough_sentinel_model_id(provider): raw_id,
                    _PASSTHROUGH_PROVIDER_MARKER_KEY: _passthrough_provider_marker(provider),
                },
                user_api_key_dict=user_api_key_dict,
            )
        except Exception:
            # No row backs the minted ID, so every later resolve would 404. Fall
            # back to the raw id (as when no persistence is available) to keep the
            # caller's freshly-created resource reachable rather than orphaned.
            verbose_proxy_logger.warning(
                "managed_id_rewriter: could not persist file row; leaving raw id unmanaged",
                exc_info=True,
            )
            return raw_id
    return managed_id


async def _mint_or_reuse_object(
    raw_id: str,
    provider: str,
    file_purpose: str,
    body_snapshot: Mapping[str, JsonValue],
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    is_create_route: bool,
    is_delete_route: bool = False,
) -> str:
    """Return an existing managed object ID (batch/response/chat completion) or mint + store one."""
    if prisma_client is None:
        return raw_id

    # Namespace raw_id with provider so two providers that happen to issue
    # the same raw batch/response/chat completion ID get distinct rows.  The @unique constraint
    # on model_object_id would otherwise cause a UniqueConstraintViolation when
    # the second provider tries to insert, silently losing the persisted mapping
    # and causing every subsequent _resolve_one for that ID to return 404.
    # This mirrors the pattern in container_endpoints/ownership.py which uses
    # f"{purpose}:{provider}:{raw_id}" for the same reason.
    namespaced_model_object_id: Final = f"passthrough:{provider}:{raw_id}"
    raw_prefix: Final = _raw_id_prefix(raw_id)

    async def _reuse_existing(existing: ManagedObjectRow, refresh_snapshot: bool) -> str:
        """Resolve an already-persisted namespaced row: enforce the access
        check, optionally refresh the snapshot, and return its managed ID."""
        if not can_access_resource(user_api_key_dict, existing.created_by, existing.team_id):
            if not is_create_route:
                # Retrieve / cancel / delete: the caller supplied a raw ID whose
                # managed row belongs to someone else.  A raw ID only reaches the
                # upstream by bypassing the managed-ID input gate, so deny here
                # instead of echoing another owner's object back to the caller.
                raise HTTPException(
                    status_code=404,
                    detail="Managed resource not found.",
                )
            # Create only: the caller's upstream create just succeeded under a
            # raw id a different owner already holds (two upstream accounts under
            # one provider name). The object is the caller's own, so leave the raw
            # id unmanaged rather than 404 a successful create; a new row can't be
            # minted because model_object_id is @unique.
            verbose_proxy_logger.debug(
                "managed_id_rewriter: object dedup hit different owner on create; "
                "leaving raw id unmanaged for prefix=%s",
                raw_prefix,
            )
            return raw_id
        if is_delete_route or refresh_snapshot:
            # On confirmed upstream delete, remove the DB row so DB-served
            # listings stop returning the deleted resource. On retrieve/update,
            # refresh the stored snapshot so DB-served list responses reflect
            # the object's latest state (e.g. output_file_id / error_file_id on
            # a batch, or updated metadata on a stored chat completion).
            try:
                if is_delete_route:
                    if body_snapshot.get("deleted") is True:
                        await _object_table(prisma_client).delete(
                            where={"unified_object_id": existing.unified_object_id}
                        )
                else:
                    await _object_table(prisma_client).update(
                        where={"unified_object_id": existing.unified_object_id},
                        data={
                            "file_object": json.dumps(body_snapshot),
                            "updated_by": user_api_key_dict.user_id,
                        },
                    )
            except Exception:
                verbose_proxy_logger.debug(
                    "managed_id_rewriter: object row sync failed",
                    exc_info=True,
                )
        verbose_proxy_logger.debug(
            "managed_id_rewriter: reusing existing managed object id for raw prefix=%s",
            raw_prefix,
        )
        return existing.unified_object_id

    # Dedup: look up by the namespaced key — guaranteed unique per provider.
    existing: ManagedObjectRow | None
    try:
        existing = await _object_table(prisma_client).find_first(where={"model_object_id": namespaced_model_object_id})
    except Exception:
        verbose_proxy_logger.debug("managed_id_rewriter: object dedup lookup failed", exc_info=True)
        existing = None

    if existing is not None:
        return await _reuse_existing(existing, refresh_snapshot=True)

    if is_delete_route:
        return raw_id

    # No existing row — mint and upsert.
    managed_id: Final = new_managed_id(provider, raw_id)
    verbose_proxy_logger.debug(
        "managed_id_rewriter: minted new managed object id for raw prefix=%s",
        raw_prefix,
    )
    try:
        await _object_table(prisma_client).upsert(
            where={"unified_object_id": managed_id},
            data={
                "create": {
                    "unified_object_id": managed_id,
                    "file_object": json.dumps(body_snapshot),
                    "model_object_id": namespaced_model_object_id,
                    "file_purpose": file_purpose,
                    "created_by": resolve_resource_owner_id(user_api_key_dict),
                    "team_id": user_api_key_dict.team_id,
                    "updated_by": user_api_key_dict.user_id,
                },
                "update": {
                    "updated_by": user_api_key_dict.user_id,
                },
            },
        )
    except Exception:
        # A concurrent caller may have inserted the same namespaced row between
        # our dedup lookup and this insert (model_object_id is @unique, so the
        # loser's create hits a UniqueConstraintViolation). Re-read it and reuse
        # the winner's managed ID so both callers converge on one ID instead of
        # the loser silently keeping the raw id.
        raced: ManagedObjectRow | None
        try:
            raced = await _object_table(prisma_client).find_first(where={"model_object_id": namespaced_model_object_id})
        except Exception:
            raced = None
        if raced is not None:
            return await _reuse_existing(raced, refresh_snapshot=False)
        # No row backs the minted ID, so every later resolve would 404. Fall
        # back to the raw id (as when no persistence is available) to keep the
        # caller's freshly-created resource reachable rather than orphaned.
        verbose_proxy_logger.warning(
            "managed_id_rewriter: could not persist object row; leaving raw id unmanaged",
            exc_info=True,
        )
        return raw_id
    return managed_id


def _resolve_output_field_specs(
    provider: str,
    method: str,
    route: str,
    request_body: Mapping[str, object] | None,
) -> tuple[str, Sequence[_FieldSpec]] | None:
    from litellm.proxy.auth.auth_utils import normalize_request_route

    # Strip passthrough prefix then normalize to get e.g. /v1/batches/{batch_id}
    canonical: Final = normalize_request_route(_canonical_path(route))
    field_specs: Final = BUILTIN_OUTPUT_ID_FIELD_MAP.get((provider, method, canonical))
    if field_specs is None:
        verbose_proxy_logger.debug(
            "managed_id_rewriter: no output rewrite map for provider=%s method=%s route=%s",
            provider,
            method,
            canonical,
        )
        return None
    if (method, canonical) in _STORE_GATED_CREATE_ROUTES and not _is_stored_request(request_body):
        verbose_proxy_logger.debug(
            "managed_id_rewriter: skipping output rewrite for non-stored create provider=%s route=%s",
            provider,
            canonical,
        )
        return None
    return canonical, field_specs


async def rewrite_response_ids(
    provider: str,
    method: str,
    route: str,
    body: dict[str, JsonValue],
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
    request_body: Mapping[str, object] | None = None,
) -> dict[str, JsonValue]:
    """
    Mint managed IDs for raw provider values listed in
    ``BUILTIN_OUTPUT_ID_FIELD_MAP`` and swap them into *body*.

    Returns the same *body* object (unchanged) when no map entry exists for
    this ``(provider, method, route)`` combination, or when a store-gated create
    route (such as ``POST /v1/chat/completions``) did not request ``store: true``.
    Returns a shallow-copy of *body* with swapped values when any field is
    rewritten.
    """
    resolved: Final = _resolve_output_field_specs(provider, method, route, request_body)
    if resolved is None:
        return body
    canonical, field_specs = resolved

    # Collection endpoints (POST /v1/batches, /v1/responses, /v1/chat/completions)
    # carry no resource id in the path; everything else (retrieve / update /
    # cancel / delete) does. Only creates may degrade to a raw id on a
    # cross-owner collision.
    is_create_route: Final = "{" not in canonical
    is_delete_route: Final = method == "DELETE"

    mutated: Final = dict(body)  # shallow copy; only return if something changed
    changed = False

    def _record(field_name: str, raw_value: str, managed_id: str) -> None:
        nonlocal changed
        if managed_id != raw_value:
            mutated[field_name] = managed_id
            changed = True
            verbose_proxy_logger.debug(
                "managed_id_rewriter: output field rewritten field=%s route=%s method=%s",
                field_name,
                canonical,
                method,
            )

    # File fields are rewritten first so that nested references (e.g. a batch's
    # input_file_id) are already managed IDs when the object snapshot is
    # captured below — keeping the DB-served list in sync with a direct GET.
    for field_name, expected_prefix in field_specs:
        if expected_prefix not in _FILE_PREFIXES:
            continue
        raw_value = mutated.get(field_name)
        if not isinstance(raw_value, str) or not raw_value.startswith(expected_prefix):
            continue
        managed_id = await _mint_or_reuse_file(
            raw_value,
            provider,
            user_api_key_dict,
            prisma_client,
            managed_files_hook,
            # The file's own ``id`` carries the full upstream metadata; nested
            # references do not, so only the former is persisted as a snapshot.
            file_object_snapshot=body if field_name == "id" else None,
            is_create_route=is_create_route,
        )
        _record(field_name, raw_value, managed_id)

    for field_name, expected_prefix in field_specs:
        if expected_prefix in _FILE_PREFIXES:
            continue
        raw_value = mutated.get(field_name)
        if not isinstance(raw_value, str) or not raw_value.startswith(expected_prefix):
            continue
        purpose = _object_purpose_for_raw_id(raw_value)
        snapshot: Mapping[str, JsonValue] = (
            _snapshot_with_request_metadata(mutated, request_body)
            if is_create_route and purpose == _CHAT_COMPLETION_FILE_PURPOSE
            else mutated
        )
        managed_id = await _mint_or_reuse_object(
            raw_value,
            provider,
            purpose,
            snapshot,
            user_api_key_dict,
            prisma_client,
            is_create_route,
            is_delete_route=is_delete_route,
        )
        _record(field_name, raw_value, managed_id)

    verbose_proxy_logger.debug(
        "managed_id_rewriter: output rewrite completed changed=%s provider=%s method=%s route=%s",
        changed,
        provider,
        method,
        canonical,
    )
    return mutated if changed else body


_SSE_DATA_PREFIX: Final = "data:"
_SSE_EVENT_ADAPTER: Final = TypeAdapter(Mapping[str, JsonValue])


@dataclass(frozen=True)
class _StreamedObjectSpec:
    field_spec: _FieldSpec
    file_purpose: str
    extract: Callable[[bytes], tuple[str, Mapping[str, JsonValue]] | None]


def _first_streamed_response(frames: bytes) -> tuple[str, Mapping[str, JsonValue]] | None:
    for line in split_sse_lines(frames.decode("utf-8", errors="replace")):
        if not line.startswith(_SSE_DATA_PREFIX):
            continue
        try:
            event = _SSE_EVENT_ADAPTER.validate_json(line[len(_SSE_DATA_PREFIX) :])
        except ValidationError:
            continue
        response = event.get("response")
        if not isinstance(response, dict):
            continue
        raw_id = response.get("id")
        if isinstance(raw_id, str) and raw_id.startswith(_RESPONSE_ID_PREFIX):
            return raw_id, response
    return None


def _first_streamed_chat_completion(frames: bytes) -> tuple[str, Mapping[str, JsonValue]] | None:
    for line in split_sse_lines(frames.decode("utf-8", errors="replace")):
        if not line.startswith(_SSE_DATA_PREFIX):
            continue
        try:
            event = _SSE_EVENT_ADAPTER.validate_json(line[len(_SSE_DATA_PREFIX) :])
        except ValidationError:
            continue
        raw_id = event.get("id")
        if isinstance(raw_id, str) and raw_id.startswith(_CHAT_COMPLETION_ID_PREFIX):
            return raw_id, event
    return None


_STREAMED_OBJECT_SPECS: Final[tuple[_StreamedObjectSpec, ...]] = (
    _StreamedObjectSpec(
        field_spec=("id", _RESPONSE_ID_PREFIX),
        file_purpose="response",
        extract=_first_streamed_response,
    ),
    _StreamedObjectSpec(
        field_spec=("id", _CHAT_COMPLETION_ID_PREFIX),
        file_purpose=_CHAT_COMPLETION_FILE_PURPOSE,
        extract=_first_streamed_chat_completion,
    ),
)


class _StreamedResponseIdRewriter:
    __slots__ = (
        "_is_create_route",
        "_pending",
        "_prisma_client",
        "_provider",
        "_replacement",
        "_request_body",
        "_spec",
        "_user_api_key_dict",
    )

    def __init__(
        self,
        provider: str,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: PrismaClient,
        is_create_route: bool,
        spec: _StreamedObjectSpec,
        request_body: Mapping[str, object] | None = None,
    ) -> None:
        self._provider: Final = provider
        self._user_api_key_dict: Final = user_api_key_dict
        self._prisma_client: Final = prisma_client
        self._is_create_route: Final = is_create_route
        self._spec: Final = spec
        self._request_body: Final = request_body
        self._pending = b""
        self._replacement: tuple[bytes, bytes] | None = None

    async def feed(self, chunk: bytes) -> bytes:
        complete_frames, self._pending = split_complete_sse_frames(self._pending + chunk)
        if not complete_frames:
            return b""
        if self._replacement is None:
            self._replacement = await self._mint(complete_frames)
        return self._rewrite(complete_frames)

    def flush(self) -> bytes:
        tail: Final = self._pending
        self._pending = b""
        return self._rewrite(tail)

    async def _mint(self, frames: bytes) -> tuple[bytes, bytes] | None:
        first: Final = self._spec.extract(frames)
        if first is None:
            return None
        raw_id, snapshot = first
        stored_snapshot: Final[Mapping[str, JsonValue]] = (
            _snapshot_with_request_metadata({**snapshot, "object": "chat.completion"}, self._request_body)
            if self._spec.file_purpose == _CHAT_COMPLETION_FILE_PURPOSE
            else snapshot
        )
        managed_id: Final = await _mint_or_reuse_object(
            raw_id,
            self._provider,
            self._spec.file_purpose,
            stored_snapshot,
            self._user_api_key_dict,
            self._prisma_client,
            self._is_create_route,
        )
        return raw_id.encode(), managed_id.encode()

    def _rewrite(self, frames: bytes) -> bytes:
        if self._replacement is None:
            return frames
        raw_id, managed_id = self._replacement
        return frames.replace(raw_id, managed_id)


async def rewrite_streamed_response_ids(
    stream: AsyncGenerator[bytes, None],
    provider: str,
    method: str,
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    request_body: Mapping[str, object] | None = None,
) -> AsyncGenerator[bytes, None]:
    """
    Record ownership of the object streamed back by a Responses API or stored
    Chat Completions passthrough and swap its managed id into every SSE frame,
    so a streamed object is owned and resolved exactly like a non-streamed one.

    Streams for any other ``(provider, method, route)`` (or non-stored Chat
    Completions) are relayed untouched.
    """
    from litellm.proxy.auth.auth_utils import normalize_request_route

    canonical: Final = normalize_request_route(_canonical_path(route))
    if (method, canonical) in _STORE_GATED_CREATE_ROUTES and not _is_stored_request(request_body):
        async for chunk in stream:
            yield chunk
        return

    field_specs: Final = BUILTIN_OUTPUT_ID_FIELD_MAP.get((provider, method, canonical), ())
    stream_spec: Final = next((spec for spec in _STREAMED_OBJECT_SPECS if spec.field_spec in field_specs), None)
    if stream_spec is None:
        async for chunk in stream:
            yield chunk
        return

    rewriter: Final = _StreamedResponseIdRewriter(
        provider=provider,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        is_create_route="{" not in canonical,
        spec=stream_spec,
        request_body=request_body,
    )
    async for chunk in stream:
        rewritten_frames = await rewriter.feed(chunk)
        if rewritten_frames:
            yield rewritten_frames
    tail: Final = rewriter.flush()
    if tail:
        yield tail


# ---------------------------------------------------------------------------
# List-route interception — serve listing entirely from DB
# ---------------------------------------------------------------------------


def is_passthrough_list_route(provider: str, method: str, route: str) -> bool:
    """Return True when this is a GET list route whose results should be served
    from the DB (user-scoped) rather than forwarded upstream."""
    if method != "GET":
        return False
    from litellm.proxy.auth.auth_utils import normalize_request_route

    canonical: Final = normalize_request_route(_canonical_path(route))
    return (provider, canonical) in _LIST_ROUTE_TABLE


def _parse_file_object(file_object: JsonValue) -> JsonValue:
    """Prisma may return ``Json`` columns as either a parsed dict or the raw
    JSON string (depending on driver / row source). Mirror the handling used
    elsewhere (see ``openai_files_endpoints/common_utils.py``) so callers can
    treat the result uniformly.
    """
    if isinstance(file_object, str):
        try:
            return json.loads(file_object)
        except (TypeError, ValueError):
            return None
    return file_object


def _empty_list_response() -> ManagedListResponse:
    return {
        "object": "list",
        "data": [],
        "first_id": None,
        "last_id": None,
        "has_more": False,
    }


def _parse_list_limit(query_params: Mapping[str, str] | None) -> tuple[int, int]:
    params: Final = query_params or {}
    try:
        raw_limit = int(params.get("limit", 20))
    except (TypeError, ValueError):
        raw_limit = 20
    # Fetch one extra to cheaply detect has_more.
    return raw_limit, min(raw_limit, 100) + 1


async def _build_list_where_with_cursor(
    prisma_client: PrismaClient,
    resource_kind: ResourceKind,
    provider: str,
    owner_filter: Mapping[str, PrismaWhereValue],
    query_params: Mapping[str, str] | None,
) -> tuple[PrismaWhere, SortOrder]:
    """Return a Prisma ``where`` clause and fetch order for a list query."""
    params: Final = query_params or {}
    after_id: Final[str | None] = params.get("after")
    before_id: Final[str | None] = params.get("before")
    where: PrismaWhere = dict(owner_filter)
    fetch_order: SortOrder = "desc"  # rebind-ok: flipped to asc when paging backwards from a before cursor

    cursor_id: Final = after_id or before_id
    # A cursor minted for a different provider would resolve to that provider's
    # created_at boundary and silently skip/repeat this provider's rows, so
    # ignore it and serve the unscoped first page instead.
    if not cursor_id or not _managed_id_matches_provider(cursor_id, provider):
        return where, fetch_order

    cursor_table: Final[ManagedFileTable | ManagedObjectTable] = (
        _file_table(prisma_client) if resource_kind == "files" else _object_table(prisma_client)
    )
    cursor_field: Final = "unified_file_id" if resource_kind == "files" else "unified_object_id"
    cursor_purpose_filter: Final[PrismaWhere] = (
        {"file_purpose": "batch"}
        if resource_kind == "batches"
        else {"file_purpose": _CHAT_COMPLETION_FILE_PURPOSE}
        if resource_kind == "chat_completions"
        else {}
    )
    cursor_where: Final[PrismaWhere] = {**owner_filter, cursor_field: cursor_id, **cursor_purpose_filter}
    try:
        cursor_row: Final = await cursor_table.find_first(where=cursor_where)
        if cursor_row is not None:
            if after_id:
                op = "lt"
            else:
                op = "gt"
                fetch_order = "asc"
            # created_at is not unique, so the boundary must also compare the
            # unique id (the secondary sort key) to avoid skipping or repeating
            # rows that share the cursor row's timestamp across a page boundary.
            boundary: Final[PrismaWhere] = {
                "OR": [
                    {"created_at": {op: cursor_row.created_at}},
                    {
                        "AND": [
                            {"created_at": cursor_row.created_at},
                            {cursor_field: {op: cursor_id}},
                        ]
                    },
                ]
            }
            where = {"AND": [where, boundary]} if where else boundary
    except Exception:
        pass
    return where, fetch_order


async def _fetch_list_rows(
    open_table: Callable[[], ManagedTable[_RowT]],
    where: PrismaWhere,
    id_field: str,
    fetch_order: SortOrder,
    fetch_limit: int,
) -> list[_RowT] | None:
    # created_at is not unique, so a second sort on the unique id column gives a
    # total order, keeping the limit+1 page boundary and cursor deterministic
    # across rows that share a created_at timestamp.
    try:
        return await open_table().find_many(
            where=where,
            order=[{"created_at": fetch_order}, {id_field: fetch_order}],
            take=fetch_limit,
        )
    except Exception:
        verbose_proxy_logger.warning("managed_id_rewriter: list DB query failed", exc_info=True)
        return None


async def _fetch_provider_scoped_list_rows(
    open_table: Callable[[], ManagedTable[_RowT]],
    where: PrismaWhere,
    provider_scope: PrismaWhere,
    id_field: str,
    fetch_order: SortOrder,
    raw_limit: int,
    fetch_limit: int,
) -> tuple[list[_RowT], bool]:
    """Fetch one page of list rows scoped to a provider at the DB level.

    Both resource kinds carry a provider-distinguishing value that the query
    filters on directly: object rows namespace ``model_object_id`` as
    ``passthrough:{provider}:{raw}`` (see ``_mint_or_reuse_object``) and file
    rows carry ``_passthrough_provider:{provider}`` in ``flat_model_file_ids``
    (see ``_mint_or_reuse_file``), since the file table has no provider column.
    Pushing the scope into the query means a single DB round-trip serves the
    page, with no application-layer scanning that could truncate large pools.

    A DB failure returns an empty page (fail closed) so the caller never falls
    through to the upstream provider.  ``open_table`` is opened inside that
    guarded region so a client missing the managed tables fails closed too.
    """
    rows: Final = await _fetch_list_rows(open_table, {**where, **provider_scope}, id_field, fetch_order, fetch_limit)
    if rows is None:
        return [], False

    effective_limit: Final = min(raw_limit, 100)
    has_more: Final = len(rows) > effective_limit
    page = rows[:effective_limit]
    if fetch_order == "asc":
        page = list(reversed(page))
    return page, has_more


def _serialize_file_list_item(row: ManagedFileRow) -> dict[str, JsonValue]:
    item: Final[dict[str, JsonValue]] = {
        "id": row.unified_file_id,
        "object": "file",
        "created_at": int(row.created_at.timestamp()) if row.created_at else None,
    }
    file_object: Final = _parse_file_object(row.file_object)
    if isinstance(file_object, dict):
        item.update(file_object)
    item.pop(BATCH_GUARDRAIL_RESPONSE_FIELD, None)
    item["id"] = row.unified_file_id  # managed ID always wins over stored raw id
    return item


def _serialize_object_list_item(row: ManagedObjectRow, object_type: str) -> dict[str, JsonValue]:
    item: Final[dict[str, JsonValue]] = {}
    file_object: Final = _parse_file_object(row.file_object)
    if isinstance(file_object, dict):
        item.update(file_object)
    item["id"] = row.unified_object_id  # managed ID always wins
    item["object"] = object_type
    return item


def _list_boundary_ids(rows: Sequence[_RowT], get_id: Callable[[_RowT], str]) -> tuple[str | None, str | None]:
    if not rows:
        return None, None
    return get_id(rows[0]), get_id(rows[-1])


async def list_passthrough_ids_from_db(
    provider: str,
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    query_params: Mapping[str, str] | None = None,
) -> ManagedListResponse | None:
    """Query the DB for managed IDs the caller owns and return an OpenAI-style
    paginated list response.

    Returns ``None`` when ``prisma_client`` is unavailable or the route is not
    a recognised list route (caller should fall through to upstream).

    Pagination params ``after``, ``before``, and ``limit`` are read from
    ``query_params`` to match the OpenAI Batches / Files list API.

    Ownership scoping:
    - Proxy admins / master key: see **all** rows.
    - Regular users: only rows matching their ``user_id`` / ``team_id``.
    """
    if prisma_client is None:
        return None

    from litellm.proxy.auth.auth_utils import normalize_request_route

    canonical: Final = normalize_request_route(_canonical_path(route))
    resource_kind: Final = _LIST_ROUTE_TABLE.get((provider, canonical))
    if resource_kind is None:
        return None

    raw_limit, fetch_limit = _parse_list_limit(query_params)
    if resource_kind == "batches":
        validate_batch_list_limit(raw_limit)
        if raw_limit == 0:
            return _empty_list_response()

    owner_filter: Final = build_owner_filter(user_api_key_dict)
    if owner_filter is None:
        verbose_proxy_logger.warning("managed_id_rewriter: list denied — caller has no user_id or team_id")
        return _empty_list_response()
    where, fetch_order = await _build_list_where_with_cursor(
        prisma_client, resource_kind, provider, owner_filter, query_params
    )
    data: list[dict[str, JsonValue]]
    first_id: str | None
    last_id: str | None
    if resource_kind == "files":
        file_page, has_more = await _fetch_provider_scoped_list_rows(
            lambda: _file_table(prisma_client),
            where,
            {"flat_model_file_ids": {"has": _passthrough_provider_marker(provider)}},
            "unified_file_id",
            fetch_order,
            raw_limit,
            fetch_limit,
        )
        data = [_serialize_file_list_item(row) for row in file_page]
        first_id, last_id = _list_boundary_ids(file_page, lambda row: row.unified_file_id)
    else:
        file_purpose: Final = "batch" if resource_kind == "batches" else _CHAT_COMPLETION_FILE_PURPOSE
        object_type: Final = "batch" if resource_kind == "batches" else "chat.completion"
        object_page, has_more = await _fetch_provider_scoped_list_rows(
            lambda: _object_table(prisma_client),
            where,
            {"model_object_id": {"startswith": f"passthrough:{provider}:"}, "file_purpose": file_purpose},
            "unified_object_id",
            fetch_order,
            raw_limit,
            fetch_limit,
        )
        data = [_serialize_object_list_item(row, object_type) for row in object_page]
        first_id, last_id = _list_boundary_ids(object_page, lambda row: row.unified_object_id)

    verbose_proxy_logger.debug(
        "managed_id_rewriter: list served from DB provider=%s kind=%s count=%d admin=%s",
        provider,
        resource_kind,
        len(data),
        owner_filter == {},
    )
    return {
        "object": "list",
        "data": data,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": has_more,
    }


# ---------------------------------------------------------------------------
# INPUT path extractors — all delegate to _resolve_one
# ---------------------------------------------------------------------------


def _is_litellm_internal_key(key: object) -> bool:
    return isinstance(key, str) and key.startswith("litellm_")


async def rewrite_path_ids(
    path: str,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> str:
    """
    Walk URL path segments and resolve any passthrough managed IDs to raw
    provider IDs.  Returns *path* unchanged when no managed IDs are found.
    """
    budget: Final = _RawIdGuardBudget()
    segments: Final = path.split("/")
    new_segments: Final[list[str]] = []
    changed = False
    for seg in segments:
        decoded_seg = unquote(seg)
        if is_managed(decoded_seg):
            raw = await _resolve_one(
                decoded_seg,
                provider,
                user_api_key_dict,
                prisma_client,
                managed_files_hook,
            )
            new_segments.append(quote(raw, safe="-_.~"))
            changed = True
        else:
            await _guard_raw_provider_id(decoded_seg, provider, user_api_key_dict, prisma_client, budget)
            new_segments.append(seg)
    if changed:
        verbose_proxy_logger.debug("managed_id_rewriter: path ids rewritten provider=%s", provider)
    return "/".join(new_segments) if changed else path


async def rewrite_query_ids(
    params: dict[str, object] | None,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> dict[str, object] | None:
    """
    Walk query param values and resolve any passthrough managed IDs.
    Returns *params* unchanged (same object) when nothing is resolved.
    """
    if not params:
        return params
    budget: Final = _RawIdGuardBudget()
    mutated: Final = dict(params)
    rewritten_keys: Final[list[str]] = []
    for key, val in list(mutated.items()):
        if isinstance(val, str):
            if is_managed(val):
                mutated[key] = await _resolve_one(val, provider, user_api_key_dict, prisma_client, managed_files_hook)
                rewritten_keys.append(key)
            else:
                await _guard_raw_provider_id(val, provider, user_api_key_dict, prisma_client, budget)
    if rewritten_keys:
        verbose_proxy_logger.debug(
            "managed_id_rewriter: query ids rewritten provider=%s keys=%s",
            provider,
            rewritten_keys,
        )
    return mutated if rewritten_keys else params


@overload
async def rewrite_body_ids(
    body: dict[str, object] | None,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> dict[str, object] | None: ...


@overload
async def rewrite_body_ids(
    body: list[object],
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> list[object]: ...


@overload
async def rewrite_body_ids(
    body: object,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> object: ...


async def rewrite_body_ids(
    body: object,
    provider: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    managed_files_hook: CustomLogger | None,
) -> object:
    """
    Recursively walk a request body dict/list and resolve any passthrough
    managed IDs.  Skips litellm internal keys (``litellm_*``).
    Returns *body* unchanged (same object) when nothing is resolved.
    """
    if not body:
        return body

    budget: Final = _RawIdGuardBudget()

    async def _walk_mapping(node: dict[str, object], depth: int) -> dict[str, object]:
        result: Final[dict[str, object]] = {}
        changed_inner = False  # rebind-ok: flips when any child rewrite returns a new object
        for k, v in node.items():
            # Skip litellm internal injection keys (e.g. litellm_logging_obj)
            if _is_litellm_internal_key(k):
                result[k] = v
                continue
            new_v = await _walk(v, depth + 1)
            result[k] = new_v
            if new_v is not v:
                changed_inner = True
        return result if changed_inner else node

    async def _walk_sequence(node: list[object], depth: int) -> list[object]:
        new_list: Final = [await _walk(item, depth + 1) for item in node]
        if any(n is not o for n, o in zip(new_list, node)):
            return new_list
        return node

    async def _walk(node: object, depth: int) -> object:
        if depth >= _MAX_BODY_REWRITE_DEPTH:
            return node
        if isinstance(node, dict):
            return await _walk_mapping(node, depth)
        elif isinstance(node, list):
            return await _walk_sequence(node, depth)
        elif isinstance(node, str):
            if is_managed(node):
                return await _resolve_one(node, provider, user_api_key_dict, prisma_client, managed_files_hook)
            await _guard_raw_provider_id(node, provider, user_api_key_dict, prisma_client, budget)
            return node
        return node

    rewritten: Final = await _walk(body, 0)
    if rewritten is not body:
        verbose_proxy_logger.debug("managed_id_rewriter: body ids rewritten provider=%s", provider)
    return rewritten
