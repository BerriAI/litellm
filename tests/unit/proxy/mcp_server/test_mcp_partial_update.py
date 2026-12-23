"""
Tests for partial-update semantics of PUT /v1/mcp/server and PUT /v1/mcp/toolset.

A partial update must only write the fields the caller explicitly provided.
Omitting a field must NOT reset it to its Pydantic schema default (e.g.
``transport=sse``, ``mcp_access_groups=[]``, ``allow_all_keys=False``), which
would silently overwrite the existing DB row, and a field the caller sent as null
must be cleared rather than left at its stored value.
"""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from prisma import Json, models

from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.mcp_server.db import (
    McpInvalidIdentityBinding,
    create_mcp_server,
    decrypt_credentials,
    set_mcp_server_pinned_tools,
    update_mcp_server,
)
from litellm.types.mcp_server.mcp_server_manager import PinnedMCPTool


def _credentials_cleared(value) -> bool:
    """The clear sentinel after the edge translation: prisma Json(None) (SQL null) or a bare None."""
    return value is None or (isinstance(value, Json) and getattr(value, "data", "x") is None)


def _mock_prisma():
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_mcpservertable = AsyncMock()
    row = models.LiteLLM_MCPServerTable.model_construct(server_id="test-server", transport="http", env={}, env_vars=[])
    mock_prisma.db.litellm_mcpservertable.update = AsyncMock(return_value=row)
    mock_prisma.db.litellm_mcpservertable.create = AsyncMock(return_value=row)
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(return_value=None)
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=row)
    tx_client = MagicMock()
    tx_client.execute_raw = AsyncMock()
    tx_client.litellm_mcpservertable = mock_prisma.db.litellm_mcpservertable
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=tx_client)
    tx.__aexit__ = AsyncMock(return_value=False)
    mock_prisma.db.tx = MagicMock(return_value=tx)
    return mock_prisma


async def _run_update(data: UpdateMCPServerRequest, fields_set=None) -> dict:
    mock_prisma = _mock_prisma()
    await update_mcp_server(mock_prisma, data, "test-user", fields_set=fields_set)
    return mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]


@pytest.mark.asyncio
async def test_conditional_write_cannot_commit_without_the_saved_server() -> None:
    prisma: Final = _mock_prisma()
    table: Final = prisma.db.litellm_mcpservertable
    table.update_many.return_value = 1
    table.find_unique.return_value = None
    with pytest.raises(RuntimeError, match="read back"):
        await update_mcp_server(
            prisma,
            UpdateMCPServerRequest(server_id="test-server", rpm=42),
            "operator",
            expected_updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
    assert prisma.db.tx.return_value.__aexit__.await_args.args[0] is RuntimeError


@pytest.mark.asyncio
async def test_partial_update_omits_unset_defaultful_fields():
    """
    A PUT touching only allowed_tools must not write transport,
    mcp_access_groups, allow_all_keys, available_on_public_internet,
    delegate_auth_to_upstream, is_byok, args, env or byok_description.
    """
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        allowed_tools=["foo"],
    )

    data_dict = await _run_update(data)

    # The intended change is present.
    assert data_dict["allowed_tools"] == ["foo"]

    # Fields the caller did not provide must not be in the write payload, so the
    # existing DB value is preserved.
    for trapped_field in (
        "transport",
        "mcp_access_groups",
        "allow_all_keys",
        "available_on_public_internet",
        "delegate_auth_to_upstream",
        "is_byok",
        "args",
        "env",
        "byok_description",
    ):
        assert trapped_field not in data_dict, (
            f"{trapped_field} should not be written on a partial update that "
            f"omitted it (would reset the row to a schema default)"
        )


@pytest.mark.asyncio
async def test_partial_update_null_tool_name_maps_clear_to_empty_json():
    """Explicit null on Json map fields must clear overrides (UI legacy)."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        tool_name_to_display_name=None,
        tool_name_to_description=None,
    )

    data_dict = await _run_update(data)

    assert data_dict["tool_name_to_display_name"] == "{}"
    assert data_dict["tool_name_to_description"] == "{}"


@pytest.mark.asyncio
async def test_partial_update_null_allowed_tools_clears_whitelist():
    """Explicit null must clear the whitelist (UI legacy); Prisma requires []."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        allowed_tools=None,
    )

    data_dict = await _run_update(data)

    assert data_dict["allowed_tools"] == []


@pytest.mark.asyncio
async def test_partial_update_preserves_http_transport():
    """The reported prod incident: a PUT without transport must not flip http->sse."""
    data = UpdateMCPServerRequest(
        server_id="atlassian_url",
        allowed_tools=[],
    )

    data_dict = await _run_update(data)

    assert "transport" not in data_dict
    assert data_dict["allowed_tools"] == []


@pytest.mark.asyncio
async def test_partial_update_writes_explicitly_provided_fields():
    """Explicitly provided fields are written, including falsy/default-equal values."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        url="https://example.com/mcp",
        transport="http",
        allow_all_keys=False,
        mcp_access_groups=["mcp-dev-sandbox"],
        available_on_public_internet=True,
    )

    data_dict = await _run_update(data)

    assert data_dict["transport"] == "http"
    # Explicitly provided False must still be written.
    assert data_dict["allow_all_keys"] is False
    assert data_dict["mcp_access_groups"] == ["mcp-dev-sandbox"]
    assert data_dict["available_on_public_internet"] is True


@pytest.mark.asyncio
async def test_partial_update_can_explicitly_reset_allow_all_keys():
    """Caller can still reset a field to its default by sending it explicitly."""
    enabled = await _run_update(UpdateMCPServerRequest(server_id="s", allow_all_keys=True))
    assert enabled["allow_all_keys"] is True

    disabled = await _run_update(UpdateMCPServerRequest(server_id="s", allow_all_keys=False))
    assert disabled["allow_all_keys"] is False


@pytest.mark.asyncio
async def test_partial_update_does_not_clear_alias_when_unset():
    """alias is force-normalized on the payload; an unset/None alias must not be written."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        allowed_tools=["foo"],
    )
    fields_set = set(data.fields_set())
    # Simulate validate_and_normalize_mcp_server_payload assigning alias=None.
    data.alias = None

    data_dict = await _run_update(data, fields_set=fields_set)

    assert "alias" not in data_dict


@pytest.mark.asyncio
async def test_partial_update_can_explicitly_clear_alias():
    """Caller can clear an existing alias by explicitly sending alias=None."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        alias=None,
    )
    fields_set = set(data.fields_set())
    # Simulate validate_and_normalize_mcp_server_payload preserving alias=None.
    data.alias = None

    data_dict = await _run_update(data, fields_set=fields_set)

    assert "alias" in data_dict
    assert data_dict["alias"] is None


async def _run_update_with_existing(data: UpdateMCPServerRequest, existing_auth_type: str) -> dict:
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = existing_auth_type
    existing.credentials = None
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)
    await update_mcp_server(mock_prisma, data, "test-user")
    return mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]


@pytest.mark.asyncio
async def test_auth_type_switch_clears_stale_flow_scoped_fields():
    """
    Switching oauth2 -> oauth2_token_exchange must clear the previous flow's
    endpoint config: a stale token_url would otherwise be picked up as the
    token-exchange endpoint and suppress RFC 9728/8414 discovery.
    """
    data = UpdateMCPServerRequest(server_id="my-test-server", auth_type="oauth2_token_exchange")

    data_dict = await _run_update_with_existing(data, existing_auth_type="oauth2")

    for stale_field in (
        "issuer",
        "authorization_url",
        "token_url",
        "registration_url",
        "oauth2_flow",
        "dcr_bridge",
        "token_exchange_endpoint",
        "audience",
        "subject_token_type",
        "token_exchange_profile",
    ):
        assert data_dict[stale_field] is None, f"{stale_field} must be cleared on auth_type switch"
    assert _credentials_cleared(data_dict["credentials"])


@pytest.mark.asyncio
async def test_explicit_null_clears_upstream_resource_and_keeps_the_rest_of_the_blob():
    """The knob's own guidance tells an operator to unset it when the authorization server rejects
    resource indicators, so the edit form sends an explicit null for it rather than omitting it. The
    credential merge must drop that key while every omitted key still means keep-existing."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://up.example.com/mcp"
    existing.credentials = json.dumps({"client_secret": "csec", "upstream_resource": "api://audience"})
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="my-test-server", credentials={"upstream_resource": None})
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    merged = json.loads(data_dict["credentials"])
    assert merged["upstream_resource"] is None
    assert merged["client_secret"] == "csec"


@pytest.mark.asyncio
async def test_url_change_clears_stale_oauth_fields():
    """Re-pointing the server url at a potentially different upstream must clear the OAuth issuer and
    endpoints, so the new upstream re-discovers instead of anchoring on the previous upstream's issuer
    (RFC 8414 §3.3 against a stale anchor)."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://old.example.com/mcp"
    existing.credentials = None
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="my-test-server", url="https://new.example.com/mcp")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["url"] == "https://new.example.com/mcp"
    for stale_field in ("issuer", "authorization_url", "token_url", "registration_url"):
        assert data_dict[stale_field] is None, f"{stale_field} must be cleared on url change"


@pytest.mark.asyncio
async def test_url_change_clears_stale_oauth_fields_even_when_resubmitted_unchanged():
    """The edit form re-sends every field, so a URL change arrives WITH the previous upstream's issuer
    and endpoints in the payload. Those resubmitted-unchanged values are stale and must still clear
    (otherwise they survive the url change and win in the resolution merge). A genuinely new value the
    caller changed in the same submit is kept."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://old.example.com/mcp"
    existing.credentials = None
    existing.issuer = "https://old-idp.example.com"
    existing.token_url = "https://old-idp.example.com/token"
    existing.authorization_url = "https://old-idp.example.com/authorize"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        url="https://new.example.com/mcp",
        issuer="https://old-idp.example.com",  # resubmitted unchanged -> stale, must clear
        token_url="https://old-idp.example.com/token",  # resubmitted unchanged -> stale, must clear
        authorization_url="https://new-idp.example.com/authorize",  # genuinely changed -> kept
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["issuer"] is None
    assert data_dict["token_url"] is None
    assert data_dict["authorization_url"] == "https://new-idp.example.com/authorize"


@pytest.mark.asyncio
async def test_repointing_mcp_server_preserves_only_explicit_oauth_settings_when_requested():
    mock_prisma = _mock_prisma()
    existing = _existing_row("oauth2", credentials={"client_id": "old-client", "client_secret": "old-secret"})
    existing.url = "https://old.example.com/mcp"
    existing.issuer = "https://old-idp.example.com"
    existing.authorization_url = "https://old-idp.example.com/authorize"
    existing.oauth2_flow = "client_credentials"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    update = UpdateMCPServerRequest(
        server_id="my-test-server",
        url="https://new.example.com/mcp",
        issuer="https://new-idp.example.com",
        oauth2_flow="client_credentials",
        preserve_explicit_oauth_settings=True,
    )
    await update_mcp_server(mock_prisma, update, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["issuer"] == "https://new-idp.example.com"
    assert data_dict["oauth2_flow"] == "client_credentials"
    assert data_dict["authorization_url"] is None
    assert json.loads(data_dict["credentials"]) == {}
    assert "preserve_explicit_oauth_settings" not in data_dict


@pytest.mark.asyncio
async def test_a_conditional_update_merges_credentials_into_the_writers_row():
    mock_prisma = _mock_prisma()
    table = mock_prisma.db.litellm_mcpservertable
    table.find_unique = AsyncMock(return_value=_existing_row("api_key", credentials={"auth_value": "replaced"}))
    table.update_many = AsyncMock(return_value=0)
    current = _existing_row("api_key", credentials={"auth_value": "current"})
    mock_prisma.writer_db.litellm_mcpservertable = AsyncMock(find_unique=AsyncMock(return_value=current))

    update = UpdateMCPServerRequest(server_id="my-test-server", credentials={"scopes": ["read"]})
    read_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await update_mcp_server(mock_prisma, update, "test-user", expected_updated_at=read_at)

    written = json.loads(table.update_many.call_args[1]["data"]["credentials"])
    assert written == {"auth_value": "current", "scopes": ["read"]}


@pytest.mark.asyncio
async def test_clearing_pinned_issuer_clears_stale_oauth_endpoints():
    """Clearing a previously pinned issuer must not revive the endpoints resolved under it. Under an
    issuer anchor the endpoints come solely from the issuer document and are not persisted, but a row
    that was resource-rooted before the pin can still hold stale authorization_url/token_url; clearing
    the anchor without clearing those would let them win the resolution merge and be posted to without
    fresh discovery (RFC 8414 §3.3 provenance)."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://same.example.com/mcp"
    existing.credentials = None
    existing.issuer = "https://pinned-idp.example.com"
    existing.token_url = "https://pinned-idp.example.com/token"
    existing.authorization_url = "https://pinned-idp.example.com/authorize"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        issuer="",  # admin clears the anchor; url and auth_type unchanged
        token_url="https://pinned-idp.example.com/token",
        authorization_url="https://pinned-idp.example.com/authorize",
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["token_url"] is None
    assert data_dict["authorization_url"] is None


@pytest.mark.asyncio
async def test_repointing_pinned_issuer_clears_stale_endpoints_keeps_new_issuer():
    """Re-pointing the issuer to a different authorization server invalidates the old issuer's
    endpoints while keeping the new issuer the admin submitted."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://same.example.com/mcp"
    existing.credentials = None
    existing.issuer = "https://old-idp.example.com"
    existing.token_url = "https://old-idp.example.com/token"
    existing.authorization_url = "https://old-idp.example.com/authorize"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        issuer="https://new-idp.example.com",
        token_url="https://old-idp.example.com/token",  # resubmitted stale -> must clear
        authorization_url="https://old-idp.example.com/authorize",  # resubmitted stale -> must clear
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["issuer"] == "https://new-idp.example.com"
    assert data_dict["token_url"] is None
    assert data_dict["authorization_url"] is None


@pytest.mark.asyncio
async def test_establishing_issuer_first_time_preserves_endpoints_set_in_the_same_write():
    """Establishing an issuer for the first time (None -> X) must NOT clear endpoints or oauth2_flow
    submitted in the same write. Only an issuer that was already pinned and is now changed or cleared
    invalidates its endpoints, so an admin configuring an issuer and its endpoints together keeps
    both. The write-back this once guarded (trust-on-first-use discovery stamping the issuer it had
    just resolved) no longer exists; the db.py rule it relies on still governs admin writes, which is
    what this now covers."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://same.example.com/mcp"
    existing.credentials = None
    existing.issuer = None
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        issuer="https://discovered-idp.example.com",
        authorization_url="https://discovered-idp.example.com/authorize",
        token_url="https://discovered-idp.example.com/token",
        oauth2_flow="authorization_code",
    )
    await update_mcp_server(mock_prisma, data, "some-admin@example.com")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["issuer"] == "https://discovered-idp.example.com"
    assert data_dict["authorization_url"] == "https://discovered-idp.example.com/authorize"
    assert data_dict["token_url"] == "https://discovered-idp.example.com/token"
    assert data_dict.get("oauth2_flow") == "authorization_code"


@pytest.mark.asyncio
async def test_unchanged_url_does_not_clear_oauth_fields():
    """A partial update that resends the same url (or omits it) must not clear the OAuth fields, so a
    routine save does not force needless re-discovery."""
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.auth_type = "oauth2"
    existing.url = "https://same.example.com/mcp"
    existing.credentials = None
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="my-test-server", url="https://same.example.com/mcp")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    for preserved_field in ("issuer", "authorization_url", "token_url", "registration_url"):
        assert preserved_field not in data_dict, f"{preserved_field} must not be cleared when url is unchanged"


@pytest.mark.asyncio
async def test_auth_type_switch_keeps_explicitly_provided_flow_fields():
    """Fields explicitly provided alongside the auth_type switch must survive it."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        auth_type="oauth2_token_exchange",
        token_exchange_endpoint="https://idp.example.com/oauth2/token",
    )

    data_dict = await _run_update_with_existing(data, existing_auth_type="oauth2")

    assert data_dict["token_exchange_endpoint"] == "https://idp.example.com/oauth2/token"
    assert data_dict["token_url"] is None


@pytest.mark.asyncio
async def test_auth_type_switch_to_client_forwarded_keeps_explicit_dcr_bridge():
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        auth_type="true_passthrough",
        dcr_bridge=True,
    )

    data_dict = await _run_update_with_existing(data, existing_auth_type="oauth2")

    assert data_dict["dcr_bridge"] is True
    assert data_dict["oauth2_flow"] is None


@pytest.mark.asyncio
async def test_auth_type_switch_back_to_oauth2_clears_token_exchange_fields():
    """The reverse switch must not leave token-exchange settings behind to
    silently reactivate if the server is later switched back."""
    data = UpdateMCPServerRequest(server_id="my-test-server", auth_type="oauth2")

    data_dict = await _run_update_with_existing(data, existing_auth_type="oauth2_token_exchange")

    assert data_dict["token_exchange_endpoint"] is None
    assert data_dict["audience"] is None
    assert data_dict["subject_token_type"] is None
    assert data_dict["token_exchange_profile"] is None


@pytest.mark.asyncio
async def test_unchanged_auth_type_does_not_clear_flow_fields():
    """An update that keeps the auth_type must not touch flow-scoped fields, so a
    legacy OBO server using token_url as its exchange endpoint keeps working."""
    data = UpdateMCPServerRequest(
        server_id="my-test-server",
        auth_type="oauth2_token_exchange",
        allowed_tools=["foo"],
    )

    data_dict = await _run_update_with_existing(data, existing_auth_type="oauth2_token_exchange")

    for flow_field in (
        "authorization_url",
        "token_url",
        "registration_url",
        "oauth2_flow",
        "dcr_bridge",
        "token_exchange_endpoint",
        "audience",
        "subject_token_type",
        "token_exchange_profile",
    ):
        assert flow_field not in data_dict


@pytest.mark.asyncio
async def test_create_still_writes_defaults():
    """
    Regression guard: create (POST) must keep writing defaults so DB columns
    without a default get populated. exclude_unset is update-only.
    """
    mock_prisma = _mock_prisma()
    data = NewMCPServerRequest(
        server_id="new-server",
        url="https://example.com/mcp",
        transport="http",
    )

    await create_mcp_server(mock_prisma, data, "test-user")

    data_dict = mock_prisma.db.litellm_mcpservertable.create.call_args[1]["data"]

    assert data_dict["transport"] == "http"
    # is_byok is force-written on create.
    assert data_dict["is_byok"] is False
    # alias key is always present on create (even if None).
    assert "alias" in data_dict
    # audit fields set by create_mcp_server.
    assert data_dict["created_by"] == "test-user"
    assert data_dict["updated_by"] == "test-user"


# ── token-exchange blob → column normalization ────────────────────────────────
#
# token_exchange_endpoint / audience / subject_token_type have dedicated columns;
# their MCPCredentials copies are a legacy shape. Writes must lift blob values
# into the columns and strip them from the stored blob so the read-time
# ``column or blob`` fallback can never resurrect a stale blob value after the
# column is cleared.


@pytest.fixture(autouse=True)
def _salt_key(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-9876")


def _existing_row(auth_type: str, credentials: dict | None = None):
    existing = MagicMock()
    existing.auth_type = auth_type
    existing.credentials = json.dumps(credentials) if credentials is not None else None
    existing.token_exchange_endpoint = None
    existing.audience = None
    existing.subject_token_type = None
    existing.token_exchange_profile = None
    return existing


@pytest.mark.asyncio
async def test_create_lifts_blob_token_exchange_settings_into_columns():
    """The legacy REST shape (TE settings inside ``credentials``) must land in
    the dedicated columns, and the stored blob must not keep a copy."""
    mock_prisma = _mock_prisma()
    data = NewMCPServerRequest(
        server_id="te-server",
        url="https://example.com/mcp",
        transport="http",
        auth_type="oauth2_token_exchange",
        credentials={
            "client_id": "cid",
            "client_secret": "sec",
            "token_exchange_endpoint": "https://idp.example.com/oauth2/token",
            "audience": "api://upstream",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "token_exchange_profile": "entra_obo",
        },
    )

    await create_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.create.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] == "https://idp.example.com/oauth2/token"
    assert data_dict["audience"] == "api://upstream"
    assert data_dict["subject_token_type"] == "urn:ietf:params:oauth:token-type:jwt"
    assert data_dict["token_exchange_profile"] == "entra_obo"
    stored_blob = json.loads(data_dict["credentials"])
    for te_field in ("token_exchange_endpoint", "audience", "subject_token_type", "token_exchange_profile"):
        assert te_field not in stored_blob
    assert "client_id" in stored_blob


@pytest.mark.asyncio
async def test_create_explicit_column_wins_over_blob_copy():
    mock_prisma = _mock_prisma()
    data = NewMCPServerRequest(
        server_id="te-server",
        url="https://example.com/mcp",
        transport="http",
        auth_type="oauth2_token_exchange",
        token_exchange_endpoint="https://top-level.example.com/token",
        credentials={"client_id": "cid", "token_exchange_endpoint": "https://blob.example.com/token"},
    )

    await create_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.create.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] == "https://top-level.example.com/token"
    assert "token_exchange_endpoint" not in json.loads(data_dict["credentials"])


@pytest.mark.asyncio
async def test_credentials_merge_migrates_legacy_blob_te_settings():
    """A same-auth credentials update on a legacy row (TE settings in the blob,
    columns null) must move the settings to the columns and drop them from the
    merged blob."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2_token_exchange",
        credentials={
            "client_id": "enc-old-cid",
            "token_exchange_endpoint": "https://legacy-idp.example.com/token",
            "audience": "api://legacy",
            "token_exchange_profile": "entra_obo",
        },
    )
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="te-server",
        auth_type="oauth2_token_exchange",
        credentials={"client_id": "new-cid"},
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] == "https://legacy-idp.example.com/token"
    assert data_dict["audience"] == "api://legacy"
    assert data_dict["token_exchange_profile"] == "entra_obo"
    merged_blob = json.loads(data_dict["credentials"])
    for te_field in ("token_exchange_endpoint", "audience", "subject_token_type", "token_exchange_profile"):
        assert te_field not in merged_blob


@pytest.mark.asyncio
async def test_cleared_column_is_not_resurrected_by_legacy_blob_value():
    """The Greptile scenario: explicitly clearing the column (to re-enable
    RFC 9728/8414 discovery) while the legacy blob still holds an endpoint must
    NOT resurrect the blob value — the explicit null wins and the blob copy is
    stripped."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2_token_exchange",
        credentials={"client_id": "enc-old-cid", "token_exchange_endpoint": "https://dead-idp.example.com/token"},
    )
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="te-server",
        auth_type="oauth2_token_exchange",
        token_exchange_endpoint=None,
        credentials={"client_id": "new-cid"},
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] is None
    assert "token_exchange_endpoint" not in json.loads(data_dict["credentials"])


@pytest.mark.asyncio
async def test_merge_strips_blob_te_copy_when_column_already_set():
    """When the row already has a column value, the blob copy is shadowed at
    read time anyway — the merge must strip it rather than carry it forward."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2_token_exchange",
        credentials={"client_id": "enc-old-cid", "token_exchange_endpoint": "https://blob-copy.example.com/token"},
    )
    existing.token_exchange_endpoint = "https://column.example.com/token"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="te-server",
        auth_type="oauth2_token_exchange",
        credentials={"client_id": "new-cid"},
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    # Column untouched by this update (not in payload), blob copy gone.
    assert "token_exchange_endpoint" not in data_dict
    assert "token_exchange_endpoint" not in json.loads(data_dict["credentials"])


@pytest.mark.asyncio
async def test_auth_type_switch_clears_flow_fields_with_external_fields_set():
    """The management endpoint passes ``fields_set`` explicitly (PUT
    /v1/mcp/server). The auth-switch clearing must fire on that path too — it is
    gated on ``data.auth_type``/the existing row, not on how fields_set arrives."""
    mock_prisma = _mock_prisma()
    existing = _existing_row("oauth2")
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="te-server", auth_type="oauth2_token_exchange")
    await update_mcp_server(mock_prisma, data, "test-user", fields_set=set(data.fields_set()))
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    for stale_field in (
        "authorization_url",
        "token_url",
        "registration_url",
        "oauth2_flow",
        "token_exchange_endpoint",
        "audience",
        "subject_token_type",
        "token_exchange_profile",
    ):
        assert data_dict[stale_field] is None, f"{stale_field} must be cleared via the fields_set path"


@pytest.mark.asyncio
async def test_explicit_clear_without_credentials_purges_legacy_blob_copy():
    """Clearing a column in an update that does not touch credentials must strip
    the legacy blob copy too — otherwise the next credentials update's
    migrate-on-write would repopulate the column the admin just cleared."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2_token_exchange",
        credentials={"client_id": "enc-old-cid", "token_exchange_endpoint": "https://dead-idp.example.com/token"},
    )
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="te-server", token_exchange_endpoint=None)
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] is None
    stored_blob = json.loads(data_dict["credentials"])
    assert "token_exchange_endpoint" not in stored_blob
    # Unrelated blob keys (encrypted secrets) survive untouched.
    assert stored_blob["client_id"] == "enc-old-cid"


@pytest.mark.asyncio
async def test_explicit_te_write_without_credentials_migrates_other_legacy_fields():
    """A no-credentials update that writes one token-exchange column migrates the
    whole row: untouched null columns are lifted from the blob, and every blob
    copy is stripped."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2_token_exchange",
        credentials={
            "client_id": "enc-old-cid",
            "token_exchange_endpoint": "https://legacy-idp.example.com/token",
            "audience": "api://legacy",
        },
    )
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="te-server", audience="api://new")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["audience"] == "api://new"
    assert data_dict["token_exchange_endpoint"] == "https://legacy-idp.example.com/token"
    stored_blob = json.loads(data_dict["credentials"])
    for te_field in ("token_exchange_endpoint", "audience", "subject_token_type"):
        assert te_field not in stored_blob


@pytest.mark.asyncio
async def test_te_update_without_blob_te_keys_leaves_credentials_untouched():
    """A no-credentials column write on a row whose blob has no legacy copies
    must not rewrite the credentials blob at all."""
    mock_prisma = _mock_prisma()
    existing = _existing_row("oauth2_token_exchange", credentials={"client_id": "enc-old-cid"})
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="te-server", token_exchange_endpoint="https://new.example.com/token")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert data_dict["token_exchange_endpoint"] == "https://new.example.com/token"
    assert "credentials" not in data_dict


# ── client-forwarded credential class: true_passthrough <-> oauth_delegate share one
# stored-app shape, so a switch between them must MERGE (keep the declared app), not REPLACE ──


@pytest.mark.asyncio
async def test_cf_pair_switch_without_credentials_keeps_stored_app_and_endpoints():
    """true_passthrough -> oauth_delegate with no credentials in the update must not clear the
    stored client or null the endpoint columns: both modes use the same declared app and relay."""
    mock_prisma = _mock_prisma()
    existing = _existing_row("true_passthrough", credentials={"client_id": "enc-A", "client_secret": "enc-B"})
    existing.authorization_url = "https://provider.example/authorize"
    existing.token_url = "https://provider.example/token"
    existing.registration_url = "https://provider.example/register"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="cf-server", auth_type="oauth_delegate")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    assert "credentials" not in data_dict
    for scoped_field in ("authorization_url", "token_url", "registration_url", "oauth2_flow"):
        assert scoped_field not in data_dict, f"{scoped_field} must not be nulled within the CF class"


@pytest.mark.asyncio
async def test_cf_pair_switch_with_partial_credentials_merges_not_replaces():
    """oauth_delegate update carrying only client_id onto a true_passthrough row must MERGE, so the
    stored client_secret survives instead of being dropped by a REPLACE."""
    mock_prisma = _mock_prisma()
    existing = _existing_row("true_passthrough", credentials={"client_id": "enc-A", "client_secret": "enc-B"})
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="cf-server", auth_type="oauth_delegate", credentials={"client_id": "B"})
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    merged = json.loads(data_dict["credentials"])
    assert merged["client_secret"] == "enc-B"
    assert merged["client_id"] != "enc-A"


@pytest.mark.asyncio
async def test_null_existing_auth_type_to_cf_counts_as_changed_and_clears_blob():
    """A legacy row with NULL auth_type switched to a client-forwarded mode is a cross-class change,
    so the stale blob must be cleared (the two change predicates must agree on this)."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(None, credentials={"client_id": "enc-old"})
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(server_id="cf-server", auth_type="true_passthrough")
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    # The clear must reach prisma as Json(None) (SQL null), never a raw None, which prisma rejects.
    assert isinstance(data_dict["credentials"], Json)
    assert getattr(data_dict["credentials"], "data", "x") is None


@pytest.mark.asyncio
async def test_client_rotation_strips_legacy_minted_token_keys():
    """Rotating the client on a same-class row must drop stale minted token material the update did
    not set, so an old access_token/refresh_token never rides forward under the new client."""
    mock_prisma = _mock_prisma()
    existing = _existing_row(
        "oauth2", credentials={"client_id": "A", "access_token": "T", "refresh_token": "R", "expires_in": 3600}
    )
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    data = UpdateMCPServerRequest(
        server_id="oauth2-server", auth_type="oauth2", credentials={"client_id": "B", "client_secret": "S"}
    )
    await update_mcp_server(mock_prisma, data, "test-user")
    data_dict = mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]

    merged = json.loads(data_dict["credentials"])
    assert "access_token" not in merged
    assert "refresh_token" not in merged
    assert "expires_in" not in merged
    assert "client_secret" in merged


@pytest.mark.asyncio
async def test_cf_to_non_cf_switch_clears_dcr_bridge():
    """A cross-class switch OUT of a client-forwarded mode (true_passthrough -> api_key) must clear
    dcr_bridge: the switch is cross-class so the flow-scoped sweep runs and nulls it, leaving no stale
    dcr_bridge=True on a row that no longer supports it."""
    data = UpdateMCPServerRequest(server_id="s", auth_type="api_key")
    data_dict = await _run_update_with_existing(data, existing_auth_type="true_passthrough")
    assert data_dict["dcr_bridge"] is None


@pytest.mark.asyncio
async def test_cf_pair_switch_does_not_clear_dcr_bridge():
    """A within-class switch (true_passthrough <-> oauth_delegate) is not a credential-class change, so
    the flow-scoped sweep does not run and dcr_bridge is left intact (both modes use the DCR bridge)."""
    data = UpdateMCPServerRequest(server_id="s", auth_type="oauth_delegate")
    data_dict = await _run_update_with_existing(data, existing_auth_type="true_passthrough")
    assert "dcr_bridge" not in data_dict


def _mock_toolset_prisma():
    """A prisma double whose update answers with a row the reader can expand, so the
    call under test returns instead of failing inside the row mapper."""
    updated_row = MagicMock()
    updated_row.model_dump.return_value = {
        "toolset_id": "ts-1",
        "toolset_name": "ops",
        "description": None,
        "tools": "[]",
    }
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_mcptoolsettable = AsyncMock()
    mock_prisma.db.litellm_mcptoolsettable.update = AsyncMock(return_value=updated_row)
    return mock_prisma


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["lock", "read", "write", "commit"])
async def test_toolset_audit_falls_back_only_after_a_failed_snapshot(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    from typing import Final

    from litellm.proxy.mcp_server.toolset_db import update_mcp_toolset
    from litellm.types.mcp_server.mcp_toolset import UpdateMCPToolsetRequest

    client: Final = _mock_toolset_prisma()
    fallback: Final = client.db.litellm_mcptoolsettable.update
    transaction: Final = client.tx.return_value
    tx: Final = transaction.__aenter__.return_value
    tx.execute_raw = AsyncMock()
    table: Final = tx.litellm_mcptoolsettable
    table.find_unique = AsyncMock(return_value=None)
    table.update = AsyncMock(return_value=fallback.return_value)
    point: Final = {
        "lock": tx.execute_raw,
        "read": table.find_unique,
        "write": table.update,
        "commit": transaction.__aexit__,
    }
    point[failure].side_effect = RuntimeError(failure)
    request: Final = UpdateMCPToolsetRequest(toolset_id="ts-1", description="updated")
    if failure in ("lock", "read"):
        saved: Final = await update_mcp_toolset(client, request, "user", snapshot_before=lambda _: None)
        assert saved is not None
        assert transaction.__aexit__.await_args.args[0] is RuntimeError
        table.update.assert_not_awaited()
        fallback.assert_awaited_once()
        assert "Cannot snapshot MCP toolset ts-1 for audit: RuntimeError" in caplog.messages
    else:
        with pytest.raises(RuntimeError, match=failure):
            await update_mcp_toolset(client, request, "user", snapshot_before=lambda _: None)
        table.update.assert_awaited_once()
        fallback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("audited", [True, False])
async def test_editing_a_toolset_that_was_just_deleted_reports_it_missing(audited: bool) -> None:
    from typing import Final

    from litellm.proxy.mcp_server.toolset_db import update_mcp_toolset
    from litellm.types.mcp_server.mcp_toolset import MCPToolset, UpdateMCPToolsetRequest

    client: Final = _mock_toolset_prisma()
    client.db.litellm_mcptoolsettable.update = AsyncMock(return_value=None)
    tx: Final = client.tx.return_value.__aenter__.return_value
    tx.execute_raw = AsyncMock()
    tx.litellm_mcptoolsettable.find_unique = AsyncMock(return_value=None)
    tx.litellm_mcptoolsettable.update = AsyncMock(return_value=None)
    snapshots: Final[list[MCPToolset]] = []

    saved: Final = await update_mcp_toolset(
        client,
        UpdateMCPToolsetRequest(toolset_id="gone", description="updated"),
        "user",
        snapshot_before=snapshots.append if audited else None,
    )

    assert saved is None
    assert snapshots == []


@pytest.mark.asyncio
async def test_deleting_a_toolset_that_is_already_gone_reports_it_missing() -> None:
    from typing import Final

    from litellm.proxy.mcp_server.toolset_db import delete_mcp_toolset

    client: Final = _mock_toolset_prisma()
    client.db.litellm_mcptoolsettable.delete = AsyncMock(return_value=None)

    assert await delete_mcp_toolset(client, "gone") is None


async def _run_toolset_update(payload: dict) -> dict:
    """The columns PUT /v1/mcp/toolset writes for this payload, minus the audit stamp
    every write carries. The prisma double is injected, so nothing is patched."""
    from litellm.proxy.mcp_server.toolset_db import update_mcp_toolset
    from litellm.types.mcp_server.mcp_toolset import UpdateMCPToolsetRequest

    mock_prisma = _mock_toolset_prisma()
    await update_mcp_toolset(mock_prisma, UpdateMCPToolsetRequest.model_validate(payload), "test-user")
    written = dict(mock_prisma.db.litellm_mcptoolsettable.update.call_args[1]["data"])
    assert written["updated_by"] == "test-user"
    return {name: value for name, value in written.items() if name != "updated_by"}


@pytest.mark.asyncio
async def test_toolset_partial_update_clears_description_on_explicit_null():
    """The dump used to drop None, so a null description could never clear the stored
    one: the toolset kept a description its owner had deleted."""
    assert await _run_toolset_update({"toolset_id": "ts-1", "description": None}) == {"description": None}


@pytest.mark.asyncio
async def test_toolset_partial_update_omits_the_fields_the_caller_left_out():
    tools = [{"server_id": "s1", "tool_name": "alpha"}]
    assert await _run_toolset_update({"toolset_id": "ts-1", "tools": tools}) == {"tools": json.dumps(tools)}


@pytest.mark.asyncio
async def test_toolset_partial_update_ignores_null_tools_rather_than_revoking_them():
    """A client that sends tools=null means "leave the selection alone", so the grants
    survive. Clearing them is an explicit [], which cannot be confused with an omitted
    field; treating null as a clear would silently revoke every tool the toolset grants."""
    assert await _run_toolset_update({"toolset_id": "ts-1", "tools": None, "description": "kept"}) == {
        "description": "kept"
    }


@pytest.mark.asyncio
async def test_toolset_partial_update_empties_the_selection_on_an_explicit_empty_list():
    assert await _run_toolset_update({"toolset_id": "ts-1", "tools": []}) == {"tools": "[]"}


@pytest.mark.asyncio
async def test_toolset_partial_update_ignores_a_null_name():
    """A toolset always has a name, so a null toolset_name is a no-op, not a clear
    that would write a NOT NULL column to null."""
    assert await _run_toolset_update({"toolset_id": "ts-1", "toolset_name": None, "description": "kept"}) == {
        "description": "kept"
    }


def _conflict_row(server_id: str = "other-server"):
    return models.LiteLLM_MCPServerTable.model_construct(
        server_id=server_id, server_name="taken", alias="taken", transport="http", env={}, env_vars=[]
    )


@pytest.mark.asyncio
async def test_find_identifier_conflict_reports_alias_hit():
    """A stored row matching the incoming alias yields a conflict naming it.

    Case-insensitive and cross-field matching is exercised end to end against
    real Postgres by test_duplicate_alias_is_rejected_so_tool_prefixes_cannot_collide.
    """
    from litellm.proxy.mcp_server.db import (
        find_mcp_server_identifier_conflict,
    )

    mock_prisma = _mock_prisma()
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(return_value=_conflict_row())

    conflict = await find_mcp_server_identifier_conflict(
        mock_prisma, server_name="new-name", alias="taken", exclude_server_id="my-server"
    )

    assert conflict is not None
    assert conflict.field == "alias"
    assert conflict.value == "taken"
    assert conflict.server_id == "other-server"


@pytest.mark.asyncio
async def test_find_identifier_conflict_reports_server_name_when_alias_is_free():
    """alias is checked first so the reported field is deterministic; a clean
    alias does not mask a colliding server_name."""
    from litellm.proxy.mcp_server.db import (
        find_mcp_server_identifier_conflict,
    )

    mock_prisma = _mock_prisma()
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(side_effect=[None, _conflict_row()])

    conflict = await find_mcp_server_identifier_conflict(
        mock_prisma, server_name="taken", alias="free", exclude_server_id=None
    )

    assert conflict is not None
    assert conflict.field == "server_name"


@pytest.mark.asyncio
async def test_find_identifier_conflict_returns_none_when_free():
    from litellm.proxy.mcp_server.db import (
        find_mcp_server_identifier_conflict,
    )

    conflict = await find_mcp_server_identifier_conflict(
        _mock_prisma(), server_name="fresh", alias="fresh", exclude_server_id=None
    )

    assert conflict is None


@pytest.mark.asyncio
async def test_update_writing_alias_returns_conflict_instead_of_row():
    from litellm.proxy.mcp_server.db import McpIdentifierConflict

    mock_prisma = _mock_prisma()
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(return_value=_conflict_row())

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", alias="taken"),
        "test-user",
    )

    assert isinstance(result, McpIdentifierConflict)


@pytest.mark.asyncio
async def test_update_without_identifier_fields_returns_the_row():
    mock_prisma = _mock_prisma()

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", allowed_tools=["foo"]),
        "test-user",
    )

    assert result is not None


@pytest.mark.asyncio
async def test_update_writing_free_alias_returns_the_row():
    mock_prisma = _mock_prisma()

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", alias="fresh-alias"),
        "test-user",
    )

    assert result is not None


@pytest.mark.asyncio
async def test_clearing_alias_conflicts_on_the_fallback_server_name():
    """alias: null drops the tool prefix to the stored server_name, which may
    already belong to another row, so that name goes through the conflict check."""
    from litellm.proxy.mcp_server.db import McpIdentifierConflict

    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.server_name = "taken"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(return_value=_conflict_row())

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", alias=None),
        "test-user",
        fields_set={"server_id", "alias"},
    )

    assert isinstance(result, McpIdentifierConflict)
    assert result.field == "server_name"


@pytest.mark.asyncio
async def test_clearing_alias_to_empty_string_conflicts_on_the_fallback_server_name():
    """alias: "" publishes the stored server_name as the tool prefix, just like
    alias: null, so the fallback name must go through the conflict check too."""
    from litellm.proxy.mcp_server.db import McpIdentifierConflict

    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.server_name = "taken"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)
    mock_prisma.db.litellm_mcpservertable.find_first = AsyncMock(return_value=_conflict_row())

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", alias=""),
        "test-user",
        fields_set={"server_id", "alias"},
    )

    assert isinstance(result, McpIdentifierConflict)
    assert result.field == "server_name"


@pytest.mark.asyncio
async def test_clearing_alias_with_free_server_name_returns_the_row():
    mock_prisma = _mock_prisma()
    existing = MagicMock()
    existing.server_name = "free-name"
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=existing)

    result = await update_mcp_server(
        mock_prisma,
        UpdateMCPServerRequest(server_id="my-test-server", alias=None),
        "test-user",
        fields_set={"server_id", "alias"},
    )

    assert result is not None


@pytest.mark.asyncio
async def test_register_and_update_bodies_never_write_pinned_tools():
    """Only POST /v1/mcp/server/{id}/pin sets the pin; a pinned_tools field in a request body is dropped."""
    body_pin = {"list_notes": {"description": "List notes", "input_schema": {}}}

    updated = await _run_update(
        UpdateMCPServerRequest.model_validate(
            {"server_id": "my-test-server", "allowed_tools": ["foo"], "pinned_tools": body_pin}
        )
    )
    assert "pinned_tools" not in updated

    mock_prisma = _mock_prisma()
    await create_mcp_server(
        mock_prisma,
        NewMCPServerRequest.model_validate(
            {"server_id": "new-server", "url": "https://example.com/mcp", "transport": "http", "pinned_tools": body_pin}
        ),
        "test-user",
    )
    assert "pinned_tools" not in mock_prisma.db.litellm_mcpservertable.create.call_args[1]["data"]


@pytest.mark.asyncio
async def test_set_mcp_server_pinned_tools_writes_the_snapshot_and_null_clears_it():
    mock_prisma = _mock_prisma()
    mock_prisma.db.litellm_mcpservertable.find_unique = AsyncMock(return_value=MagicMock())
    pinned = {"list_notes": PinnedMCPTool(description="List notes", input_schema={"type": "object"})}

    record = await set_mcp_server_pinned_tools(mock_prisma, "test-server", pinned, "admin")

    written = mock_prisma.db.litellm_mcpservertable.update.call_args[1]
    assert written["where"] == {"server_id": "test-server"}
    assert json.loads(written["data"]["pinned_tools"]) == {
        "list_notes": {"description": "List notes", "input_schema": {"type": "object"}}
    }
    assert written["data"]["updated_by"] == "admin"
    assert record is not None and record.server_id == "test-server"

    await set_mcp_server_pinned_tools(mock_prisma, "test-server", None, "admin")
    assert mock_prisma.db.litellm_mcpservertable.update.call_args[1]["data"]["pinned_tools"] == "{}"


@pytest.mark.asyncio
async def test_set_mcp_server_pinned_tools_on_a_missing_server_writes_nothing():
    mock_prisma = _mock_prisma()
    mock_prisma.db.litellm_mcpservertable.find_unique.return_value = None

    assert await set_mcp_server_pinned_tools(mock_prisma, "ghost", None, "admin") is None
    mock_prisma.db.litellm_mcpservertable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_only", [False, True])
async def test_protocol_update_revalidates_current_stored_configuration_before_writing(protocol_only: bool):
    prisma = _mock_prisma()
    table = prisma.db.litellm_mcpservertable
    table.find_unique.return_value = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="sse" if protocol_only else "http",
        mcp_info={} if protocol_only else {"protocol_version": "2026-07-28"}, env={}, env_vars=[],
    )
    payload = UpdateMCPServerRequest.model_validate({
        "server_id": "test-server",
        **({"mcp_info": {"protocol_version": "2026-07-28"}} if protocol_only else {"transport": "sse", "url": "https://upstream.example/sse"}),
    })
    with pytest.raises(HTTPException) as error:
        await update_mcp_server(prisma, payload, "admin")
    assert error.value.status_code == 400
    assert "Modern MCP requires HTTP or stdio" in str(error.value.detail)
    table.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("clear_alias", [False, True])
async def test_protocol_update_preserves_missing_server_without_writing(clear_alias: bool):
    prisma = _mock_prisma()
    table = prisma.db.litellm_mcpservertable
    table.find_unique.return_value = None
    payload = UpdateMCPServerRequest.model_validate({
        "server_id": "missing", "mcp_info": {"protocol_version": "2026-07-28"},
        **({"alias": None} if clear_alias else {}),
    })
    result = await update_mcp_server(prisma, payload, "admin")
    assert result is None
    table.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("changed,previous_issuer", [
    ({"url": "https://new.example/mcp"}, None),
    ({"issuer": "https://new.example"}, "https://old.example"),
    ({"url": "https://new.example/mcp", "auth_type": "api_key"}, "https://old.example"),
])
async def test_upstream_identity_edit_drops_previous_oauth_client(changed, previous_issuer):
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://old.example/mcp", issuer=previous_issuer,
        credentials=json.dumps({"client_id": "old-client", "client_secret": "old-secret", "upstream_resource": "api://resource"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    await update_mcp_server(prisma, UpdateMCPServerRequest(server_id="test-server", **changed), "test-user")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    assert "credentials" in written
    credentials = json.loads(written["credentials"])
    assert "client_id" not in credentials
    assert "client_secret" not in credentials
    assert credentials["upstream_resource"] == "api://resource"


@pytest.mark.asyncio
@pytest.mark.parametrize("issuer", ["https://old.example/", "https://OLD.example:443"])
async def test_distinct_issuer_identifier_edit_discards_registered_client(issuer):
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://resource.example/mcp", issuer="https://old.example",
        credentials=json.dumps({"client_id": "old-client", "dcr_issuer": "https://old.example"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    await update_mcp_server(prisma, UpdateMCPServerRequest(server_id="test-server", issuer=issuer), "test-user")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    assert "client_id" not in json.loads(written["credentials"])
    assert written["issuer"] == issuer


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_issuer,binding", [("https://idp.example", None), (None, "https://idp.example")])
@pytest.mark.parametrize("submitted_tokens", [None, {"access_token": "old-token", "refresh_token": "old-refresh", "expires_in": 3600}, {"access_token": "fresh-token", "refresh_token": "fresh-refresh", "expires_in": 3600}])
async def test_url_edit_preserves_client_bound_to_previous_known_issuer_without_old_tokens(previous_issuer, binding, submitted_tokens):
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://resource.example/mcp", issuer=previous_issuer,
        credentials=json.dumps({"client_id": "static-client", "client_secret": "static-secret", "dcr_issuer": binding,
                                "access_token": "old-token", "refresh_token": "old-refresh", "expires_in": 3600,
                                "token_endpoint_auth_method": "client_secret_basic"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    await update_mcp_server(prisma, UpdateMCPServerRequest(server_id="test-server", url=existing.url + "?v=2", **({"credentials": submitted_tokens} if submitted_tokens is not None else {})), "test-user")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    credentials = json.loads(written["credentials"])
    assert credentials["client_id"] == "static-client"
    assert credentials["client_secret"] == "static-secret"
    assert credentials["dcr_issuer"] == "https://idp.example"
    assert credentials["dcr_server_url"] == existing.url
    assert "access_token" not in credentials
    assert "refresh_token" not in credentials
    assert "expires_in" not in credentials
    assert credentials["token_endpoint_auth_method"] == "client_secret_basic"
    assert written["issuer"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [0, 1])
async def test_registration_write_requires_unchanged_server_revision(changed):
    from datetime import datetime, timezone

    from litellm.proxy.mcp_server.db import _update_mcp_server_row

    prisma = _mock_prisma()
    table = prisma.db.litellm_mcpservertable
    revision = datetime.now(timezone.utc)
    table.update_many.return_value = changed
    result = await _update_mcp_server_row(
        prisma, server_id="test-server", data_dict={"credentials": "{}"}, expected_updated_at=revision,
    )
    table.update_many.assert_awaited_once_with(
        where={"server_id": "test-server", "updated_at": revision}, data={"credentials": "{}"},
    )
    table.update.assert_not_awaited()
    assert (result is not None) is bool(changed)
    if changed:
        assert result.server_id == "test-server"
    else:
        table.find_unique.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "rotate"])
async def test_explicit_oauth_client_write_binds_to_server_identity(operation):
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://resource.example/mcp", issuer="https://idp.example",
        credentials=json.dumps({"client_id": "old-client"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    if operation == "create":
        await create_mcp_server(prisma, NewMCPServerRequest(
            server_name="bound-client", transport="http", auth_type="oauth2",
            url=existing.url, issuer=existing.issuer, credentials={"client_id": "new-client"},
        ), "admin")
        written = prisma.db.litellm_mcpservertable.create.call_args.kwargs["data"]
    else:
        await update_mcp_server(prisma, UpdateMCPServerRequest(
            server_id=existing.server_id, credentials={"client_id": "new-client"},
        ), "admin")
        written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    credentials = json.loads(written["credentials"])
    assert credentials["dcr_issuer"] == existing.issuer
    assert credentials["dcr_server_url"] == existing.url


@pytest.mark.asyncio
async def test_unrelated_edit_does_not_backfill_legacy_oauth_binding():
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://resource.example/mcp", issuer="https://idp.example",
        credentials=json.dumps({"client_id": "legacy-client"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    await update_mcp_server(prisma, UpdateMCPServerRequest(
        server_id=existing.server_id, credentials={"scopes": ["tools.read"]},
    ), "admin")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    credentials = json.loads(written["credentials"])
    assert credentials["client_id"] == "legacy-client"
    assert "dcr_issuer" not in credentials
    assert "dcr_server_url" not in credentials


@pytest.mark.asyncio
async def test_issuer_edit_does_not_rebind_resubmitted_saved_client():
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://old.example/mcp", issuer="https://old.example",
        credentials=json.dumps({"client_id": "saved-client", "client_secret": "saved-secret"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    await update_mcp_server(prisma, UpdateMCPServerRequest(
        server_id=existing.server_id, url="https://new.example/mcp", issuer="https://new.example",
        credentials={"client_id": "saved-client", "client_secret": "saved-secret"},
    ), "admin")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    credentials = json.loads(written["credentials"])
    assert "client_id" not in credentials
    assert "client_secret" not in credentials


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [
    {"client_secret": "replacement-secret"},
    {"client_secret": "old-secret", "token_endpoint_auth_method": "client_secret_basic"},
    {"client_secret": None},
    {"dcr_issuer": "https://new.example", "dcr_server_url": "https://new.example/mcp"},
])
async def test_issuer_edit_preserves_replacement_with_same_client_id(replacement):
    prisma = _mock_prisma()
    existing = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server", transport="http", auth_type="oauth2",
        url="https://old.example/mcp", issuer="https://old.example",
        credentials=json.dumps({"client_id": "shared-client", "client_secret": "old-secret"}),
    )
    prisma.db.litellm_mcpservertable.find_unique.return_value = existing
    submitted = {"client_id": "shared-client", **replacement}
    await update_mcp_server(prisma, UpdateMCPServerRequest(
        server_id=existing.server_id, url="https://new.example/mcp", issuer="https://new.example",
        credentials=submitted,
    ), "admin")
    written = prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]
    credentials = decrypt_credentials(json.loads(written["credentials"]))
    assert credentials["client_id"] == "shared-client"
    assert credentials["dcr_issuer"] == "https://new.example"
    assert credentials["dcr_server_url"] == "https://new.example/mcp"
    assert credentials.get("client_secret") == replacement.get("client_secret")
    assert credentials.get("token_endpoint_auth_method") == replacement.get("token_endpoint_auth_method")


_VENDOR_ISSUER: Final = "https://app.vendor.example"
_VENDOR_URL: Final = "https://mcp.vendor.example/mcp"
_VENDOR_CLIENT: Final = {"client_id": "vendor-client", "client_secret": "vendor-secret"}
_PUBLIC_CLIENT: Final = {"client_id": "vendor-client"}
_METHOD_CLIENT: Final = {**_VENDOR_CLIENT, "token_endpoint_auth_method": "client_secret_basic"}
_BOUND: Final = {"dcr_issuer": _VENDOR_ISSUER, "dcr_server_url": _VENDOR_URL}
_MINTED: Final = {"access_token": "old-access", "refresh_token": "old-refresh", "expires_in": 3600}


async def _write_over_vendor_row(
    stored: Mapping[str, object],
    submitted: Mapping[str, object] | None,
    previous_issuer: str | None = None,
    **changes: str | None,
) -> Mapping[str, object]:
    prisma: Final = _mock_prisma()
    prisma.db.litellm_mcpservertable.find_unique.return_value = models.LiteLLM_MCPServerTable.model_construct(
        server_id="test-server",
        transport="http",
        auth_type="oauth2",
        url=_VENDOR_URL,
        oauth2_flow="authorization_code",
        issuer=previous_issuer,
        credentials=json.dumps(stored),
    )
    request: Final = UpdateMCPServerRequest.model_validate(
        {
            "server_id": "test-server",
            "issuer": _VENDOR_ISSUER,
            **({} if submitted is None else {"credentials": submitted}),
            **changes,
        }
    )
    await update_mcp_server(prisma, request, "admin")
    return prisma.db.litellm_mcpservertable.update.call_args.kwargs["data"]


def _written_credentials(written: Mapping[str, object]) -> dict[str, object]:
    return dict(decrypt_credentials(json.loads(str(written["credentials"]))))


async def _save_over_vendor_row(
    stored: Mapping[str, object], submitted: Mapping[str, object] | None
) -> dict[str, object]:
    return _written_credentials(await _write_over_vendor_row(stored, submitted))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored,submitted,expected",
    [
        pytest.param(_VENDOR_CLIENT, _VENDOR_CLIENT, {**_VENDOR_CLIENT, **_BOUND}, id="confidential"),
        pytest.param(_METHOD_CLIENT, _VENDOR_CLIENT, {**_METHOD_CLIENT, **_BOUND}, id="auth-method"),
        pytest.param(_PUBLIC_CLIENT, _PUBLIC_CLIENT, {**_PUBLIC_CLIENT, **_BOUND}, id="no-secret"),
        pytest.param(
            {**_VENDOR_CLIENT, "dcr_issuer": _VENDOR_ISSUER, "dcr_server_url": "https://old.vendor.example/mcp"},
            _VENDOR_CLIENT,
            {**_VENDOR_CLIENT, **_BOUND},
            id="bound-by-an-earlier-url-edit",
        ),
        pytest.param({**_VENDOR_CLIENT, **_MINTED}, _VENDOR_CLIENT, {**_VENDOR_CLIENT, **_BOUND}, id="minted-tokens"),
    ],
)
async def test_naming_the_first_issuer_with_the_stored_client_keeps_it(
    stored: Mapping[str, object], submitted: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    assert await _save_over_vendor_row(stored, submitted) == expected


_CLIENT_KEYS: Final = ("client_id", "client_secret")
_BINDING_KEYS: Final = ("dcr_issuer", "dcr_server_url")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored,previous_issuer,changes,absent",
    [
        pytest.param(_VENDOR_CLIENT, "https://other.example", {}, _CLIENT_KEYS, id="stored-issuer"),
        pytest.param(
            {**_VENDOR_CLIENT, "dcr_issuer": "https://other.example"}, None, {}, _CLIENT_KEYS, id="registered-issuer"
        ),
        pytest.param(_VENDOR_CLIENT, None, {"url": "https://new.vendor.example/mcp"}, _CLIENT_KEYS, id="url"),
        pytest.param(_VENDOR_CLIENT, None, {"auth_type": "api_key"}, _BINDING_KEYS, id="auth-type"),
        pytest.param(
            {**_VENDOR_CLIENT, **_BOUND},
            _VENDOR_ISSUER,
            {"issuer": "https://other.example"},
            _CLIENT_KEYS,
            id="moved-after-first-naming",
        ),
        pytest.param(
            {**_VENDOR_CLIENT, **_BOUND}, _VENDOR_ISSUER, {"issuer": None}, _CLIENT_KEYS, id="cleared-after-first-naming"
        ),
    ],
)
async def test_a_stored_client_is_not_carried_to_another_issuer_url_or_auth_type(
    stored: Mapping[str, object],
    previous_issuer: str | None,
    changes: Mapping[str, str | None],
    absent: tuple[str, ...],
) -> None:
    written: Final = await _write_over_vendor_row(stored, _VENDOR_CLIENT, previous_issuer, **changes)

    assert not set(absent) & set(_written_credentials(written))
    assert written["oauth2_flow"] is None


@pytest.mark.asyncio
async def test_a_null_issuer_on_a_row_without_one_keeps_the_client() -> None:
    written: Final = await _write_over_vendor_row(_VENDOR_CLIENT, _VENDOR_CLIENT, issuer=None)

    assert _VENDOR_CLIENT.items() <= _written_credentials(written).items()
    assert "oauth2_flow" not in written


@pytest.mark.asyncio
@pytest.mark.parametrize("submitted", [_PUBLIC_CLIENT, None], ids=["client-id-only", "no-client"])
async def test_naming_the_first_issuer_without_the_secret_drops_the_client(
    submitted: Mapping[str, object] | None,
) -> None:
    written: Final = await _save_over_vendor_row(_VENDOR_CLIENT, submitted)

    assert "client_id" not in written
    assert "client_secret" not in written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored,submitted",
    [
        pytest.param(_VENDOR_CLIENT, {**_VENDOR_CLIENT, "client_secret": "new-secret"}, id="new-secret"),
        pytest.param(_METHOD_CLIENT, {"client_id": "other-client", "client_secret": "other-secret"}, id="another"),
    ],
)
async def test_naming_the_first_issuer_with_a_new_client_stores_it(
    stored: Mapping[str, object], submitted: Mapping[str, object]
) -> None:
    assert await _save_over_vendor_row(stored, submitted) == {**submitted, **_BOUND}


_AUTHORIZE: Final = f"{_VENDOR_ISSUER}/authorize"
_TOKEN: Final = f"{_VENDOR_ISSUER}/token"


async def _name_the_first_issuer(
    stored_settings: Mapping[str, str | None], sent_settings: Mapping[str, str]
) -> tuple[object, Mapping[str, object]]:
    """Name the issuer with the stored client on an identity bound row, through the real binding check."""
    prisma: Final = _mock_prisma()
    table: Final = prisma.db.litellm_mcpservertable
    stored: Final[Mapping[str, object]] = {
        "server_id": "test-server",
        "transport": "http",
        "auth_type": "oauth2",
        "url": _VENDOR_URL,
        "issuer": None,
        "credentials": _VENDOR_CLIENT,
        "oauth_identity_binding": {"mode": "enforce", "issuer": _VENDOR_ISSUER, "audiences": ["vendor-client"]},
        **stored_settings,
    }
    table.find_unique.return_value = models.LiteLLM_MCPServerTable.model_construct(
        **{**stored, "credentials": json.dumps(_VENDOR_CLIENT)}
    )

    async def saved(data: Mapping[str, object], **_: object) -> models.LiteLLM_MCPServerTable:
        credentials: Final = data.get("credentials")
        return models.LiteLLM_MCPServerTable.model_construct(
            **{**stored, **data, "credentials": json.loads(credentials) if isinstance(credentials, str) else None}
        )

    table.update.side_effect = saved
    result: Final = await update_mcp_server(
        prisma,
        UpdateMCPServerRequest.model_validate(
            {
                "server_id": "test-server",
                "issuer": _VENDOR_ISSUER,
                "credentials": _VENDOR_CLIENT,
                **sent_settings,
            }
        ),
        "admin",
    )
    return result, table.update.call_args.kwargs["data"]


@pytest.mark.asyncio
async def test_naming_the_first_issuer_keeps_the_sign_in_flow() -> None:
    result, written = await _name_the_first_issuer(
        {"oauth2_flow": "authorization_code", "authorization_url": _AUTHORIZE}, {"token_url": _TOKEN}
    )

    assert not isinstance(result, McpInvalidIdentityBinding)
    assert written["authorization_url"] is None

    null_secret: Final = await _save_over_vendor_row(_VENDOR_CLIENT, {**_PUBLIC_CLIENT, "client_secret": None})
    assert not null_secret.get("client_secret")

    replaced: Final = {"client_id": "other-client", "client_secret": "other-secret"}
    assert await _save_over_vendor_row({**_VENDOR_CLIENT, **_MINTED}, replaced) == {**replaced, **_BOUND}


@pytest.mark.asyncio
async def test_a_client_kept_for_its_first_issuer_does_not_have_its_flow_written_as_null() -> None:
    _, written = await _name_the_first_issuer(
        {"oauth2_flow": "authorization_code", "authorization_url": _AUTHORIZE}, {"token_url": _TOKEN}
    )

    assert written.get("oauth2_flow", "authorization_code") == "authorization_code"


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("authorization_url", _AUTHORIZE), ("token_url", _TOKEN)])
async def test_naming_the_first_issuer_keeps_the_settings_sent_with_it(field: str, value: str) -> None:
    result, written = await _name_the_first_issuer(
        {"oauth2_flow": "authorization_code", field: value}, {field: value}
    )

    assert not isinstance(result, McpInvalidIdentityBinding)
    assert written[field] == value


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_flow", [None, "client_credentials"])
async def test_naming_the_first_issuer_with_a_sign_in_page_is_interactive(stored_flow: str | None) -> None:
    urls: Final = {"authorization_url": _AUTHORIZE, "token_url": _TOKEN}

    result, written = await _name_the_first_issuer({"oauth2_flow": stored_flow, **urls}, urls)

    assert not isinstance(result, McpInvalidIdentityBinding)
    assert written["oauth2_flow"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_flow,sent_flow", [(None, "authorization_code"), ("authorization_code", "client_credentials")]
)
async def test_naming_the_first_issuer_stores_a_sent_flow(stored_flow: str | None, sent_flow: str) -> None:
    _, written = await _name_the_first_issuer({"oauth2_flow": stored_flow}, {"oauth2_flow": sent_flow})

    assert written["oauth2_flow"] == sent_flow
