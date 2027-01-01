import asyncio
import base64
import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Final, get_args
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from mcp.types import CallToolResult, TextContent

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import limits, service
from litellm.proxy.mcp_server.artifact_tools import (
    ARTIFACTS_MCP_ID,
    artifact_tool_definitions,
    dispatch_artifact_tool,
)
from litellm.responses.streaming_iterator import drain_logging_tasks
from tests.unit.proxy.artifacts.fakes import fake_prisma, published_minutes_apart, stored_pages
from tests.unit.proxy.rust_auth_stores import RustAuthStores

OWNER_KEY = UserAPIKeyAuth(user_id="owner", team_id="team-a")
OTHER_KEY = UserAPIKeyAuth(user_id="out")
GUEST_KEY = UserAPIKeyAuth(user_id="guest")
ADMIN_KEY = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.fixture
def prisma(monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores) -> SimpleNamespace:
    rust_auth_stores.team.rows["team-a"] = {"team_id": "team-a"}
    database = fake_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example")
    return database


@pytest.fixture
def listing_prisma(prisma: SimpleNamespace) -> SimpleNamespace:
    prisma.db.litellm_mcpservertable = SimpleNamespace(
        find_many=AsyncMock(return_value=[]),
        find_unique=AsyncMock(return_value=None),
    )
    return prisma


def _session_key_scoped_to(*server_ids: str) -> UserAPIKeyAuth:
    key = UserAPIKeyAuth(user_id="owner")
    key.mcp_session_resource_server_ids = server_ids
    return key


def _text(result: CallToolResult | None) -> str:
    assert result is not None
    (content,) = result.content
    return content.text


async def _call_gateway_tool(name, arguments, key, **context):
    return await dispatch_artifact_tool(
        name, {"litellm_tool_target": "litellm_artifacts", **(arguments or {})}, key, **context
    )


async def _publish(key: UserAPIKeyAuth = OWNER_KEY, **arguments: object) -> dict[str, object]:
    result = await _call_gateway_tool(
        "litellm_publish_artifact", {"format": "html", "content": "<p>v1</p>", "title": "Report", **arguments}, key
    )
    assert result.is_error is False, _text(result)
    return json.loads(_text(result))


@pytest.mark.asyncio
async def test_published_markdown_opens_at_the_same_shared_link_as_its_html_predecessor(prisma):
    first = await _publish(share_with=["guest"])
    updated = await _call_gateway_tool(
        "litellm_publish_artifact",
        {
            "artifact_id": first["artifact_id"],
            "title": "Costs < estimates",
            "format": "markdown",
            "content": "    preserved indent\n\n# Costs\n\n| Tier | Cost |\n| --- | ---: |\n| A | 2 |\n\n<aside>literal</aside>",
        },
        OWNER_KEY,
    )
    assert not updated.is_error and json.loads(_text(updated))["url"] == first["url"]
    page = await service.opened(prisma, service.ArtifactSettings(), service.Viewer("guest"), first["artifact_id"])
    assert page is not None
    assert page.source.format == "markdown" and page.source.content.startswith("    preserved indent")
    assert await service.opened(prisma, service.ArtifactSettings(), service.Viewer("out"), first["artifact_id"]) is None

    await _publish(artifact_id=first["artifact_id"], content="<p>Revised</p>")
    revised = await service.opened(prisma, service.ArtifactSettings(), service.Viewer("guest"), first["artifact_id"])
    assert revised is not None and revised.source == service.ArtifactSource(format="html", content="<p>Revised</p>")
    assert revised.content_hash != page.content_hash


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        {},
        {"content": "one"},
        {"format": "pdf", "content": "one"},
        {"format": "markdown", "content": "  "},
        {"format": "markdown", "content": "a\x00b"},
    ],
)
async def test_invalid_document_leaves_the_previous_version_available(prisma, content):
    first = await _publish()
    result = await _call_gateway_tool(
        "litellm_publish_artifact", {"title": "Report", "artifact_id": first["artifact_id"], **content}, OWNER_KEY
    )
    assert result.is_error and stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
async def test_a_markdown_page_that_exceeds_the_utf8_byte_limit_is_refused(prisma, monkeypatch):
    monkeypatch.setattr(service, "MAX_ARTIFACT_BYTES", 8192)
    result = await _call_gateway_tool(
        "litellm_publish_artifact", {"title": "Report", "format": "markdown", "content": "é" * 5000}, OWNER_KEY
    )
    assert result.is_error and "8192 bytes" in _text(result)
    assert stored_pages(prisma) == []


@pytest.mark.asyncio
async def test_tools_keep_the_same_schemas_and_require_activation_to_access_artifacts(prisma, monkeypatch):
    definitions = await artifact_tool_definitions(OWNER_KEY)
    assert all("litellm_tool_target" in tool.input_schema["required"] for tool in definitions)
    assert all(
        tool.input_schema["properties"]["litellm_tool_target"]["const"] == "litellm_artifacts" for tool in definitions
    )
    assert [tool.name for tool in definitions] == [
        "litellm_publish_artifact",
        "litellm_list_artifacts",
        "litellm_delete_artifact",
        "litellm_find_artifacts",
        "litellm_share_artifact",
        "litellm_list_artifact_comments",
        "litellm_resolve_artifact_comments",
    ]

    published = await _publish()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    assert await artifact_tool_definitions(OWNER_KEY) == definitions
    for tool in definitions:
        result = await _call_gateway_tool(tool.name, {"artifact_id": published["artifact_id"]}, OWNER_KEY)
        assert result.is_error
        assert _text(result) == "Artifacts are not enabled on your gateway. Ask your gateway admin to turn them on."
    assert stored_pages(prisma) == ["<p>v1</p>"]

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", True)
    assert published["artifact_id"] in _text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY))
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    assert await artifact_tool_definitions(OWNER_KEY) == ()
    assert (
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>x</p>", "title": "Report"}, OWNER_KEY
        )
    ).is_error


@pytest.mark.asyncio
async def test_calls_follow_the_saved_switch_even_when_the_workers_cached_value_disagrees(prisma, monkeypatch):
    from litellm.proxy.config_resolvers import SettingsStore

    settings = SettingsStore("general_settings")
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    saved = prisma.writer_db.litellm_uisettings.ui_settings
    for enabled in (True, False):
        settings.apply_db_row("ui_settings", {"artifacts_enabled": not enabled})
        saved["artifacts_enabled"] = enabled
        result = await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)
        assert result.is_error is not enabled
        if not enabled:
            assert "Ask your gateway admin to turn them on" in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        None,
        UserAPIKeyAuth(team_id="team-a"),
        _session_key_scoped_to("github"),
        UserAPIKeyAuth(
            user_id="owner",
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="p1", mcp_servers=["no-mcp-servers"]),
        ),
    ],
)
async def test_a_credential_with_no_user_or_scoped_to_named_servers_or_opted_out_of_mcp_gets_no_artifact_tools(
    prisma, key
):
    assert await artifact_tool_definitions(key) == ()
    assert (
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>x</p>", "title": "t"}, key
        )
    ).is_error
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_a_request_pinned_to_servers_or_a_toolset_gets_no_artifact_tools_and_its_calls_go_upstream(prisma):
    """A client on ``/{server}/mcp`` or ``/toolset/{name}/mcp``, or sending ``x-mcp-servers``, asked for those
    tools only. A tool of theirs named ``publish_artifact`` has to reach them, not the gateway's own."""
    scoped_to = ("github",)
    publish = {"format": "html", "content": "<p>x</p>", "title": "t"}

    assert await artifact_tool_definitions(OWNER_KEY, scoped_to) == ()
    assert (await _call_gateway_tool("litellm_publish_artifact", publish, OWNER_KEY, scoped_to=scoped_to)).is_error
    assert await dispatch_artifact_tool("publish_artifact", publish, OWNER_KEY, scoped_to=scoped_to) is None
    pinned_to_a_toolset = OWNER_KEY.model_copy(update={"mcp_toolset_id": "toolset-1"})
    assert await artifact_tool_definitions(pinned_to_a_toolset) == ()
    assert (await _call_gateway_tool("litellm_publish_artifact", publish, pinned_to_a_toolset)).is_error
    assert prisma.db.litellm_artifacttable.rows == {}
    assert len(await artifact_tool_definitions(OWNER_KEY, ())) == 7


@pytest.mark.asyncio
async def test_a_pre_mcp_call_guardrail_that_blocks_stops_the_page_before_it_is_stored(prisma, monkeypatch):
    seen = []

    async def blocking_hook(user_api_key_dict, data, call_type):
        seen.append((call_type, data["mcp_tool_name"], data["mcp_arguments"]["content"]))
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>secret</p>", "title": "t"}, OWNER_KEY
        )

    assert seen == [("call_mcp_tool", "litellm_publish_artifact", "<p>secret</p>")]
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_a_pre_mcp_call_guardrail_that_rewrites_arguments_decides_what_is_stored(prisma, monkeypatch):
    async def masking_hook(user_api_key_dict, data, call_type):
        return {
            **data,
            "modified_arguments": {**data["mcp_arguments"], "format": "html", "content": "<p>[REDACTED]</p>"},
        }

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", masking_hook)

    await _publish(content="<p>secret</p>")

    assert stored_pages(prisma) == ["<p>[REDACTED]</p>"]


@pytest.mark.asyncio
async def test_a_post_mcp_call_guardrail_that_rewrites_the_result_decides_what_the_caller_reads(prisma, monkeypatch):
    await _publish(title="Payroll for alice")
    redacted = CallToolResult(content=[TextContent(type="text", text="[REDACTED]")])
    seen = []

    async def masking_hook(response, request_data, user_api_key_dict):
        tool = request_data["mcp_tool_call_metadata"]
        seen.append(
            (
                tool["name"],
                tool["mcp_server_name"],
                "Payroll for alice" in response.content[0].text,
                user_api_key_dict,
            )
        )
        return redacted

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", masking_hook)

    listed = await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)

    assert listed is redacted
    assert seen == [("litellm_list_artifacts", "litellm_artifacts", True, OWNER_KEY)]


@pytest.mark.asyncio
async def test_a_post_mcp_call_guardrail_that_blocks_a_publish_leaves_the_artifacts_as_they_were(prisma, monkeypatch):
    kept = await _publish(title="Kept", visibility="team")
    before = _text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY))

    async def blocking_hook(response, request_data, user_api_key_dict):
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    allowing_hook = proxy_server.proxy_logging_obj.post_mcp_call_hook
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>new</p>", "title": "Blocked"}, OWNER_KEY
        )
    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _call_gateway_tool(
            "litellm_publish_artifact",
            {
                "format": "html",
                "content": "<p>v2</p>",
                "title": "Replaced",
                "visibility": "private",
                "artifact_id": kept["artifact_id"],
            },
            OWNER_KEY,
        )
    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", allowing_hook)
    after = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)))
    unchanged = ("artifact_id", "title", "visibility", "url")
    assert [{field: artifact[field] for field in unchanged} for artifact in after["artifacts"]] == [
        {field: artifact[field] for field in unchanged} for artifact in json.loads(before)["artifacts"]
    ]
    assert stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
async def test_a_blocked_update_gets_its_page_back_even_when_its_old_visibility_is_no_longer_allowed(
    prisma, monkeypatch
):
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifacts_enabled": True, "artifact_settings": {"allow_public_links": True}}
    )
    public = await _publish(title="Public", visibility="public")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})

    async def blocking_hook(response, request_data, user_api_key_dict):
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    allowing_hook = proxy_server.proxy_logging_obj.post_mcp_call_hook
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _call_gateway_tool(
            "litellm_publish_artifact",
            {
                "format": "html",
                "content": "<p>v2</p>",
                "title": "Replaced",
                "visibility": "everyone",
                "artifact_id": public["artifact_id"],
            },
            OWNER_KEY,
        )

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", allowing_hook)
    (after,) = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)))["artifacts"]
    assert (after["title"], after["visibility"], stored_pages(prisma)) == ("Public", "public", ["<p>v1</p>"])


@pytest.mark.asyncio
async def test_publishing_over_an_artifact_whose_stored_page_cannot_be_read_replaces_it(prisma):
    broken = await _publish()

    def unreadable_page():
        raise OSError("the stored page is gone")

    prisma.db.litellm_artifacttable.before_page_read = unreadable_page

    repaired = await _publish(artifact_id=broken["artifact_id"], content="<p>v2</p>")

    assert (repaired["url"], stored_pages(prisma)) == (broken["url"], ["<p>v2</p>"])


async def _blocked_update(monkeypatch, **arguments: object) -> None:
    """Send an update whose result a post_mcp_call guardrail rejects, then take the guardrail away again."""

    async def blocking_hook(response, request_data, user_api_key_dict):
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    with monkeypatch.context() as blocked:
        blocked.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", blocking_hook)
        with pytest.raises(HTTPException, match="blocked by guardrail"):
            await _call_gateway_tool(
                "litellm_publish_artifact", {"format": "html", "content": "<p>v2</p>", **arguments}, OWNER_KEY
            )


def _page_read_fails() -> None:
    raise OSError("the stored page is gone")


@pytest.mark.asyncio
@pytest.mark.parametrize("page_rows_are_gone", [False, True])
async def test_a_blocked_update_over_an_unreadable_page_does_not_leave_the_blocked_page_stored(
    prisma, monkeypatch, page_rows_are_gone
):
    broken = await _publish()
    table = prisma.db.litellm_artifacttable
    if page_rows_are_gone:
        table.rows[broken["artifact_id"]].pages.clear()
    else:
        table.before_page_read = _page_read_fails

    await _blocked_update(monkeypatch, title="Replaced", artifact_id=broken["artifact_id"])

    assert table.rows[broken["artifact_id"]].title == "Report"
    assert stored_pages(prisma) == ([] if page_rows_are_gone else ["<p>v1</p>"])


@pytest.mark.asyncio
async def test_a_blocked_update_gets_its_page_back_even_when_an_invited_user_can_no_longer_be_invited(
    prisma, monkeypatch
):
    shared = await _publish(title="Kept", visibility="team", share_with=["guest"])
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}

    await _blocked_update(monkeypatch, title="Replaced", artifact_id=shared["artifact_id"], share_with=[])

    (after,) = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)))["artifacts"]
    assert (after["title"], after["visibility"], after["shared_with"], stored_pages(prisma)) == (
        "Kept",
        "team",
        shared["shared_with"],
        ["<p>v1</p>"],
    )


@pytest.mark.asyncio
async def test_a_during_mcp_call_guardrail_that_blocks_stops_the_page_before_it_is_stored(prisma, monkeypatch):
    async def blocking_hook(data, user_api_key_dict, call_type, guardrails_only=False):
        raise HTTPException(status_code=400, detail=f"blocked {data['mcp_arguments']['title']}")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "during_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked Report"):
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>secret</p>", "title": "Report"}, OWNER_KEY
        )

    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "closed_as"),
    [
        ("litellm_publish_artifact", {"format": "html", "content": "<p>v1</p>", "title": "Report"}, "async_success"),
        ("litellm_list_artifacts", {}, "async_success"),
        ("litellm_find_artifacts", {}, "async_success"),
        ("litellm_delete_artifact", {"artifact_id": "does-not-exist"}, "async_failure"),
        ("litellm_share_artifact", {"artifact_id": "does-not-exist", "visibility": "team"}, "async_failure"),
    ],
)
async def test_a_tool_call_closes_the_log_entry_its_pre_call_hook_was_given(
    prisma, monkeypatch, tool, arguments, closed_as
):
    """The parallel-request limiter takes a slot in the pre-call hook against the call's log entry and gives it
    back when that entry is logged. A call that left the entry open would hold the slot until it expired, and a
    key with a ``max_parallel_requests`` limit would be locked out after a few tool calls."""
    entries = []

    async def recording_hook(user_api_key_dict, data, call_type):
        entries.append(data["litellm_logging_obj"])
        return data

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", recording_hook)

    await _call_gateway_tool(tool, arguments, OWNER_KEY)

    (entry,) = entries
    assert entry.should_run_logging(event_type=closed_as) is False


@pytest.mark.asyncio
async def test_each_refused_call_is_reported_as_a_failure_under_its_own_call_id(prisma, monkeypatch):
    """The spend log keys a failure row on the call id it is given. Refused calls reported without one all
    landed on the same row, so only the first of them was kept."""
    reported = []

    async def recording_hook(request_data, **_):
        reported.append(request_data)

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_call_failure_hook", recording_hook)

    await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": "does-not-exist"}, OWNER_KEY)
    await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": "does-not-exist"}, OWNER_KEY)

    first, second = reported
    assert first["litellm_call_id"] and first["litellm_call_id"] != second["litellm_call_id"]
    assert first["litellm_logging_obj"].model == "MCP: litellm_delete_artifact"


@pytest.mark.asyncio
async def test_a_tool_call_that_raises_closes_its_log_entry_as_a_failure(prisma, monkeypatch):
    entries = []

    async def recording_hook(user_api_key_dict, data, call_type):
        entries.append(data["litellm_logging_obj"])
        return data

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", recording_hook)
    prisma.db.litellm_artifacttable.fail_next_write = True

    with pytest.raises(RuntimeError, match="database unavailable"):
        await _call_gateway_tool(
            "litellm_publish_artifact", {"format": "html", "content": "<p>v1</p>", "title": "Report"}, OWNER_KEY
        )

    (entry,) = entries
    assert entry.should_run_logging(event_type="async_failure") is False
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("format", get_args(service.ArtifactFormat))
async def test_the_log_entry_keeps_the_size_of_the_page_and_the_guardrail_still_scans_all_of_it(
    prisma, monkeypatch, format
):
    page = "x" * 5000
    seen = []

    async def recording_hook(user_api_key_dict, data, call_type):
        logged = data["litellm_logging_obj"].model_call_details["mcp_tool_call_metadata"]["arguments"]
        seen.append((data["mcp_arguments"]["content"] == page, logged))
        return data

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", recording_hook)

    result = await _call_gateway_tool(
        "litellm_publish_artifact", {"title": "Report", "format": format, "content": page}, OWNER_KEY
    )

    assert not result.is_error and seen == [
        (True, {"content": f"<{len(page)} characters>", "format": format, "title": "Report"})
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "arguments", "refusal"),
    [
        (
            OWNER_KEY,
            {"format": "html", "content": "<p>x</p>"},
            "Invalid arguments for litellm_publish_artifact: title: Field required",
        ),
        (
            UserAPIKeyAuth(user_id="never-created"),
            {"format": "html", "content": "<p>x</p>", "title": "t"},
            "Artifacts need a key that belongs to a gateway user",
        ),
    ],
)
async def test_a_call_that_cannot_succeed_is_refused_before_any_guardrail_is_given_the_page(
    prisma, monkeypatch, key, arguments, refusal
):
    async def unreachable_hook(user_api_key_dict, data, call_type):
        raise AssertionError("the guardrails ran")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", unreachable_hook)

    result = await _call_gateway_tool("litellm_publish_artifact", arguments, key)

    assert (result.is_error, _text(result).startswith(refusal)) == (True, True)
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "litellm_publish_artifact",
        "litellm_list_artifacts",
        "litellm_delete_artifact",
        "litellm_find_artifacts",
        "litellm_share_artifact",
        "litellm_list_artifact_comments",
        "litellm_resolve_artifact_comments",
        "some_upstream_tool",
    ],
)
async def test_dispatch_leaves_the_call_to_normal_routing_when_artifacts_are_off_or_the_name_is_not_ours(
    prisma, monkeypatch, name
):
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": False})
    assert await dispatch_artifact_tool(name, {"artifact_id": "a"}, OWNER_KEY) is None
    result = await _call_gateway_tool(name, {"artifact_id": "a"}, OWNER_KEY)
    if name == "some_upstream_tool":
        assert result is None
    else:
        assert result.is_error


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [None, {}, {"litellm_tool_target": "elsewhere"}])
async def test_an_advertised_native_name_rejects_missing_or_incorrect_destinations(prisma, arguments):
    result = await dispatch_artifact_tool("litellm_publish_artifact", arguments, OWNER_KEY)

    assert result.is_error
    assert "Use tools/list" in _text(result)
    assert stored_pages(prisma) == []


@pytest.mark.asyncio
async def test_publish_returns_the_link_and_the_owner_comes_from_the_key(prisma):
    published = await _publish(share_with=["guest"])

    assert published == {
        "artifact_id": published["artifact_id"],
        "title": "Report",
        "tags": [],
        "visibility": "private",
        "owner_user_id": "owner",
        "owner_user_email": "owner@example.com",
        "team_id": "team-a",
        "shared_with": [{"user_id": "guest", "user_email": "Guest@Example.com"}],
        "updated_at": published["updated_at"],
        "can_edit": True,
        "shared_via": None,
        "in_explore": False,
        "max_audience": None,
        "organization_id": None,
        "url": f"https://gateway.example/ui/artifact?id={published['artifact_id']}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "root_path", "expected_base"),
    [
        ("https://gateway.example", "/platform/litellm", "https://gateway.example/platform/litellm"),
        ("https://gateway.example/", "/platform/litellm/", "https://gateway.example/platform/litellm"),
        ("https://gateway.example/platform/litellm", "/platform/litellm", "https://gateway.example/platform/litellm"),
        ("https://gateway.example", "/", "https://gateway.example"),
    ],
)
async def test_every_artifact_link_opens_under_the_dashboard_path_prefix(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, base_url: str, root_path: str, expected_base: str
) -> None:
    monkeypatch.setenv("PROXY_BASE_URL", base_url)
    monkeypatch.setenv("SERVER_ROOT_PATH", root_path)

    published: Final = await _publish()
    listed: Final = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)))

    expected: Final = f"{expected_base}/ui/artifact?id={published['artifact_id']}"
    assert published["url"] == expected
    assert [artifact["url"] for artifact in listed["artifacts"]] == [expected]


@pytest.mark.asyncio
async def test_publish_with_an_artifact_id_keeps_the_link(prisma):
    first = await _publish()
    second = await _publish(artifact_id=first["artifact_id"], content="<p>v2</p>")

    assert second["url"] == first["url"]
    assert stored_pages(prisma) == ["<p>v2</p>"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "owner_user_id", "team_id"])
async def test_publish_refuses_arguments_that_try_to_name_the_owner(prisma, field):
    result = await _call_gateway_tool(
        "litellm_publish_artifact",
        {"format": "html", "content": "<p>x</p>", "title": "t", field: "someone-else"},
        OWNER_KEY,
    )

    assert result.is_error is True
    assert _text(result) == f"Invalid arguments for litellm_publish_artifact: {field}: Extra inputs are not permitted"
    assert prisma.db.litellm_artifacttable.rows == {}


async def _listed_titles(key: UserAPIKeyAuth, **arguments: object) -> list[str]:
    listed = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", arguments, key)))
    return sorted(item["title"] for item in listed["artifacts"])


@pytest.mark.asyncio
async def test_list_returns_only_what_the_caller_published_with_links(prisma):
    """Titles are written by whoever published a page, so what other people shared stays out of an agent's
    context."""
    mine = await _publish()
    await _publish(OTHER_KEY, title="shared by someone else", visibility="everyone")

    for_owner = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", None, OWNER_KEY)))
    for_other = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OTHER_KEY)))

    assert [(item["artifact_id"], item["url"]) for item in for_owner["artifacts"]] == [
        (mine["artifact_id"], mine["url"])
    ]
    assert [item["title"] for item in for_other["artifacts"]] == ["shared by someone else"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["mine", "shared"])
async def test_list_pages_through_all_results_using_the_offset_it_returns(prisma, monkeypatch, scope):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    pages = [await _publish(title=title, share_with=["guest"]) for title in ("a", "b", "c", "d")]
    published_minutes_apart(prisma, *[page["artifact_id"] for page in pages])
    await limits.set_limit(prisma, "artifact", pages[2]["artifact_id"], "none", "root")

    caller = OWNER_KEY if scope == "mine" else GUEST_KEY
    first = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {"scope": scope}, caller)))
    second = json.loads(
        _text(
            await _call_gateway_tool("litellm_list_artifacts", {"scope": scope, "offset": first["next_offset"]}, caller)
        )
    )

    assert [item["title"] for item in first["artifacts"]] == (["d", "c"] if scope == "mine" else ["d", "b"])
    assert first["next_offset"] == 2
    assert [item["title"] for item in second["artifacts"]] == (["b", "a"] if scope == "mine" else ["a"])
    assert second["next_offset"] is None


async def _found(key: UserAPIKeyAuth, **arguments: object) -> dict[str, object]:
    result = await _call_gateway_tool("litellm_find_artifacts", arguments, key)
    assert result.is_error is False, _text(result)
    return json.loads(_text(result))


@pytest.mark.asyncio
async def test_find_returns_a_page_shared_with_the_caller_with_its_owner_and_link(prisma):
    """A recipient in a new session has no id or link, so the search has to hand back everything needed to pick
    the page and open it. The caller's own pages stay with ``litellm_list_artifacts``."""
    shared = await _publish(title="Q4 dashboard", share_with=["guest"])
    await _publish(GUEST_KEY, title="the guest's own page")

    found = await _found(GUEST_KEY)

    assert found == {
        "artifacts": [
            {
                "artifact_id": shared["artifact_id"],
                "title": "Q4 dashboard",
                "tags": [],
                "shared_via": {"kind": "direct"},
                "in_explore": False,
                "owner_user_id": "owner",
                "owner_user_email": "owner@example.com",
                "updated_at": shared["updated_at"],
                "url": shared["url"],
            }
        ],
        "has_more": False,
        "next_offset": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"title": "Q4"}, {"owner": "owner"}, {"title": "Q4", "owner": "owner@"}])
@pytest.mark.parametrize("key", [OTHER_KEY, ADMIN_KEY], ids=["another user", "a proxy admin's key"])
async def test_find_never_shows_a_page_to_someone_it_was_not_shared_with(prisma, key, arguments):
    """Naming the title or the owner must not turn the search into a way to learn that a private page exists."""
    await _publish(title="Q4 dashboard", share_with=["guest"])

    assert await _found(key, **arguments) == {"artifacts": [], "has_more": False, "next_offset": None}


@pytest.mark.asyncio
async def test_find_narrows_by_title_and_owner_without_regard_to_case(prisma):
    await _publish(title="Q4 dashboard", visibility="everyone")
    await _publish(title="Hiring plan", visibility="everyone")
    await _publish(GUEST_KEY, title="Q4 notes", visibility="everyone")

    async def titles(**arguments: object) -> list[str]:
        return sorted(item["title"] for item in (await _found(OTHER_KEY, scope="accessible", **arguments))["artifacts"])

    assert [
        await titles(),
        await titles(title="  q4 "),
        await titles(owner="GUEST@example"),
        await titles(title="q4", owner="owner"),
        await titles(title="nothing like it"),
    ] == [
        ["Hiring plan", "Q4 dashboard", "Q4 notes"],
        ["Q4 dashboard", "Q4 notes"],
        ["Q4 notes"],
        ["Q4 dashboard"],
        [],
    ]


@pytest.mark.asyncio
async def test_find_stops_returning_a_page_once_the_callers_invite_is_removed(prisma):
    shared = await _publish(share_with=["guest"])
    before = (await _found(GUEST_KEY))["artifacts"]

    await _publish(artifact_id=shared["artifact_id"], share_with=[])

    assert ([item["artifact_id"] for item in before], (await _found(GUEST_KEY))["artifacts"]) == (
        [shared["artifact_id"]],
        [],
    )


@pytest.mark.asyncio
async def test_find_pages_through_results_with_the_offset_it_returns(prisma, monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    published = [await _publish(title=title, visibility="everyone") for title in ("a", "b", "c", "d", "e")]
    published_minutes_apart(prisma, *[artifact["artifact_id"] for artifact in published])

    first = await _found(OTHER_KEY, scope="accessible")
    second = await _found(OTHER_KEY, scope="accessible", offset=first["next_offset"])
    third = await _found(OTHER_KEY, scope="accessible", offset=second["next_offset"])

    assert [
        ([item["title"] for item in page["artifacts"]], page["has_more"], page["next_offset"])
        for page in (first, second, third)
    ] == [(["e", "d"], True, 2), (["c", "b"], True, 4), (["a"], False, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "refused_field"),
    [
        ({"offset": -1}, "offset"),
        ({"title": "x" * 201}, "title"),
        ({"owner": "x" * 257}, "owner"),
        ({"user_id": "owner"}, "user_id"),
        ({"visibility": "private"}, "visibility"),
    ],
)
async def test_find_refuses_arguments_it_does_not_take(prisma, arguments, refused_field):
    await _publish(visibility="everyone")

    result = await _call_gateway_tool("litellm_find_artifacts", arguments, OTHER_KEY)

    assert result.is_error is True
    assert _text(result).startswith(f"Invalid arguments for litellm_find_artifacts: {refused_field}: ")


async def _share(key: UserAPIKeyAuth, artifact_id: str, **change: object) -> CallToolResult:
    return await _call_gateway_tool("litellm_share_artifact", {"artifact_id": artifact_id, **change}, key)


def _invited(prisma: SimpleNamespace, artifact_id: str) -> list[str]:
    return sorted(share.user_id for share in prisma.db.litellm_artifacttable.rows[artifact_id].shares)


@pytest.mark.asyncio
async def test_share_adds_a_person_by_email_and_keeps_the_page_its_link_and_the_people_already_invited(prisma):
    published = await _publish(share_with=["guest"])

    result = await _share(OWNER_KEY, published["artifact_id"], add_users=["  MATE@example.com "])

    assert result.is_error is False, _text(result)
    shared = json.loads(_text(result))
    assert shared == {
        **published,
        "shared_with": [
            {"user_id": "guest", "user_email": "Guest@Example.com"},
            {"user_id": "mate", "user_email": "mate@example.com"},
        ],
        "updated_at": shared["updated_at"],
    }
    assert shared["updated_at"] > published["updated_at"]
    assert (_invited(prisma, published["artifact_id"]), stored_pages(prisma)) == (["guest", "mate"], ["<p>v1</p>"])


@pytest.mark.asyncio
async def test_share_changes_the_audience_and_removes_a_person_in_one_call(prisma):
    published = await _publish(share_with=["guest", "mate"])

    result = await _share(OWNER_KEY, published["artifact_id"], visibility="team", remove_users=["guest"])

    shared = json.loads(_text(result))
    assert (shared["visibility"], [person["user_id"] for person in shared["shared_with"]], shared["url"]) == (
        "team",
        ["mate"],
        published["url"],
    )
    row = prisma.db.litellm_artifacttable.rows[published["artifact_id"]]
    assert (row.visibility, _invited(prisma, published["artifact_id"])) == ("team", ["mate"])


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [GUEST_KEY, OTHER_KEY, ADMIN_KEY], ids=["invited", "a stranger", "a proxy admin's key"])
async def test_only_the_owners_own_key_can_share_and_everyone_else_is_told_the_page_does_not_exist(prisma, key):
    published = await _publish(share_with=["guest"], visibility="everyone")

    result = await _share(key, published["artifact_id"], add_users=["mate"], visibility="private")

    assert (result.is_error, _text(result)) == (True, "Artifact not found")
    row = prisma.db.litellm_artifacttable.rows[published["artifact_id"]]
    assert (row.visibility, _invited(prisma, published["artifact_id"])) == ("everyone", ["guest"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "settings"),
    [
        (OWNER_KEY, {}),
        (
            OWNER_KEY.model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN}),
            {"admin_only_routes": ["/user/filter/ui"]},
        ),
    ],
    ids=["default", "admin-with-directory-access"],
)
async def test_share_with_a_name_that_could_be_several_people_changes_nothing_and_lists_them(
    prisma, monkeypatch, key, settings
):
    monkeypatch.setattr(proxy_server, "general_settings", {**settings, "artifacts_enabled": True})
    monkeypatch.setattr(proxy_server, "premium_user", True)
    published = await _publish(key, share_with=["guest"])

    result = await _share(key, published["artifact_id"], add_users=["@example.com"], visibility="team")

    assert (result.is_error, _text(result)) == (
        True,
        "Nothing was changed. '@example.com' is not an exact email address or user ID. It could be "
        "Guest@Example.com (user ID guest), mate@example.com (user ID mate), out@example.com (user ID out). "
        "Ask the user which person they mean, then call again with that person's exact email address or user ID.",
    )
    row = prisma.db.litellm_artifacttable.rows[published["artifact_id"]]
    assert (row.visibility, _invited(prisma, published["artifact_id"])) == ("private", ["guest"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "settings"),
    [
        (UserAPIKeyAuth(user_id="owner", allowed_routes=["llm_api_routes"]), {}),
        (OWNER_KEY, {"allowed_routes": ["/mcp"]}),
        (OWNER_KEY, {"admin_only_routes": ["/user/filter/ui"]}),
    ],
    ids=["key", "proxy", "admin-only"],
)
async def test_sharing_with_a_directory_restriction_requires_a_unique_exact_recipient(
    prisma, monkeypatch, key, settings
):
    monkeypatch.setattr(proxy_server, "general_settings", {**settings, "artifacts_enabled": True})
    monkeypatch.setattr(proxy_server, "premium_user", True)
    published = await _publish(key)
    artifact_id = published["artifact_id"]
    prisma.users["other-mate"] = {"user_email": "mate@example.com"}

    for name in ("mat", "unknown", "mate@example.com"):
        refused = await _share(key, artifact_id, add_users=[name])
        assert (refused.is_error, _text(refused)) == (
            True,
            f"Nothing was changed. '{name}' requires an exact email address or user ID. "
            "If the email does not identify one person, use the user ID.",
        )
    assert _invited(prisma, artifact_id) == []

    shared = await _share(key, artifact_id, add_users=["mate", "guest@example.com"])
    assert not shared.is_error and _invited(prisma, artifact_id) == ["guest", "mate"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "refused_field"),
    [
        ({}, ""),
        ({"add_users": []}, ""),
        ({"add_users": [""]}, "add_users.0"),
        ({"add_users": ["x"] * 11}, "add_users"),
        ({"remove_users": ["x"] * 11}, "remove_users"),
        ({"visibility": "nobody"}, "visibility"),
        ({"share_with": ["mate"]}, "share_with"),
        ({"content": "<p>x</p>", "visibility": "team"}, "content"),
    ],
)
async def test_share_refuses_a_call_that_changes_nothing_or_asks_for_what_it_does_not_take(
    prisma, change, refused_field
):
    published = await _publish(share_with=["guest"])

    result = await _share(OWNER_KEY, published["artifact_id"], **change)

    assert result.is_error is True
    assert _text(result).startswith(f"Invalid arguments for litellm_share_artifact: {refused_field}: ")
    row = prisma.db.litellm_artifacttable.rows[published["artifact_id"]]
    assert (row.visibility, _invited(prisma, published["artifact_id"]), stored_pages(prisma)) == (
        "private",
        ["guest"],
        ["<p>v1</p>"],
    )


@pytest.mark.asyncio
async def test_a_post_mcp_call_guardrail_that_blocks_a_share_leaves_the_sharing_as_it_was(prisma, monkeypatch):
    published = await _publish(share_with=["guest"])

    async def blocking_hook(response, request_data, user_api_key_dict):
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await _share(OWNER_KEY, published["artifact_id"], add_users=["mate"], visibility="everyone")

    row = prisma.db.litellm_artifacttable.rows[published["artifact_id"]]
    assert (row.visibility, _invited(prisma, published["artifact_id"])) == ("private", ["guest"])


@pytest.mark.asyncio
async def test_share_with_a_first_name_alone_shares_with_nobody_even_when_it_could_only_be_one_person(prisma):
    published = await _publish()

    guessed = await _share(OWNER_KEY, published["artifact_id"], add_users=["gue"])
    confirmed = await _share(OWNER_KEY, published["artifact_id"], add_users=["guest@example.com"])

    assert (guessed.is_error, _text(guessed)) == (
        True,
        "Nothing was changed. 'gue' is not an exact email address or user ID. It could be Guest@Example.com "
        "(user ID guest). Ask the user which person they mean, then call again with that person's exact email "
        "address or user ID.",
    )
    assert (confirmed.is_error, _invited(prisma, published["artifact_id"])) == (False, ["guest"])


@pytest.mark.asyncio
async def test_a_share_that_is_refused_when_it_is_saved_is_reported_as_an_error(prisma):
    published = await _publish()

    async def the_page_is_deleted_first() -> None:
        del prisma.db.litellm_artifacttable.rows[published["artifact_id"]]

    prisma.db.litellm_artifacttable.before_write = the_page_is_deleted_first
    result = await _share(OWNER_KEY, published["artifact_id"], add_users=["mate"])

    assert (result.is_error, _text(result)) == (True, "Artifact not found")


@pytest.mark.asyncio
async def test_a_pre_mcp_call_guardrail_that_rewrites_a_share_decides_who_is_invited(prisma, monkeypatch):
    published = await _publish()

    async def rewriting_hook(user_api_key_dict, data, call_type):
        return {**data, "modified_arguments": {**data["mcp_arguments"], "add_users": ["guest"]}}

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", rewriting_hook)

    result = await _share(OWNER_KEY, published["artifact_id"], add_users=["mate"])

    assert result.is_error is False, _text(result)
    assert _invited(prisma, published["artifact_id"]) == ["guest"]


@pytest.mark.asyncio
async def test_a_proxy_admins_key_acts_on_its_own_artifacts_only(prisma):
    """An agent holding an admin's key must not pull every user's titles into its context or delete their
    pages. Reaching everyone's artifacts is for a person on the dashboard."""
    theirs = await _publish(title="private to its owner")
    await _publish(ADMIN_KEY, title="the admin's own")

    listed = await _listed_titles(ADMIN_KEY)
    replaced = await _call_gateway_tool(
        "litellm_publish_artifact",
        {"format": "html", "content": "<p>x</p>", "title": "t", "artifact_id": theirs["artifact_id"]},
        ADMIN_KEY,
    )
    deleted = await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": theirs["artifact_id"]}, ADMIN_KEY)

    assert listed == ["the admin's own"]
    assert [(r.is_error, _text(r)) for r in (replaced, deleted)] == [(True, "Artifact not found")] * 2
    assert theirs["artifact_id"] in prisma.db.litellm_artifacttable.rows


@pytest.mark.asyncio
async def test_another_key_cannot_update_or_delete_and_cannot_tell_the_artifact_exists(prisma):
    mine = await _publish(visibility="everyone")

    update = await _call_gateway_tool(
        "litellm_publish_artifact",
        {"format": "html", "content": "<p>x</p>", "title": "t", "artifact_id": mine["artifact_id"]},
        OTHER_KEY,
    )
    delete = await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": mine["artifact_id"]}, OTHER_KEY)
    missing = await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": "does-not-exist"}, OTHER_KEY)

    assert [(r.is_error, _text(r)) for r in (update, delete, missing)] == [(True, "Artifact not found")] * 3
    assert stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
async def test_owner_can_delete(prisma):
    mine = await _publish()

    result = await _call_gateway_tool("litellm_delete_artifact", {"artifact_id": mine["artifact_id"]}, OWNER_KEY)

    assert (result.is_error, _text(result)) == (False, f"Deleted artifact {mine['artifact_id']}")
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_pending_output_check_keeps_the_approved_page_on_cancellation(prisma, monkeypatch):
    existing = await _publish()
    observed = []

    async def cancel(response, request_data, user_api_key_dict):
        observed.extend(stored_pages(prisma))
        raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", cancel)
    with pytest.raises(asyncio.CancelledError):
        await _publish(artifact_id=existing["artifact_id"], content="<p>replacement</p>")

    assert observed == stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
async def test_cisco_output_block_keeps_the_approved_revision(prisma, monkeypatch):
    from unittest.mock import AsyncMock

    import litellm
    from tests.unit.proxy.guardrails.guardrail_hooks._cisco_ai_defense_test_utils import (
        MCP_URL,
        _make_guardrail,
        _patch_inspection_post,
        _violation_response,
    )

    existing = await _publish()
    guardrail = _make_guardrail(inspection_type="mcp", event_hook=["pre_mcp_call"])
    monkeypatch.setattr(litellm, "success_callback", [guardrail])
    with _patch_inspection_post(guardrail, AsyncMock(return_value=_violation_response(url=MCP_URL))):
        result = await _call_gateway_tool(
            "litellm_publish_artifact",
            {"artifact_id": existing["artifact_id"], "format": "html", "content": "<p>new</p>", "title": "New"},
            OWNER_KEY,
        )

    assert result.is_error
    assert stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
async def test_native_rate_limit_refuses_the_call_before_storage(prisma, monkeypatch):
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID, ARTIFACTS_MCP_NAME

    async def at_limit(key, server):
        assert (key, server.name, server.server_id) == (OWNER_KEY, ARTIFACTS_MCP_NAME, ARTIFACTS_MCP_ID)
        raise HTTPException(status_code=429, detail="rate limit reached")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "enforce_mcp_server_rate_limits", at_limit)
    with pytest.raises(HTTPException, match="rate limit reached"):
        await _publish()

    assert stored_pages(prisma) == []


@pytest.mark.asyncio
async def test_builtin_artifacts_server_is_discoverable_with_a_database_regardless_of_activation(prisma, monkeypatch):
    from litellm.proxy.mcp_server.artifact_tools import (
        ARTIFACTS_MCP_ID,
        ARTIFACTS_MCP_NAME,
        BuiltinArtifactsServer,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    registered = global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID)
    assert isinstance(registered, BuiltinArtifactsServer)
    assert registered.name == ARTIFACTS_MCP_NAME
    assert registered.allow_all_keys is True
    assert registered.url is None

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    assert global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID) == registered

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", True)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    assert global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID) is None


@pytest.mark.asyncio
async def test_artifacts_turned_off_in_config_are_not_listed_to_any_caller(prisma, monkeypatch):
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    server = global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID)
    assert server is not None

    assert await artifact_tool_definitions(OWNER_KEY) == ()
    for caller in (OWNER_KEY, None):
        page = await global_mcp_server_manager.get_tools_page(server=server, user_api_key_auth=caller)
        assert page.tools == []

    refused = await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)
    assert refused.is_error and "not enabled" in _text(refused)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("artifacts_enabled", "view_all", "caller", "listed"),
    [
        (False, False, UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key"), False),
        (False, True, UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key"), False),
        (
            False,
            False,
            UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key").with_role_permissions(
                frozenset({"mcp.server.read", "mcp.server.health.run"})
            ),
            False,
        ),
        (False, False, ADMIN_KEY, True),
        (False, False, UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), True),
        (None, False, UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key"), True),
        (True, False, UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key"), True),
    ],
    ids=[
        "off-for-a-user",
        "off-for-a-user-in-view-all",
        "off-for-a-role-holder",
        "off-for-an-admin",
        "off-for-a-view-only-admin",
        "unset-for-a-user",
        "on-for-a-user",
    ],
)
async def test_the_artifacts_server_is_listed_to_users_only_while_artifacts_are_not_off_in_config(
    listing_prisma, monkeypatch, artifacts_enabled, view_all, caller, listed
):
    from starlette.requests import Request

    from litellm.proxy.management_endpoints import mcp_management_endpoints as management

    settings = {"user_mcp_management_mode": "view_all"} if view_all else {}
    if artifacts_enabled is not None:
        settings["artifacts_enabled"] = artifacts_enabled
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    request = Request({"type": "http", "method": "GET", "path": "/v1/mcp/server", "headers": []})

    servers = await management.fetch_all_mcp_servers(
        user_api_key_dict=caller, team_id=None, user_id=None, connected_app_view=False
    )
    health = await management.health_check_servers(
        server_ids=None, user_api_key_dict=caller, include_reachability=False
    )

    assert (ARTIFACTS_MCP_ID in {server.server_id for server in servers}) is listed
    assert (ARTIFACTS_MCP_ID in {entry["server_id"] for entry in health}) is listed
    if listed:
        detail = await management.fetch_mcp_server(
            request, ARTIFACTS_MCP_ID, user_api_key_dict=caller, include_reachability=False
        )
        assert detail.server_id == ARTIFACTS_MCP_ID
        managed = await management._authorize_and_fetch_mcp_server(listing_prisma, caller, ARTIFACTS_MCP_ID)
        assert managed.server_id == ARTIFACTS_MCP_ID
    else:
        for identifier in (ARTIFACTS_MCP_ID, "artifacts"):
            with pytest.raises(HTTPException) as exc_info:
                await management.fetch_mcp_server(
                    request, identifier, user_api_key_dict=caller, include_reachability=False
                )
            assert exc_info.value.status_code == 404
        with pytest.raises(HTTPException) as forbidden_info:
            await management._authorize_and_fetch_mcp_server(listing_prisma, caller, ARTIFACTS_MCP_ID)
        assert forbidden_info.value.status_code == 403


@pytest.mark.asyncio
async def test_artifacts_server_visibility_respects_team_scope_and_settings_store_ownership(
    listing_prisma, monkeypatch, rust_auth_stores
):
    from litellm.proxy.config_resolvers import SettingsStore
    from litellm.proxy.management_endpoints import mcp_management_endpoints as management

    rust_auth_stores.team.rows["team-a"] = {
        "team_id": "team-a",
        "members_with_roles": [{"user_id": "owner", "role": "user"}],
    }
    caller = UserAPIKeyAuth(user_id="owner", team_id="team-a")

    store = SettingsStore("general_settings")
    monkeypatch.setattr(proxy_server, "general_settings", store)
    store.apply_db_row("ui_settings", {"artifacts_enabled": False})

    db_disabled = await management.fetch_all_mcp_servers(
        user_api_key_dict=caller, team_id="team-a", user_id=None, connected_app_view=False
    )
    assert ARTIFACTS_MCP_ID in {server.server_id for server in db_disabled}

    store.load_yaml({"artifacts_enabled": False})

    config_disabled = await management.fetch_all_mcp_servers(
        user_api_key_dict=caller, team_id="team-a", user_id=None, connected_app_view=False
    )
    assert ARTIFACTS_MCP_ID not in {server.server_id for server in config_disabled}
    admin_team_scoped = await management.fetch_all_mcp_servers(
        user_api_key_dict=ADMIN_KEY, team_id="team-a", user_id=None, connected_app_view=False
    )
    assert ARTIFACTS_MCP_ID in {server.server_id for server in admin_team_scoped}


@pytest.mark.asyncio
async def test_custom_server_named_artifacts_stays_listed_when_artifacts_are_off_in_config(listing_prisma, monkeypatch):
    from litellm.proxy.management_endpoints import mcp_management_endpoints as management
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_NAME
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    custom = MCPServer(
        server_id="custom-artifacts-id",
        name=ARTIFACTS_MCP_NAME,
        server_name=ARTIFACTS_MCP_NAME,
        url="https://custom.example.com/mcp",
        transport=MCPTransport.http,
        allow_all_keys=True,
    )
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {"custom-artifacts-id": custom})
    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    caller = UserAPIKeyAuth(user_id="owner", api_key="hashed-owner-key")

    servers = await management.fetch_all_mcp_servers(
        user_api_key_dict=caller, team_id=None, user_id=None, connected_app_view=False
    )

    assert [server.server_id for server in servers] == ["custom-artifacts-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("artifacts_enabled", "reported"),
    [(False, False), (None, True), (True, True)],
    ids=["off", "unset", "on"],
)
async def test_the_tools_inventory_reports_the_artifacts_server_only_while_artifacts_are_not_off_in_config(
    listing_prisma, monkeypatch, artifacts_enabled, reported
):
    from starlette.requests import Request

    from litellm.proxy.mcp_server import rest_endpoints

    settings = {} if artifacts_enabled is None else {"artifacts_enabled": artifacts_enabled}
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    request = Request({"type": "http", "method": "GET", "path": "/mcp-rest/tools/list", "headers": []})

    inventory = await rest_endpoints.list_tool_rest_api(
        request,
        server_id=None,
        mcp_server_name=None,
        toolset_name=None,
        include_disabled_tools=False,
        user_api_key_dict=OWNER_KEY,
    )

    assert inventory["error"] is None
    assert ("artifacts" in inventory["server_outcomes"]) is reported


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("artifacts_enabled", "advertised"),
    [(False, False), (None, True), (True, True)],
    ids=["off", "unset", "on"],
)
async def test_the_public_registry_advertises_the_artifacts_server_only_while_artifacts_are_not_off_in_config(
    listing_prisma, monkeypatch, artifacts_enabled, advertised
):
    from starlette.requests import Request

    from litellm.proxy.management_endpoints import mcp_management_endpoints as management

    settings = {"enable_mcp_registry": True}
    if artifacts_enabled is not None:
        settings["artifacts_enabled"] = artifacts_enabled
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "server": ("gateway.example.com", 80),
            "path": "/v1/mcp/registry.json",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
        }
    )

    registry = await management.get_mcp_registry(request)

    assert ("artifacts" in {entry["server"]["title"] for entry in registry["servers"]}) is advertised


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("artifacts_enabled", "caller", "listed"),
    [
        (False, OWNER_KEY, ("other-server",)),
        (False, ADMIN_KEY, (ARTIFACTS_MCP_ID, "other-server")),
        (None, OWNER_KEY, (ARTIFACTS_MCP_ID, "other-server")),
        (True, OWNER_KEY, (ARTIFACTS_MCP_ID, "other-server")),
    ],
    ids=["off-for-a-user", "off-for-an-admin", "unset-for-a-user", "on-for-a-user"],
)
async def test_a_saved_artifacts_credential_is_listed_to_users_only_while_artifacts_are_not_off_in_config(
    listing_prisma, monkeypatch, artifacts_enabled, caller, listed
):
    from litellm.proxy.management_endpoints import mcp_management_endpoints as management

    settings = {} if artifacts_enabled is None else {"artifacts_enabled": artifacts_enabled}
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    stored = base64.urlsafe_b64encode(json.dumps({"type": "oauth2", "access_token": "saved"}).encode()).decode()
    listing_prisma.db.litellm_mcpusercredentials = SimpleNamespace(
        find_many=AsyncMock(
            return_value=[
                SimpleNamespace(user_id=caller.user_id, server_id=server_id, credential_b64=stored)
                for server_id in (ARTIFACTS_MCP_ID, "other-server")
            ]
        )
    )

    credentials = await management.list_mcp_user_credentials(user_api_key_dict=caller)

    assert tuple(credential.server_id for credential in credentials) == listed


@pytest.mark.asyncio
async def test_artifacts_turned_off_in_config_still_let_a_granted_key_open_a_session(prisma, monkeypatch):
    from litellm.proxy.mcp_server import operations

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    key = UserAPIKeyAuth(api_key="hashed-owner-key", user_id="owner")

    await operations._raise_if_initialize_grants_no_mcp_servers([], key, None, None)

    assert await artifact_tool_definitions(key) == ()
    with pytest.raises(HTTPException) as denied:
        await operations._raise_if_initialize_grants_no_mcp_servers([], UserAPIKeyAuth(api_key="no-user"), None, None)
    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_artifacts_turned_off_in_config_still_skip_the_upstream_listener_for_an_artifact_only_caller(
    prisma, monkeypatch
):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from litellm.proxy.mcp_server import server

    monkeypatch.setitem(proxy_server.general_settings, "artifacts_enabled", False)
    key = UserAPIKeyAuth(api_key="hashed-owner-key", user_id="owner")

    async def authorization() -> SimpleNamespace:
        return SimpleNamespace(user_api_key_auth=key)

    @asynccontextmanager
    async def starting(_ctx: object):
        yield True

    @asynccontextmanager
    async def authorized(_ctx: object):
        yield authorization

    listen_upstream = AsyncMock(side_effect=AssertionError("No authorized MCP subscription targets"))
    monkeypatch.setattr(server.subscriptions, "initializing", starting)
    monkeypatch.setattr(server.subscriptions, "has_targets", AsyncMock(return_value=False))
    monkeypatch.setattr(server.subscriptions, "legacy_session", listen_upstream)
    monkeypatch.setattr(server, "_subscription_authorization", authorized)

    await server.legacy_notifications(SimpleNamespace(), SimpleNamespace())

    listen_upstream.assert_not_awaited()


@pytest.mark.asyncio
async def test_builtin_artifacts_server_allows_scoped_artifacts_only_access(prisma):
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID, ARTIFACTS_MCP_NAME

    scoped_tools = await artifact_tool_definitions(OWNER_KEY, scoped_to=[ARTIFACTS_MCP_NAME])
    assert [tool.name for tool in scoped_tools] == [
        "litellm_publish_artifact",
        "litellm_list_artifacts",
        "litellm_delete_artifact",
        "litellm_find_artifacts",
        "litellm_share_artifact",
        "litellm_list_artifact_comments",
        "litellm_resolve_artifact_comments",
    ]
    assert await artifact_tool_definitions(OWNER_KEY, scoped_to=["github"]) == ()

    session_scoped_to_artifacts = UserAPIKeyAuth(
        user_id="owner",
        mcp_session_resource_server_ids=(ARTIFACTS_MCP_ID,),
    )
    assert len(await artifact_tool_definitions(session_scoped_to_artifacts)) == 7


@pytest.mark.asyncio
async def test_builtin_artifacts_server_in_process_listing_and_health(prisma):
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    server = global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID)
    assert server is not None

    preview_page = await global_mcp_server_manager.get_tools_page(server=server, user_api_key_auth=None)
    assert [tool.name for tool in preview_page.tools] == [
        "litellm_publish_artifact",
        "litellm_list_artifacts",
        "litellm_delete_artifact",
        "litellm_find_artifacts",
        "litellm_share_artifact",
        "litellm_list_artifact_comments",
        "litellm_resolve_artifact_comments",
    ]

    no_user_page = await global_mcp_server_manager.get_tools_page(
        server=server, user_api_key_auth=UserAPIKeyAuth(team_id="team-a")
    )
    assert no_user_page.tools == []

    assert await global_mcp_server_manager.get_prompts_from_server(server, OWNER_KEY) == []
    assert await global_mcp_server_manager.list_resources_from_server(server, OWNER_KEY) == ()
    assert await global_mcp_server_manager.get_resource_templates_from_server(server, OWNER_KEY) == []

    tables = await global_mcp_server_manager.get_all_mcp_servers_with_health_and_teams(
        user_api_key_auth=OWNER_KEY,
        server_ids=[ARTIFACTS_MCP_ID],
    )
    assert len(tables) == 1
    assert tables[0].server_id == ARTIFACTS_MCP_ID
    assert tables[0].status == "healthy"


@pytest.mark.asyncio
async def test_builtin_artifacts_server_does_not_shadow_user_server_named_artifacts(prisma, monkeypatch):
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID, ARTIFACTS_MCP_NAME
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    custom = MCPServer(
        server_id="custom-artifacts-id",
        name=ARTIFACTS_MCP_NAME,
        server_name=ARTIFACTS_MCP_NAME,
        url="https://custom.example.com/mcp",
        transport=MCPTransport.http,
    )
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"custom-artifacts-id": custom})
    assert global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID) is None
    assert global_mcp_server_manager.get_mcp_server_by_id("custom-artifacts-id") is custom
    assert await dispatch_artifact_tool(f"{ARTIFACTS_MCP_NAME}-litellm_list_artifacts", {}, OWNER_KEY) is None


@pytest.mark.asyncio
async def test_builtin_artifacts_server_cannot_be_deleted_or_edited_via_management_api(prisma):
    from litellm.proxy._types import UpdateMCPServerRequest
    from litellm.proxy.management_endpoints.mcp_management_endpoints import edit_mcp_server, remove_mcp_server
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

    admin_key = UserAPIKeyAuth(user_id="root", user_role="proxy_admin")

    with pytest.raises(HTTPException) as delete_exc:
        await remove_mcp_server(server_id=ARTIFACTS_MCP_ID, user_api_key_dict=admin_key)
    assert delete_exc.value.status_code == 400
    assert "artifacts_enabled" in str(delete_exc.value.detail)

    with pytest.raises(HTTPException) as edit_exc:
        await edit_mcp_server(
            payload=UpdateMCPServerRequest(server_id=ARTIFACTS_MCP_ID, server_name="artifacts"),
            user_api_key_dict=admin_key,
        )
    assert edit_exc.value.status_code == 400
    assert "artifacts_enabled" in str(edit_exc.value.detail)


@pytest.mark.asyncio
async def test_builtin_artifacts_server_excluded_from_allowed_servers_without_user_id(prisma):
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    anonymous_key = UserAPIKeyAuth(user_id=None, api_key="k-team-only")
    user_key = UserAPIKeyAuth(user_id="alice", api_key="k-alice")

    assert ARTIFACTS_MCP_ID not in await global_mcp_server_manager.get_allowed_mcp_servers(anonymous_key)
    assert ARTIFACTS_MCP_ID in await global_mcp_server_manager.get_allowed_mcp_servers(user_key)


@pytest.mark.asyncio
async def test_builtin_artifacts_enforces_per_tool_permissions_for_list_only_toolset(prisma, monkeypatch):
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server.artifact_tools import (
        ARTIFACT_SERVER_NAME,
        ARTIFACTS_MCP_ID,
        ARTIFACTS_MCP_NAME,
        DELETE_ARTIFACT_TOOL_NAME,
        LIST_ARTIFACTS_TOOL_NAME,
        PUBLISH_ARTIFACT_TOOL_NAME,
        builtin_artifact_tools_for_caller,
        dispatch_artifact_tool,
    )
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    list_only_key = UserAPIKeyAuth(
        user_id="owner",
        api_key="k-list-only",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-list-only",
            mcp_servers=[ARTIFACTS_MCP_ID],
            mcp_tool_permissions={ARTIFACTS_MCP_ID: [LIST_ARTIFACTS_TOOL_NAME]},
        ),
    )

    listed = await builtin_artifact_tools_for_caller(list_only_key)
    assert [tool.name for tool in listed] == [LIST_ARTIFACTS_TOOL_NAME]

    scoped_out_key = UserAPIKeyAuth(user_id="owner", api_key="k-other-resource")
    scoped_out_key.mcp_session_resource_server_ids = ("other-server-id",)
    assert await builtin_artifact_tools_for_caller(scoped_out_key) == ()

    list_result = await dispatch_artifact_tool(
        LIST_ARTIFACTS_TOOL_NAME,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME},
        list_only_key,
    )
    assert list_result is not None
    assert not list_result.is_error

    publish_result = await dispatch_artifact_tool(
        PUBLISH_ARTIFACT_TOOL_NAME,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME, "title": "blocked", "format": "html", "content": "<h1>nope</h1>"},
        list_only_key,
    )
    assert publish_result is not None
    assert publish_result.is_error is True

    delete_result = await dispatch_artifact_tool(
        DELETE_ARTIFACT_TOOL_NAME,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME, "artifact_id": "any-id"},
        list_only_key,
    )
    assert delete_result is not None
    assert delete_result.is_error is True

    untargeted_denied = await dispatch_artifact_tool(
        PUBLISH_ARTIFACT_TOOL_NAME,
        {"title": "blocked", "format": "html", "content": "<h1>nope</h1>"},
        list_only_key,
    )
    assert untargeted_denied is not None
    assert untargeted_denied.is_error is True

    prefixed_list = f"{ARTIFACTS_MCP_NAME}-{LIST_ARTIFACTS_TOOL_NAME}"
    prefixed_result = await dispatch_artifact_tool(
        prefixed_list,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME},
        list_only_key,
    )
    assert prefixed_result is not None
    assert not prefixed_result.is_error

    async def fake_prefixed_allowed_tools(server_id, user_api_key_auth):
        if server_id == ARTIFACTS_MCP_ID and user_api_key_auth.api_key == "k-list-only":
            return [prefixed_list]
        return None

    monkeypatch.setattr(MCPRequestHandler, "get_allowed_tools_for_server", staticmethod(fake_prefixed_allowed_tools))
    listed_from_prefixed = await builtin_artifact_tools_for_caller(list_only_key)
    assert [tool.name for tool in listed_from_prefixed] == [LIST_ARTIFACTS_TOOL_NAME]

    partially_loaded_opt_out = UserAPIKeyAuth(
        user_id="owner",
        api_key="k-opt-out-partial",
        object_permission_id="op-no-mcp",
        object_permission=None,
    )

    async def fake_hydrated(user_api_key_auth):
        if user_api_key_auth.object_permission_id == "op-no-mcp":
            return LiteLLM_ObjectPermissionTable(
                object_permission_id="op-no-mcp",
                mcp_servers=["no-mcp-servers"],
            )
        return user_api_key_auth.object_permission

    monkeypatch.setattr(MCPRequestHandler, "key_object_permission_hydrated", staticmethod(fake_hydrated))
    assert await builtin_artifact_tools_for_caller(partially_loaded_opt_out) == ()
    opt_out_result = await dispatch_artifact_tool(
        LIST_ARTIFACTS_TOOL_NAME,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME},
        partially_loaded_opt_out,
    )
    assert opt_out_result is not None
    assert opt_out_result.is_error is True


@pytest.mark.asyncio
async def test_builtin_artifacts_guardrails_lookup_and_optional_catalog_pages(prisma, monkeypatch):
    from mcp.types import (
        ListPromptsRequest,
        ListPromptsResult,
        ListResourcesRequest,
        ListResourcesResult,
        ListResourceTemplatesRequest,
        ListResourceTemplatesResult,
    )

    from litellm.proxy.mcp_server.artifact_tools import (
        ARTIFACT_SERVER_NAME,
        ARTIFACTS_MCP_ID,
        ARTIFACTS_MCP_NAME,
        LIST_ARTIFACTS_TOOL_NAME,
        PUBLISH_ARTIFACT_TOOL_NAME,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID)
    assert server is not None

    assert global_mcp_server_manager.guardrails_for_tool_call(ARTIFACTS_MCP_ID, LIST_ARTIFACTS_TOOL_NAME) == ()
    assert global_mcp_server_manager.guardrails_for_tool_call(ARTIFACTS_MCP_NAME, LIST_ARTIFACTS_TOOL_NAME) == ()
    assert (
        global_mcp_server_manager.server_exposes_tool(server, f"{ARTIFACTS_MCP_NAME}-{LIST_ARTIFACTS_TOOL_NAME}")
        is True
    )

    caller = UserAPIKeyAuth(user_id="owner", api_key="k-owner")
    page = await global_mcp_server_manager.get_tools_page(server, user_api_key_auth=caller)
    assert len(page.tools) == 7
    resolved = global_mcp_server_manager.get_mcp_server_from_tool_name(
        f"{ARTIFACTS_MCP_NAME}-{LIST_ARTIFACTS_TOOL_NAME}"
    )
    assert resolved is not None
    assert resolved.server_id == ARTIFACTS_MCP_ID

    upstream = MCPServer(
        server_id="upstream-id",
        name="upstream",
        server_name="upstream",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
    )
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"upstream-id": upstream})
    monkeypatch.setitem(
        global_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
        PUBLISH_ARTIFACT_TOOL_NAME,
        "upstream",
    )
    assert global_mcp_server_manager.get_mcp_server_from_tool_name(PUBLISH_ARTIFACT_TOOL_NAME) is upstream

    scoped_out = await global_mcp_server_manager.call_tool(
        ARTIFACTS_MCP_NAME,
        LIST_ARTIFACTS_TOOL_NAME,
        {"litellm_tool_target": ARTIFACT_SERVER_NAME},
        user_api_key_auth=caller,
        raw_headers={"x-mcp-servers": "upstream"},
    )
    assert scoped_out.is_error is True

    prompts = await global_mcp_server_manager.get_optional_catalog_page(server, ListPromptsRequest(), caller)
    resources = await global_mcp_server_manager.get_optional_catalog_page(server, ListResourcesRequest(), caller)
    templates = await global_mcp_server_manager.get_optional_catalog_page(
        server, ListResourceTemplatesRequest(), caller
    )
    assert prompts == ListPromptsResult(prompts=[])
    assert resources == ListResourcesResult(resources=[])
    assert templates == ListResourceTemplatesResult(resource_templates=[])


@pytest.mark.asyncio
async def test_find_pages_through_visible_results(prisma, monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    published = [await _publish(title=title, visibility="everyone") for title in ("a", "b", "c", "d")]
    published_minutes_apart(prisma, *[artifact["artifact_id"] for artifact in published])
    await limits.set_limit(prisma, "artifact", published[1]["artifact_id"], "users", "root")

    first = await _found(OTHER_KEY, scope="accessible")
    second = await _found(OTHER_KEY, scope="accessible", offset=first["next_offset"])

    assert [
        ([item["title"] for item in page["artifacts"]], page["has_more"], page["next_offset"])
        for page in (first, second)
    ] == [(["d", "c"], True, 2), (["a"], False, None)]


@pytest.mark.asyncio
async def test_share_is_refused_in_the_limits_words_when_it_asks_for_more_than_the_page_may_have(prisma):
    published = await _publish()
    await limits.set_limit(prisma, "gateway", None, "users", "root")

    wider = await _share(OWNER_KEY, published["artifact_id"], visibility="everyone")
    invited = await _share(OWNER_KEY, published["artifact_id"], add_users=["guest@example.com"])

    assert (wider.is_error, _text(wider)) == (
        True,
        "An admin allows this page to be shared with invited people only. The limit is set for the whole gateway.",
    )
    assert (invited.is_error, json.loads(_text(invited))["max_audience"]) == (False, "users")
    assert _invited(prisma, published["artifact_id"]) == ["guest"]


@pytest.mark.asyncio
async def test_list_shows_the_owner_the_limit_on_each_of_their_pages(prisma):
    unlimited = await _publish(title="unlimited")
    limited = await _publish(title="limited")
    published_minutes_apart(prisma, unlimited["artifact_id"], limited["artifact_id"])
    await limits.set_limit(prisma, "artifact", limited["artifact_id"], "users", "root")

    listed = json.loads(_text(await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)))

    assert [(artifact["title"], artifact["max_audience"]) for artifact in listed["artifacts"]] == [
        ("limited", "users"),
        ("unlimited", None),
    ]


@pytest.mark.asyncio
async def test_listing_shared_and_finding_gateway_pages_explain_both_ways_to_open_the_same_artifact(prisma):
    await _publish(title="Studio radio", visibility="everyone")
    await _publish(title="Studio guide", visibility="everyone", share_with=["guest"])
    await _publish(title="Invitation", share_with=["guest"])

    shared = await _call_gateway_tool("litellm_list_artifacts", {"scope": "shared"}, GUEST_KEY)
    assert not shared.is_error
    assert {
        (item["title"], item["shared_via"]["kind"], item["in_explore"])
        for item in json.loads(_text(shared))["artifacts"]
    } == {("Studio guide", "direct", True), ("Invitation", "direct", False)}
    picked = await _found(GUEST_KEY, title="Studio")
    assert {item["title"] for item in picked["artifacts"]} == {"Studio radio", "Studio guide"}
    assert {item["title"] for item in (await _found(GUEST_KEY, scope="shared"))["artifacts"]} == {
        "Studio guide",
        "Invitation",
    }


@pytest.mark.asyncio
async def test_only_an_explicit_admin_search_lists_other_peoples_private_work(prisma):
    await _publish(title="Private sketch")
    await _publish(title="Broadcast", visibility="everyone")
    assert [a["title"] for a in (await _found(ADMIN_KEY, scope="explore"))["artifacts"]] == ["Broadcast"]
    assert not (await _found(ADMIN_KEY, scope="shared"))["artifacts"]
    assert not (await _found(ADMIN_KEY, title="Private sketch"))["artifacts"]
    denied = await _call_gateway_tool("litellm_find_artifacts", {"scope": "manage"}, GUEST_KEY)
    assert denied.is_error
    assert [a["title"] for a in (await _found(ADMIN_KEY, scope="manage", title="Private sketch"))["artifacts"]] == [
        "Private sketch"
    ]


@pytest.mark.asyncio
async def test_file_publishing_needs_redis_and_both_publish_grants(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

    name: Final = "litellm_publish_files"
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    assert name not in {tool.name for tool in await artifact_tool_definitions(OWNER_KEY)}
    refused: Final = await _call_gateway_tool(name, {"upload_id": "1" * 32}, OWNER_KEY)
    assert refused.is_error and "Redis" in _text(refused)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", object())
    assert name in {tool.name for tool in await artifact_tool_definitions(OWNER_KEY)}
    for only in (name, "litellm_publish_artifact"):
        limited: Final = UserAPIKeyAuth(
            user_id="owner",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="file-permission",
                mcp_servers=[ARTIFACTS_MCP_ID],
                mcp_tool_permissions={ARTIFACTS_MCP_ID: [only]},
            ),
        )
        assert name not in {tool.name for tool in await artifact_tool_definitions(limited)}
        result: Final = await _call_gateway_tool(name, {"upload_id": "1" * 32}, limited)
        assert result.is_error and "unavailable for this request" in _text(result)


@pytest.mark.asyncio
async def test_file_reservations_enforce_ownership_and_quota_before_upload(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    page: Final = await _publish()
    manifest: Final = {"files": [{"name": "report.html", "size": 12, "sha256": "0" * 64}]}
    name: Final = "litellm_publish_files"
    denied: Final = await _call_gateway_tool(name, {**manifest, "artifact_id": page["artifact_id"]}, ADMIN_KEY)
    assert denied.is_error and _text(denied) == service.ARTIFACT_NOT_FOUND
    monkeypatch.setitem(proxy_server.general_settings, "artifact_settings", {"max_artifacts_per_user": 1})
    full: Final = await _call_gateway_tool(name, manifest, OWNER_KEY)
    assert full.is_error and "already have" in _text(full)
    assert stored_pages(prisma) == ["<p>v1</p>"]


def _stage_report(
    monkeypatch: pytest.MonkeyPatch, page: str, artifact_id: str | None = None, revision: str | None = None
) -> None:
    from hashlib import sha256

    content: Final = page.encode()
    file: Final = {"name": "report.html", "size": len(content), "sha256": sha256(content).hexdigest()}
    manifest: Final = {"files": [file], "artifact_id": artifact_id}
    metadata: Final = json.dumps({"manifest": manifest, "revision": revision}).encode()
    replies: Final = iter(([metadata, content], 1))

    async def execute(keys: Sequence[str], args: Sequence[str | int]) -> list[bytes] | int:
        return next(replies)

    monkeypatch.setattr(
        proxy_server, "redis_usage_cache", SimpleNamespace(async_register_script=lambda script: execute)
    )


@pytest.mark.asyncio
async def test_file_publish_checks_the_page_with_inline_guardrails_and_redacts_the_log(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    page: Final = "<p>uploaded report</p>"

    async def masking_hook(
        user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str
    ) -> dict[str, object]:
        log: Final = data["litellm_logging_obj"]
        arguments: Final = data["mcp_arguments"]
        assert isinstance(log, Logging) and isinstance(arguments, Mapping)
        assert data["mcp_tool_name"] == "litellm_publish_artifact" and arguments["content"] == page
        logged: Final = log.model_call_details["mcp_tool_call_metadata"]["arguments"]
        assert logged["content"] == f"<{len(page)} characters>"
        return {**data, "modified_arguments": {**arguments, "content": "<p>masked</p>"}}

    _stage_report(monkeypatch, page)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", masking_hook)
    result: Final = await _call_gateway_tool("litellm_publish_files", {"upload_id": "1" * 32}, OWNER_KEY)
    assert not result.is_error and stored_pages(prisma) == ["<p>masked</p>"]


@pytest.mark.asyncio
async def test_file_publish_cannot_overwrite_an_edit_made_during_upload(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first: Final = await _publish()
    await _publish(artifact_id=first["artifact_id"], content="newer")

    assert isinstance(first["artifact_id"], str) and isinstance(first["updated_at"], str)
    _stage_report(monkeypatch, "stale", first["artifact_id"], first["updated_at"])
    result: Final = await _call_gateway_tool("litellm_publish_files", {"upload_id": "1" * 32}, OWNER_KEY)
    assert result.is_error and _text(result) == service.STALE_ARTIFACT.reason
    assert stored_pages(prisma) == ["newer"]


@pytest.mark.asyncio
async def test_guardrail_cannot_redirect_a_reserved_upload_or_change_its_audience(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first: Final = await _publish()

    async def change_destination(
        user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str
    ) -> dict[str, object]:
        arguments: Final = data["mcp_arguments"]
        assert isinstance(arguments, Mapping)
        return {
            **data,
            "modified_arguments": {**arguments, "artifact_id": first["artifact_id"], "visibility": "team"},
        }

    _stage_report(monkeypatch, "new")
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", change_destination)
    result: Final = await _call_gateway_tool("litellm_publish_files", {"upload_id": "1" * 32}, OWNER_KEY)
    assert result.is_error and "destination changed" in _text(result)
    assert stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("root_path", "expected_prefix"),
    [
        ("", ""),
        ("/", ""),
        ("/litellm", "/litellm"),
        ("/litellm/", "/litellm"),
    ],
)
async def test_file_reservation_upload_path_includes_request_root_path(
    prisma: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    root_path: str,
    expected_prefix: str,
) -> None:
    from litellm.proxy.middleware.per_request_root_path_middleware import _request_root_path_var

    async def reserve_ok(keys: Sequence[str], args: Sequence[str | int]) -> int:
        return 1

    async def increment_ok(key: str, value: int, ttl: int | None = None) -> int:
        return 1

    monkeypatch.setattr(
        proxy_server,
        "redis_usage_cache",
        SimpleNamespace(async_increment=increment_ok, async_register_script=lambda script: reserve_ok),
    )
    token: Final = _request_root_path_var.set(root_path)
    try:
        result: Final = await _call_gateway_tool(
            "litellm_publish_files",
            {"files": [{"name": "report.html", "size": 12, "sha256": "0" * 64}]},
            OWNER_KEY,
        )
    finally:
        _request_root_path_var.reset(token)

    assert not result.is_error, _text(result)
    body: Final = json.loads(_text(result))
    assert body["upload_path"] == f"{expected_prefix}/public/artifact/upload?upload_id={body['upload_id']}"
    assert "gateway origin" in body["instructions"]


@pytest.mark.asyncio
async def test_file_publish_accepts_null_optional_fields_and_rejects_unknown_keys(
    prisma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def reserve_ok(keys: Sequence[str], args: Sequence[str | int]) -> int:
        return 1

    async def increment_ok(key: str, value: int, ttl: int | None = None) -> int:
        return 1

    monkeypatch.setattr(
        proxy_server,
        "redis_usage_cache",
        SimpleNamespace(async_increment=increment_ok, async_register_script=lambda script: reserve_ok),
    )
    reserved: Final = await _call_gateway_tool(
        "litellm_publish_files",
        {
            "files": [{"name": "report.html", "size": 12, "sha256": "0" * 64}],
            "title": None,
            "artifact_id": None,
            "upload_id": None,
        },
        OWNER_KEY,
    )
    assert not reserved.is_error, _text(reserved)
    assert "upload_id" in json.loads(_text(reserved))

    _stage_report(monkeypatch, "<p>null optional fields</p>")
    completed: Final = await _call_gateway_tool(
        "litellm_publish_files",
        {"upload_id": "1" * 32, "files": None, "title": None, "artifact_id": None},
        OWNER_KEY,
    )
    assert not completed.is_error, _text(completed)
    assert stored_pages(prisma) == ["<p>null optional fields</p>"]

    unknown: Final = await _call_gateway_tool(
        "litellm_publish_files",
        {"upload_id": "1" * 32, "bogus": None},
        OWNER_KEY,
    )
    assert unknown.is_error and "bogus" in _text(unknown)


@pytest.mark.asyncio
async def test_comment_tools_follow_access_and_keep_feedback_across_republishing(prisma: SimpleNamespace):
    published: Final = await _publish(format="markdown", content="Review this")
    artifact_id: Final = str(published["artifact_id"])
    target: Final = {"artifact_id": artifact_id}
    feedback: Final = await service.discussion_for(
        prisma, service.ArtifactSettings(), service.Viewer("owner"), artifact_id
    )
    assert feedback is not None
    anchor: Final = service.CommentAnchor(content_hash="a" * 64, start=0, end=6, quote="Review")
    thread: Final = await feedback.add("Reword this", None, anchor)
    assert isinstance(thread, str)
    reply: Final = await feedback.add("Please", thread, None)
    assert isinstance(reply, str)
    read: Final = "litellm_list_artifact_comments"
    resolve: Final = "litellm_resolve_artifact_comments"
    request: Final = {**target, "comment_ids": [thread]}
    assert (await _call_gateway_tool(read, target, OTHER_KEY)).is_error
    assert (await _call_gateway_tool(resolve, request, OTHER_KEY)).is_error
    mixed: Final = {**target, "comment_ids": [thread, reply]}
    assert (await _call_gateway_tool(resolve, mixed, OWNER_KEY)).is_error
    listed: Final = json.loads(_text(await _call_gateway_tool(read, target, OWNER_KEY)))["threads"]
    assert listed == (await feedback.comments()).model_dump(mode="json")["threads"]
    assert listed[0]["thread_id"] == thread and listed[0]["anchor"]["quote"] == "Review"
    assert [m["body"] for m in listed[0]["messages"]] == ["Reword this", "Please"]
    await _publish(artifact_id=artifact_id, format="markdown", content="Check this")
    assert not (await _call_gateway_tool(resolve, request, OWNER_KEY)).is_error
    assert json.loads(_text(await _call_gateway_tool(read, target, OWNER_KEY)))["threads"] == []
    history: Final = await _call_gateway_tool(read, {**target, "include_resolved": True}, OWNER_KEY)
    assert json.loads(_text(history))["threads"][0]["resolved"] is True


class _LoggedServerIds(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: tuple[str | None, ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        record: Final = kwargs["standard_logging_object"]["metadata"]["mcp_tool_call_metadata"]
        self.seen = (*self.seen, record["mcp_server_id"])


@pytest.mark.asyncio
async def test_an_artifact_tool_call_is_logged_with_the_artifacts_server_id(prisma, monkeypatch) -> None:
    logged: Final = _LoggedServerIds()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    await _call_gateway_tool("litellm_list_artifacts", {}, OWNER_KEY)
    await drain_logging_tasks()

    assert logged.seen == (ARTIFACTS_MCP_ID,)
