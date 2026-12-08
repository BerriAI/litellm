import json

import pytest
from fastapi import HTTPException
from mcp.types import CallToolResult, TextContent

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server.artifact_tools import artifact_tool_definitions, dispatch_artifact_tool
from tests.unit.proxy.artifacts.fakes import fake_prisma

OWNER_KEY = UserAPIKeyAuth(user_id="owner", team_id="team-a")
OTHER_KEY = UserAPIKeyAuth(user_id="out")


@pytest.fixture
def prisma(monkeypatch):
    database = fake_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example")
    return database


def _session_key_scoped_to(*server_ids: str) -> UserAPIKeyAuth:
    key = UserAPIKeyAuth(user_id="owner")
    key.mcp_session_resource_server_ids = server_ids
    return key


def _text(result) -> str:
    (content,) = result.content
    return content.text


async def _publish(key=OWNER_KEY, **arguments):
    result = await dispatch_artifact_tool(
        "publish_artifact", {"html": "<p>v1</p>", "title": "Report", **arguments}, key
    )
    assert result.is_error is False, _text(result)
    return json.loads(_text(result))


@pytest.mark.asyncio
async def test_tools_are_listed_only_while_artifacts_are_configured(prisma, monkeypatch):
    assert [tool.name for tool in await artifact_tool_definitions(OWNER_KEY)] == [
        "publish_artifact",
        "list_artifacts",
        "delete_artifact",
    ]

    monkeypatch.setattr(proxy_server, "general_settings", {})
    assert await artifact_tool_definitions(OWNER_KEY) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        None,
        _session_key_scoped_to("github"),
        UserAPIKeyAuth(
            user_id="owner",
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="p1", mcp_servers=["no-mcp-servers"]),
        ),
    ],
)
async def test_a_credential_scoped_to_named_servers_or_opted_out_of_mcp_gets_no_artifact_tools(prisma, key):
    assert await artifact_tool_definitions(key) == ()
    assert await dispatch_artifact_tool("publish_artifact", {"html": "<p>x</p>", "title": "t"}, key) is None
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_a_pre_mcp_call_guardrail_that_blocks_stops_the_page_before_it_is_stored(prisma, monkeypatch):
    seen = []

    async def blocking_hook(user_api_key_dict, data, call_type):
        seen.append((call_type, data["mcp_tool_name"], data["mcp_arguments"]["html"]))
        raise HTTPException(status_code=400, detail="blocked by guardrail")

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", blocking_hook)

    with pytest.raises(HTTPException, match="blocked by guardrail"):
        await dispatch_artifact_tool("publish_artifact", {"html": "<p>secret</p>", "title": "t"}, OWNER_KEY)

    assert seen == [("call_mcp_tool", "publish_artifact", "<p>secret</p>")]
    assert prisma.db.litellm_artifacttable.rows == {}
    assert prisma.db.litellm_managedfilecontenttable.rows == {}


@pytest.mark.asyncio
async def test_a_pre_mcp_call_guardrail_that_rewrites_arguments_decides_what_is_stored(prisma, monkeypatch):
    async def masking_hook(user_api_key_dict, data, call_type):
        return {**data, "modified_arguments": {**data["mcp_arguments"], "html": "<p>[REDACTED]</p>"}}

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", masking_hook)

    await _publish(html="<p>secret</p>")

    assert list(prisma.db.litellm_managedfilecontenttable.rows.values()) == [b"<p>[REDACTED]</p>"]


@pytest.mark.asyncio
async def test_a_post_mcp_call_guardrail_that_rewrites_the_result_decides_what_the_caller_reads(prisma, monkeypatch):
    await _publish(title="Payroll for alice")
    redacted = CallToolResult(content=[TextContent(type="text", text="[REDACTED]")])
    seen = []

    async def masking_hook(response, request_data, user_api_key_dict):
        seen.append((request_data["name"], "Payroll for alice" in response.content[0].text, user_api_key_dict))
        return redacted

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_mcp_call_hook", masking_hook)

    listed = await dispatch_artifact_tool("list_artifacts", {}, OWNER_KEY)

    assert listed is redacted
    assert seen == [("list_artifacts", True, OWNER_KEY)]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["publish_artifact", "list_artifacts", "delete_artifact", "some_upstream_tool"])
async def test_dispatch_leaves_the_call_to_normal_routing_when_artifacts_are_off_or_the_name_is_not_ours(
    prisma, monkeypatch, name
):
    if name != "some_upstream_tool":
        monkeypatch.setattr(proxy_server, "general_settings", {})

    assert await dispatch_artifact_tool(name, {"artifact_id": "a"}, OWNER_KEY) is None


@pytest.mark.asyncio
async def test_publish_returns_the_link_and_the_owner_comes_from_the_key(prisma):
    published = await _publish(description="Q4", tags=["Finance"])

    assert published == {
        "artifact_id": published["artifact_id"],
        "title": "Report",
        "description": "Q4",
        "tags": ["finance"],
        "visibility": "private",
        "shared_with": [],
        "owner_user_id": "owner",
        "team_id": "team-a",
        "updated_at": published["updated_at"],
        "is_owner": True,
        "can_edit": True,
        "url": f"https://gateway.example/artifacts/{published['artifact_id']}",
    }


@pytest.mark.asyncio
async def test_publish_with_an_artifact_id_keeps_the_link(prisma):
    first = await _publish()
    second = await _publish(artifact_id=first["artifact_id"], html="<p>v2</p>")

    assert second["url"] == first["url"]
    assert list(prisma.db.litellm_managedfilecontenttable.rows.values()) == [b"<p>v2</p>"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "owner_user_id", "team_id"])
async def test_publish_refuses_arguments_that_try_to_name_the_owner(prisma, field):
    result = await dispatch_artifact_tool(
        "publish_artifact", {"html": "<p>x</p>", "title": "t", field: "someone-else"}, OWNER_KEY
    )

    assert result.is_error is True
    assert _text(result) == f"Invalid arguments for publish_artifact: {field}: Extra inputs are not permitted"
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_list_returns_only_the_callers_artifacts_with_links(prisma):
    mine = await _publish()

    for_owner = json.loads(_text(await dispatch_artifact_tool("list_artifacts", None, OWNER_KEY)))
    for_other = json.loads(_text(await dispatch_artifact_tool("list_artifacts", {}, OTHER_KEY)))

    assert [(item["artifact_id"], item["url"]) for item in for_owner["artifacts"]] == [
        (mine["artifact_id"], mine["url"])
    ]
    assert for_other == {"artifacts": [], "has_more": False}


@pytest.mark.asyncio
async def test_another_key_cannot_update_or_delete_and_cannot_tell_the_artifact_exists(prisma):
    mine = await _publish(visibility="org")

    update = await dispatch_artifact_tool(
        "publish_artifact", {"html": "<p>x</p>", "title": "t", "artifact_id": mine["artifact_id"]}, OTHER_KEY
    )
    delete = await dispatch_artifact_tool("delete_artifact", {"artifact_id": mine["artifact_id"]}, OTHER_KEY)
    missing = await dispatch_artifact_tool("delete_artifact", {"artifact_id": "does-not-exist"}, OTHER_KEY)

    assert [(r.is_error, _text(r)) for r in (update, delete, missing)] == [(True, "Artifact not found")] * 3
    assert list(prisma.db.litellm_managedfilecontenttable.rows.values()) == [b"<p>v1</p>"]


@pytest.mark.asyncio
async def test_owner_can_delete(prisma):
    mine = await _publish()

    result = await dispatch_artifact_tool("delete_artifact", {"artifact_id": mine["artifact_id"]}, OWNER_KEY)

    assert (result.is_error, _text(result)) == (False, f"Deleted artifact {mine['artifact_id']}")
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_caller_without_a_user_cannot_publish(prisma):
    key = UserAPIKeyAuth(team_id="team-a")
    result = await dispatch_artifact_tool("publish_artifact", {"html": "<p>x</p>", "title": "t"}, key)

    assert result.is_error is True
    assert prisma.db.litellm_artifacttable.rows == {}
