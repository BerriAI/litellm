import base64
import json

import httpx2
import pytest

from conftest import data, session_for
from litellm_admin_mcp.catalog import BY_NAME
from litellm_admin_mcp.results import SECRET_RESULTS


@pytest.fixture
def admin(stub):
    model = {"in": "path", "name": "model", "required": True, "schema": {"type": "string"}}
    kind = {"type": "string", "enum": ["general", "context_window", "content_policy"]}
    kinds = [model, {"in": "query", "name": "fallback_type", "schema": kind}]
    schemas = {
        "FallbackCreateRequest": {"type": "object", "required": ["model", "fallback_models"], "properties": {
            "model": {"type": "string"}, "fallback_models": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "fallback_type": kind}},
        "Settings": {"type": "object", "required": ["router_settings"], "additionalProperties": False,
                     "properties": {"router_settings": {"type": "object"}}},
        "Manager": {"type": "object", "properties": {"$ref": {"type": "string"}}},
    }

    def body(name):
        return {"required": True, "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}}}

    stub.spec = {"components": {"schemas": schemas}, "paths": {
        "/router/settings": {
            "get": {"operationId": "get_router_settings_router_settings_get"},
            "patch": {"operationId": "update_router_settings_router_settings_patch", "requestBody": body("Settings")}},
        "/router/fields": {"get": {"operationId": "get_router_fields_router_fields_get"}},
        "/fallback": {"post": {"operationId": "create_fallback_fallback_post", "requestBody": body("FallbackCreateRequest")}},
        "/fallback/{model}": {verb: {"operationId": f"{verb}_fallback_fallback__model__{verb}", "parameters": kinds}
                              for verb in ("get", "delete")},
        "/management/v1/roles/{role_id}": {"delete": {"operationId": "delete_role_management_v1_roles__role_id__delete",
                                                      "parameters": [{**model, "name": "role_id"}]}},
        "/credentials": {"get": {"operationId": "get_credentials_credentials_get"}},
        "/user/daily/activity/export": {"get": {"operationId": "get_user_daily_activity_export_user_daily_activity_export_get"}},
        "/scim/v2/Users": {"post": {"operationId": BY_NAME["scim_create_user"].operation_id, "requestBody": body("Manager")}},
        "/upload/logo": {"post": {"operationId": "upload_logo_upload_logo_post", "requestBody": {"content": {
            "multipart/form-data": {"schema": {"properties": {"file": {"type": "string"}}}}}}}},
    }}
    original = stub.handle
    stub.calls = []
    stub.reply = httpx2.Response(200, json={"ok": True})

    def handle(request):
        if request.url.path in {"/user/info", "/openapi.json"}:
            return original(request)
        stub.calls.append(request)
        if stub.timeout:
            raise httpx2.ReadTimeout("private upstream detail")
        return stub.reply

    stub.handle = handle
    return stub


@pytest.mark.parametrize("kind", ["general", "context_window", "content_policy"])
async def test_fallback_lifecycle(admin, kind):
    name = "provider/model"
    body = {"model": name, "fallback_models": ["backup/a", "backup/b"], "fallback_type": kind}
    target = {"path": {"model": name}, "query": {"fallback_type": kind}}
    async with session_for(admin, schema_mode="discovery") as session:
        schema = data(await session.call_tool("describe_admin_tool", {"name": "create_fallback"}))["inputSchema"]
        assert schema["properties"]["body"]["properties"]["fallback_models"]["minItems"] == 1
        assert (await session.call_tool("create_fallback", {"body": {**body, "fallback_models": []}})).is_error
        data(await session.call_tool("create_fallback", {"body": body}))
        data(await session.call_tool("get_fallback", target))
        data(await session.call_tool("delete_fallback", target))
    post, get, delete = admin.calls
    assert (post.method, post.url.path, json.loads(post.content)) == ("POST", "/fallback", body)
    assert (get.method, delete.method) == ("GET", "DELETE")
    assert get.url == delete.url and get.url.path == "/fallback/provider/model"
    assert get.url.params["fallback_type"] == kind
    assert all(r.headers["authorization"] == "Bearer " + "alice-admin" for r in admin.calls)


async def test_router_settings_and_read_only(admin):
    patch = {"body": {"router_settings": {"num_retries": 0}}}
    async with session_for(admin, read_only=True) as session:
        names = {t.name for t in (await session.list_tools()).tools}
        assert {"get_router_fields", "get_router_settings", "get_fallback"} <= names
        assert not names & {"create_fallback", "delete_fallback", "update_router_settings"}
        assert (await session.call_tool("update_router_settings", patch)).is_error
        data(await session.call_tool("get_router_settings", {}))
    async with session_for(admin) as session:
        data(await session.call_tool("update_router_settings", patch))
    get, update = admin.calls
    assert get.method == "GET" and update.method == "PATCH" and update.url.path == get.url.path == "/router/settings"
    assert json.loads(update.content) == patch["body"]
    del admin.spec["paths"]["/router/settings"]["patch"]
    async with session_for(admin) as session:
        assert "update_router_settings" not in {t.name for t in (await session.list_tools()).tools}


async def test_reject_invalid_resource_and_unauthorized_calls(admin):
    admin.denied_paths = {"/fallback/provider/blocked"}
    admin.denied_tools = {"create_fallback"}
    async with session_for(admin) as session:
        for name in ("/bad", "bad/", "a//b", "a/../b", "a/%2f", "a/./b", "a\\b", "provider/blocked"):
            assert (await session.call_tool("delete_fallback", {"path": {"model": name}})).is_error
        assert (await session.call_tool("delete_role", {"path": {"role_id": "a/b"}})).is_error
        assert (await session.call_tool("create_fallback", {"body": {"model": "a", "fallback_models": ["b"]}})).is_error
        missing = await session.call_tool("describe_admin_tool", {"name": "unknown_admin_operation"})
        assert missing.is_error and "not in the admin connector catalog" in missing.content[0].text
    assert not admin.calls


async def test_uncertain_delete_not_retried(admin):
    admin.timeout = True
    async with session_for(admin) as session:
        result = await session.call_tool("delete_fallback", {"path": {"model": "primary"}})
        assert result.is_error and "before retrying" in result.content[0].text
    assert len(admin.calls) == 1


async def test_secrets_empty_writes_csv_and_literal_ref(admin):
    assert {"create_user", "bulk_create_users", "bulk_generate_team_keys"} <= SECRET_RESULTS
    async with session_for(admin) as session:
        admin.reply = httpx2.Response(200, json={"credential_values": {"key": "private"},
                                              "credential_info": {"azure_api_key": "private"}})
        result = data(await session.call_tool("get_credentials", {}))
        assert "private" not in json.dumps(result)
        admin.reply = httpx2.Response(204)
        assert data(await session.call_tool("delete_role", {"path": {"role_id": "demo"}})) == {"status": 204}
        admin.reply = httpx2.Response(200, content=b"a,b\n", headers={"content-type": "text/csv"})
        assert data(await session.call_tool("get_user_daily_activity_export", {})) == {"csv": "a,b\n"}
        admin.reply = httpx2.Response(200, json={})
        data(await session.call_tool("scim_create_user", {"body": {"$ref": "manager"}}))
        assert json.loads(admin.calls[-1].content) == {"$ref": "manager"}


async def test_inline_upload_rejects_paths_and_invalid_base64(admin):
    async with session_for(admin) as session:
        for body in ({"path": "/etc/passwd"}, {"extension": "png", "image_base64": "!"}):
            assert (await session.call_tool("upload_logo", {"body": body})).is_error
        data(await session.call_tool("upload_logo", {"body": {"extension": "png", "image_base64": base64.b64encode(b"image-data").decode()}}))
    request, = admin.calls
    assert b'filename="asset.png"' in request.content and b"image-data" in request.content


async def test_live_management_discovery_refreshes_without_restarting(admin):
    original = admin.handle

    def handle(request):
        response = original(request)
        if request.url.path != "/user/info":
            return response
        profile = response.json()
        permissions = profile["admin_mcp_permissions"]
        permissions["tools"].append("post_widgets")
        if request.url.params.get("mcp_tool") == "post_widgets":
            permissions["action_allowed"] = request.url.params.get("mcp_path") in (None, "/widgets")
        return httpx2.Response(200, json=profile)

    admin.handle = handle
    async with session_for(admin) as session:
        assert "post_widgets" not in {t.name for t in (await session.list_tools()).tools}
        entry = {"operationId": "create_widget", "x-litellm-route-category": "management",
                 "requestBody": {"required": True, "content": {"application/json": {"schema": {
                     "type": "object", "required": ["color"], "properties": {"color": {"type": "string"}}}}}}}
        admin.spec["paths"]["/widgets"] = {"post": entry}
        tools = {t.name: t for t in (await session.list_tools()).tools}
        assert tools["post_widgets"].annotations.read_only_hint is False
        assert (await session.call_tool("post_widgets", {"body": {}})).is_error
        data(await session.call_tool("post_widgets", {"body": {"color": "green"}}))
        request, = admin.calls
        assert (request.method, request.url.path, json.loads(request.content)) == ("POST", "/widgets", {"color": "green"})
        async with session_for(admin, read_only=True) as reader:
            assert (await reader.call_tool("post_widgets", {"body": {"color": "green"}})).is_error
        entry["x-litellm-route-category"] = "inference"
        assert "post_widgets" not in {t.name for t in (await session.list_tools()).tools}
        assert (await session.call_tool("post_widgets", {"body": {"color": "green"}})).is_error
        assert len(admin.calls) == 1


async def test_scoped_standalone_discovery_only_auto_adds_labeled_admin_routes(admin):
    for category in ("management", "inference", "auth", "dataplane_local", "unknown", None):
        admin.spec["paths"][f"/{category}"] = {"get": {"operationId": "inspect", "tags": ["management"],
                                                      "x-litellm-route-category": category}}
    async with session_for(admin, api_key="viewer") as session:
        names = {t.name for t in (await session.list_tools()).tools}
        assert "get_management" in names
        assert not names.intersection({"get_inference", "get_auth", "get_unknown", "get_none"})
        data(await session.call_tool("get_management", {}))
        request, = admin.calls
        assert request.headers["authorization"] == "Bearer " + "viewer"
        assert "litellm-changed-by" not in request.headers
