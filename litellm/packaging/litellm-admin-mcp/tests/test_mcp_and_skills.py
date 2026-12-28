import base64
from email.parser import BytesParser
from email.policy import default
from io import BytesIO
import json
import re
from zipfile import ZipFile

import httpx2
import pytest

from conftest import data, session_for
from litellm_admin_mcp.catalog import OPERATIONS
from litellm_admin_mcp.skills import FORM_TOOLS


MARKDOWN = "---\nname: demo\ndescription: Example skill\n---\n\nSummarize the document.\n"


@pytest.fixture
def management(stub):
    paths = {}
    form = {"type": "object", "required": ["file"], "properties": {
        "file": {"type": "string", "contentMediaType": "application/octet-stream"},
        "version": {"type": "string"},
        "metadata": {"anyOf": [{"type": "string", "contentSchema": {"$ref": "#/components/schemas/Metadata"}},
                               {"type": "null"}]},
    }}
    schemas = {"Upload": form, "Metadata": {"type": "object", "required": ["name"],
               "properties": {"name": {"type": "string"}}}}
    for op in OPERATIONS:
        if not op.path.startswith(("/v1/mcp/", "/skill-hub/")):
            continue
        definition = {"operationId": op.operation_id, "parameters": [
            {"in": "path", "name": key, "schema": {"type": "string"}}
            for key in re.findall(r"{(\w+)}", op.path)]}
        if op.name in FORM_TOOLS:
            schema = {"$ref": "#/components/schemas/Upload"}
            if op.name == "scan_skill":
                schema = {"type": "object", "properties": {"file": {}, "source": {
                    "type": "string", "contentSchema": {"type": "object", "required": ["url"]}}}}
            if op.name == "replace_skill_submission_archive":
                schema = {"type": "object", "required": ["file", "expected_revision"],
                          "properties": {"file": {}, "expected_revision": {"type": "integer", "minimum": 0}}}
            definition["requestBody"] = {"content": {"multipart/form-data": {"schema": schema}}}
        elif op.method in {"POST", "PUT"}:
            definition["requestBody"] = {"content": {"application/json": {"schema": {"type": "object"}}}}
        paths.setdefault(op.path, {})[op.method.lower()] = definition
    stub.spec = {"paths": paths, "components": {"schemas": schemas}}
    original = stub.handle
    stub.calls = []
    stub.reply = httpx2.Response(200, json={"status": "ok"})

    def handle(request):
        if request.url.path in {"/user/info", "/openapi.json"}:
            return original(request)
        stub.calls.append(request)
        if stub.timeout:
            raise httpx2.ReadTimeout("private upstream details")
        return stub.reply

    stub.handle = handle
    return stub


def fields(request):
    message = BytesParser(policy=default).parsebytes(
        b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content)
    return {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()}


async def test_default_tools_and_read_only(management):
    async with session_for(management) as session:
        names = {tool.name for tool in (await session.list_tools()).tools}
        assert {"upload_skill", "register_mcp_server", "create_mcp_server", "approve_skill_submission"} <= names
        assert names - {"describe_admin_tool", "read_admin_result"} == {
            op.name for op in OPERATIONS if op.path.startswith(("/v1/mcp/", "/skill-hub/"))
        }
    async with session_for(management, read_only=True) as session:
        names = {tool.name for tool in (await session.list_tools()).tools}
        assert {"list_skills", "get_mcp_server"} <= names
        assert not {"upload_skill", "create_mcp_server", "approve_skill_submission"} & names
        assert (await session.call_tool("upload_skill", {"body": {"file": {"skill_md": MARKDOWN}}})).is_error
    assert not management.calls


async def test_upload_and_edit_submission(management):
    async with session_for(management, schema_mode="discovery", api_key="viewer") as session:
        detail = data(await session.call_tool("describe_admin_tool", {"name": "upload_skill"}))
        assert "Metadata" in detail["inputSchema"]["$defs"]
        body = {"file": {"skill_md": MARKDOWN}, "metadata": {"name": "demo"}, "version": "1.0.0"}
        data(await session.call_tool("upload_skill", {"body": body}))
        request, = management.calls
        assert request.headers["authorization"] == "Bearer " + "viewer"
        assert "litellm-changed-by" not in request.headers
        parts = fields(request)
        assert json.loads(parts["metadata"]) == body["metadata"]
        assert parts["version"] == b"1.0.0"
        with ZipFile(BytesIO(parts["file"])) as archive:
            assert archive.namelist() == ["SKILL.md"]
            assert archive.read("SKILL.md") == MARKDOWN.encode()
        file = {"zip_base64": base64.b64encode(parts["file"]).decode()}
        data(await session.call_tool("replace_skill_submission_archive", {
            "path": {"submission_id": "revision"}, "body": {"file": file, "expected_revision": 0}}))
        assert fields(management.calls[-1]) == {"file": parts["file"], "expected_revision": b"0"}


async def test_scan_and_invalid_forms(management):
    source = {"url": "https://example.org/demo"}
    async with session_for(management) as session:
        data(await session.call_tool("scan_skill", {"body": {"source": source}}))
        assert json.loads(fields(management.calls[0])["source"]) == source
        for body in [{}, {"file": {"path": "local.zip"}}, {"file": {"zip_base64": "!"}},
                     {"file": {"skill_md": MARKDOWN, "zip_base64": "AAAA"}},
                     {"file": {"skill_md": MARKDOWN}, "metadata": {}}]:
            assert (await session.call_tool("upload_skill", {"body": body})).is_error
        assert (await session.call_tool("scan_skill", {"body": {"file": {"skill_md": MARKDOWN}, "source": source}})).is_error
    assert len(management.calls) == 1


async def test_skill_downloads_and_delete(management):
    async with session_for(management) as session:
        for tool, media, raw, key in [
            ("download_skill_archive", "application/zip", b"PK\x03\x04\xff" * 4000, "zip_base64"),
            ("get_skill_content", "text/markdown; charset=utf-8", MARKDOWN.encode(), "content"),
            ("export_skill_downloads", "text/csv", b"name,count\ndemo,1\n", "csv"),
        ]:
            management.reply = httpx2.Response(200, content=raw, headers={"content-type": media})
            result = data(await session.call_tool(tool, {"path": {"name": "demo"}}))
            assert result == {key: base64.b64encode(raw).decode() if key == "zip_base64" else raw.decode()}
        management.reply = httpx2.Response(204)
        assert data(await session.call_tool("delete_skill", {"path": {"name": "demo"}})) == {"status": 204}


async def test_mcp_credentials_and_route_grants(management):
    body = {"server_name": "demo", "url": "https://example.org/mcp", "transport": "http"}
    management.reply = httpx2.Response(200, json={**body, "credentials": {"auth_value": "private"},
        "env": {"example": "private"}, "static_headers": {"extra": "private"}, "args": ["private"],
        "source_url": "https://example.org/?q=private", "description": "x" * 20000})
    async with session_for(management) as session:
        result = data(await session.call_tool("create_mcp_server", {"body": body}))
        request, = management.calls
        assert request.headers["litellm-changed-by"] == "alice-admin"
        assert json.loads(request.content) == body
        full = data(await session.call_tool("read_admin_result", result["full_read"]))
        assert "private" not in str(full) and full["url"] == body["url"]
        management.denied_paths.add("/v1/mcp/server/demo")
        for server in ("demo", "health", "submissions"):
            assert (await session.call_tool("get_mcp_server", {"path": {"server_id": server}})).is_error
    assert len(management.calls) == 1


async def test_gateway_denial_and_uncertain_write(management):
    async with session_for(management, api_key="viewer") as session:
        management.reply = httpx2.Response(403, json={"detail": "private"})
        denied = await session.call_tool("create_mcp_server", {"body": {"server_name": "demo"}})
        assert denied.is_error and "403" in str(denied) and "private" not in str(denied)
        management.timeout = True
        failed = await session.call_tool("upload_skill", {"body": {"file": {"skill_md": MARKDOWN}}})
        assert failed.is_error and "before retrying" in str(failed) and "private" not in str(failed)
    assert len(management.calls) == 2


@pytest.mark.parametrize("tool,field", [("delete_mcp_server", "server_id"), ("delete_mcp_toolset", "toolset_id")])
async def test_empty_accepted_mcp_deletions(management, tool, field):
    management.reply = httpx2.Response(202)
    async with session_for(management) as session:
        assert data(await session.call_tool(tool, {"path": {field: "demo"}})) == {"status": 202}
    assert len(management.calls) == 1


async def test_mcp_tool_schema_preserves_argument_definitions(management):
    schema = {"type": "object", "properties": {
        "command": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}},
        "config": {"type": "object", "properties": {"headers": {"type": "object"}, "env": {"type": "object"}}},
        "credentials": {"type": "string", "writeOnly": True},
    }}
    management.reply = httpx2.Response(200, json={"tools": [
        {"name": "demo", "inputSchema": schema, "credentials": {"auth_value": "private"}}]})
    async with session_for(management) as session:
        tool, = data(await session.call_tool("list_mcp_tools", {}))["tools"]
        assert tool == {"name": "demo", "inputSchema": schema, "credentials": "[redacted]"}
