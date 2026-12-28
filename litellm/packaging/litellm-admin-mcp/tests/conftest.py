import base64
from contextlib import asynccontextmanager
import hashlib
import json
from urllib.parse import parse_qs, urlencode, urlsplit

import anyio
import httpx2
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
import pytest

from litellm_admin_mcp.config import Config
from litellm_admin_mcp.catalog import OPERATIONS
from litellm_admin_mcp.gateway import Gateway
from litellm_admin_mcp.server import create_server


SPEC = {
    "openapi": "3.1.0",
    "paths": {
        "/key/generate": {"post": {"operationId": "generate_key_fn_key_generate_post", "requestBody": {
            "required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Key"}}}}}},
        "/key/list": {"get": {"operationId": "list_keys_key_list_get", "parameters": [
            {"in": "query", "name": "page", "schema": {"type": "integer", "minimum": 1}},
            {"in": "query", "name": "size", "schema": {"type": "integer", "minimum": 1, "maximum": 50}},
        ]}},
        "/model/new": {"post": {"operationId": "add_new_model_model_new_post", "requestBody": {
            "required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Deployment"}}}}}},
        "/v1/model/info": {"get": {"operationId": "model_info_v1_v1_model_info_get", "parameters": [
            {"in": "query", "name": "litellm_model_id", "schema": {"type": "string"}},
        ]}},
        "/key/{key}/reset_spend": {"post": {"operationId": "reset_key_spend_fn_key__key__reset_spend_post",
            "parameters": [{"in": "path", "name": "key", "required": True, "schema": {"type": "string"}}]}},
        "/unreviewed": {"post": {"operationId": "flush_everything"}},
    },
    "components": {"schemas": {
        "Key": {"type": "object", "properties": {"key_alias": {"type": "string"}, "max_budget": {"type": "number"}},
                "required": ["key_alias"], "additionalProperties": False},
        "Deployment": {"type": "object", "required": ["model_name", "litellm_params", "model_info"], "properties": {
            "model_name": {"type": "string"}, "litellm_params": {"$ref": "#/components/schemas/Params"},
            "model_info": {"type": "object"}}},
        "Params": {"type": "object", "required": ["model"], "properties": {
            "model": {"type": "string"}, "litellm_credential_name": {"type": "string"}}},
    }},
}


class StubGateway:
    def __init__(self):
        self.requests = []
        self.writes = []
        self.keys = []
        self.models = []
        self.status = 200
        self.timeout = False
        self.revoke = False
        self.revoked = set()
        self.spec = SPEC
        self.denied_tools = set()
        self.denied_paths = set()
        self.admins = {"alice-admin", "bob-admin"}
        self.members = {"viewer"}

    def handle(self, request):
        self.requests.append(request)
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if token == "invalid":
            return httpx2.Response(401, json={})
        if request.url.path == "/key/info" and token == "team-key":
            return httpx2.Response(404, json={})
        if request.url.path == "/user/info" and token == "team-key":
            return httpx2.Response(404, json={"error": {"message": "User None not found"}})
        if request.url.path == "/user/info":
            role = "proxy_admin" if token in self.admins and token not in self.revoked else "internal_user"
            tools = [op.name for op in OPERATIONS if op.name not in self.denied_tools]
            return httpx2.Response(200, json={
                "user_id": token, "user_info": {"user_id": token, "user_role": role},
                "admin_mcp_permissions": {
                    "tools": tools,
                    "action_allowed": request.url.params.get("mcp_tool") in tools
                    and request.url.params.get("mcp_path") not in self.denied_paths,
                },
            })
        if request.url.path == "/openapi.json":
            return httpx2.Response(200, json=self.spec)
        if token in self.members:
            assert "litellm-changed-by" not in request.headers
            return httpx2.Response(403, json={})
        assert token in self.admins
        assert request.headers["litellm-changed-by"] == token
        if request.method != "GET":
            self.writes.append(request)
            if self.revoke:
                self.revoked.add(token)
            if self.timeout:
                raise httpx2.ReadTimeout("secret upstream message must not escape")
            if self.status != 200:
                return httpx2.Response(self.status, json={"secret": "upstream-secret"}, headers={"Location": "https://untrusted.example"})
        if request.url.path == "/key/generate":
            body = json.loads(request.content)
            value = {**body, "key": "sk-" + "created-for-" + token, "echo": token}
            self.keys.append(value)
            return httpx2.Response(200, json=value)
        if request.url.path == "/key/list":
            return httpx2.Response(200, json={"keys": self.keys})
        if request.url.path == "/model/new":
            body = json.loads(request.content)
            model = {**body, "model_info": {"id": "model-1"}, "litellm_params": {
                **body["litellm_params"], "api_key": "provider-secret", "aws_session_token": "aws-secret"}}
            self.models.append(model)
            return httpx2.Response(200, json={"model_id": "model-1", "litellm_params": json.dumps(model["litellm_params"])})
        if request.url.path == "/v1/model/info":
            return httpx2.Response(200, json={"data": self.models})
        if request.url.path.endswith("/reset_spend"):
            return httpx2.Response(200, json={"status": "ok"})
        raise AssertionError("Unexpected gateway route")


class SignInGateway(StubGateway):
    """A gateway whose admin API also runs the proxy's native-client sign-in."""

    def __init__(self):
        super().__init__()
        self.contract = {}
        self.clients = {}
        self.codes = {}
        self.refresh_tokens = {}
        self.rejected = set()
        self.blocked = set()
        self.revocations = []
        self.revocation_status = 200
        self.non_admin_sign_ins = 0
        self.issued = 0

    def handle(self, request):
        base = str(request.url.join("/")).rstrip("/")
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if request.url.path == "/.well-known/litellm-cli-auth":
            self.requests.append(request)
            return httpx2.Response(200, json={
                "contract_version": 1, "issuer": base, "authorization_endpoint": base + "/authorize",
                "token_endpoint": base + "/token", "registration_endpoint": base + "/register",
                "revocation_endpoint": base + "/revoke", "resource": base,
                "code_challenge_methods_supported": ["S256"], **self.contract})
        if request.url.path == "/register":
            self.requests.append(request)
            body = json.loads(request.content)
            assert body["token_endpoint_auth_method"] == "none"
            assert all(urlsplit(uri).hostname == "127.0.0.1" for uri in body["redirect_uris"])
            client_id = f"client-{len(self.clients) + 1}"
            self.clients[client_id] = body["redirect_uris"]
            return httpx2.Response(201, json={"client_id": client_id, **body})
        if request.url.path == "/authorize":
            self.requests.append(request)
            return httpx2.Response(302, headers={"Location": self.approve(str(request.url))})
        if request.url.path == "/token":
            self.requests.append(request)
            return self.token({k: v[0] for k, v in parse_qs(request.content.decode()).items()}, base)
        if request.url.path == "/revoke":
            self.requests.append(request)
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.revocations.append(form)
            if self.revocation_status == 200 and self.refresh_tokens.get(form["token"]) == form["client_id"]:
                del self.refresh_tokens[form["token"]]
            return httpx2.Response(self.revocation_status, json={})
        if request.url.path == "/user/info" and token in self.rejected:
            self.requests.append(request)
            return httpx2.Response(401, json={"error": {"message": "Authentication Error"}})
        if request.url.path == "/user/info" and token in self.blocked:
            self.requests.append(request)
            return httpx2.Response(200, json={
                "user_id": token, "user_info": {"user_id": token, "user_role": "proxy_admin", "blocked": True}})
        return super().handle(request)

    def approve(self, url, error=None):
        params = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        assert params["response_type"] == "code" and params["code_challenge_method"] == "S256"
        assert params["redirect_uri"] in self.clients[params["client_id"]]
        assert params["resource"] == str(httpx2.URL(url).join("/")).rstrip("/")
        if error:
            return params["redirect_uri"] + "?" + urlencode({"error": error, "state": params["state"]})
        code = f"code-{len(self.codes) + 1}"
        self.codes[code] = params
        return params["redirect_uri"] + "?" + urlencode({"code": code, "state": params["state"]})

    def token(self, form, base):
        assert form["resource"] == base
        if form["grant_type"] == "refresh_token":
            if self.refresh_tokens.pop(form["refresh_token"], None) != form["client_id"]:
                return httpx2.Response(400, json={"error": "invalid_grant"})
            return self.issue(form["client_id"])
        granted = self.codes.pop(form["code"], None)
        if granted is None:
            return httpx2.Response(400, json={"error": "invalid_grant"})
        challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
        assert (form["client_id"], form["redirect_uri"], challenge) == (
            granted["client_id"], granted["redirect_uri"], granted["code_challenge"])
        return self.issue(form["client_id"])

    def issue(self, client_id):
        self.issued += 1
        access, refresh = f"signed-in-admin-{self.issued}", f"refresh-{self.issued}"
        if self.non_admin_sign_ins:
            self.non_admin_sign_ins -= 1
            self.members.add(access)
        else:
            self.admins.add(access)
        self.refresh_tokens[refresh] = client_id
        return httpx2.Response(200, json={
            "access_token": access, "refresh_token": refresh, "token_type": "Bearer", "expires_in": 3600})


@pytest.fixture
def stub():
    return StubGateway()


@asynccontextmanager
async def connected(gateway, message_handler=None, **options):
    server = create_server(gateway, **options)
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        async with anyio.create_task_group() as group:
            group.start_soon(server.run, *server_streams, server.create_initialization_options())
            async with ClientSession(*client_streams, message_handler=message_handler) as session:
                await session.initialize()
                yield session
            group.cancel_scope.cancel()


@asynccontextmanager
async def session_for(stub, **overrides):
    config = Config("https://gateway.example.com", **{"api_key": "alice-admin", **overrides})
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(stub.handle)) as client:
        async with connected(Gateway(config, client)) as session:
            yield session


def data(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)
