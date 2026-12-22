import json
import time
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import yaml
from integration._support.client import eventually, gateway_from_environment
from integration._support.database import write_rows
from integration._support.mcp import McpCaller, call_tool, mcp_peer, tool_calls
from integration._support.oauth_server import oauth_server
from integration._support.process import CONFIGURATION, owned_proxy
from integration._support.timing import assert_enforced_within
from pydantic import TypeAdapter

_SERVER: Final = "archive-stable"
_DEFAULTS: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_CUSTOM_AUTH: Final = f"""
import os

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role="proxy_admin")
    supplied_id = {{"other": "another-permission", "none": None}}.get(api_key.split("-")[0], api_key)
    return UserAPIKeyAuth(
        api_key=api_key,
        user_id="reader",
        object_permission_id=api_key,
        object_permission=supplied_id
        and LiteLLM_ObjectPermissionTable(object_permission_id=supplied_id, mcp_servers=["{_SERVER}"]),
    )
"""


def test_custom_auth_permission_without_a_stored_row_keeps_calling_a_plain_server(tmp_path: Path) -> None:
    absent, other_absent, none_absent, unassigned, assigned, other_assigned = (
        f"{supplied}-{uuid4().hex}" for supplied in ("same", "other", "none", "same", "same", "other")
    )
    (tmp_path / "profile_auth.py").write_text(_CUSTOM_AUTH)
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    general: Final = CONFIGURATION.validate_python(settings["general_settings"])
    config: Final = tmp_path / "config.yaml"
    with mcp_peer() as peer, gateway_from_environment() as shared:
        server: Final = {**peer.registration(), "server_id": _SERVER, "alias": "archive", "allow_all_keys": True}
        config.write_text(
            yaml.safe_dump(
                {
                    **settings,
                    "general_settings": {
                        **general,
                        "custom_auth": "profile_auth.authenticate",
                        "user_api_key_cache_ttl": 2,
                    },
                    "mcp_servers": {"archive": server},
                }
            )
        )
        with owned_proxy(shared, tmp_path, {}, config=config) as gateway:
            for link, grants in (
                (unassigned, {}),
                (assigned, {_SERVER: "Reader"}),
                (other_assigned, {_SERVER: "Reader"}),
            ):
                write_rows(
                    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
                    "VALUES (%s, ARRAY[%s], %s::jsonb)",
                    (link, _SERVER, json.dumps(grants)),
                    database_url=gateway.database_url,
                )
            served: Final = tuple(
                call_tool(gateway, link, _SERVER, "archive-add", {"a": 2, "b": 3})
                for link in (absent, other_absent, none_absent, unassigned)
            )
            assert [response.status_code for response in served] == [200] * 4, [r.text for r in served]
            assert len(tool_calls(peer.drain())) == 4
            for link in (assigned, other_assigned):
                refused = call_tool(gateway, link, _SERVER, "archive-add", {"a": 2, "b": 3})
                assert refused.status_code == 500, refused.text
                assert "Reader" in refused.text and "does not exist" in refused.text
            assert not tool_calls(peer.drain())
            write_rows(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
                "VALUES (%s, ARRAY[%s], %s::jsonb)",
                (absent, _SERVER, json.dumps({_SERVER: "Reader"})),
                database_url=gateway.database_url,
            )
            used_once_expired: Final = eventually(
                lambda: call_tool(gateway, absent, _SERVER, "archive-add", {"a": 2, "b": 3}),
                lambda response: response.status_code == 500,
            )
            assert "Reader" in used_once_expired.text and "does not exist" in used_once_expired.text
            locked: Final = f"same-{uuid4().hex}"
            write_rows(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) '
                "VALUES (%s, ARRAY[%s])",
                (locked, _SERVER),
                database_url=gateway.database_url,
            )
            assert gateway.database_url is not None
            with psycopg.connect(gateway.database_url) as blocker:
                blocker.execute('LOCK TABLE "LiteLLM_ObjectPermissionTable" IN ACCESS EXCLUSIVE MODE')
                started: Final = time.monotonic()
                unhindered: Final = call_tool(gateway, locked, _SERVER, "archive-add", {"a": 2, "b": 3})
                waited: Final = time.monotonic() - started
                blocker.rollback()
            assert unhindered.status_code == 200, unhindered.text
            assert_enforced_within(waited, configured=1.0, slack=7.0)


_INLINE_AUTH: Final = f"""
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    stated = {{"mcp_auth_profiles": {{"{_SERVER}": "Reader"}}}} if api_key.startswith("assigned") else {{}}
    return UserAPIKeyAuth(
        api_key=api_key,
        user_id="reader",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="inline", mcp_servers=["{_SERVER}"], **stated
        ),
    )
"""


_LINKED_AUTH: Final = f"""
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    return UserAPIKeyAuth(
        api_key=api_key,
        user_id="reader",
        object_permission_id=api_key,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id=api_key, mcp_servers=["{_SERVER}"], mcp_auth_profiles={{"{_SERVER}": "Reader"}}
        ),
    )
"""


def test_custom_auth_lists_and_calls_with_the_account_it_states_over_the_saved_one(tmp_path: Path) -> None:
    (tmp_path / "linked_auth.py").write_text(_LINKED_AUTH)
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    general: Final = CONFIGURATION.validate_python(settings["general_settings"])
    config: Final = tmp_path / "config.yaml"
    environment: Final = {"TEST_MACHINE_SECRET": "stub-machine"}
    with mcp_peer(rich=True) as peer, oauth_server() as issuer, gateway_from_environment() as shared:
        machine: Final = {
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_secret": "os.environ/TEST_MACHINE_SECRET",
            "token_url": issuer.issuer + "/token",
        }
        server: Final = {
            **peer.registration(),
            **machine,
            "server_id": _SERVER,
            "alias": "archive",
            "allow_all_keys": True,
            "client_id": "ordinary",
            "additional_auth": [{**machine, "id": name, "client_id": name.lower()} for name in ("Reader", "Writer")],
        }
        with issuer.lock:
            issuer.clients.update(dict.fromkeys(("reader", "writer", "ordinary"), environment["TEST_MACHINE_SECRET"]))
        config.write_text(
            yaml.safe_dump(
                {
                    **settings,
                    "general_settings": {**general, "custom_auth": "linked_auth.authenticate"},
                    "mcp_servers": {"archive": server},
                }
            )
        )
        with owned_proxy(shared, tmp_path, environment, config=config) as gateway:
            for saved in ("Writer", "gone"):
                key = f"{saved}-{uuid4().hex}"
                write_rows(
                    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
                    "VALUES (%s, ARRAY[%s], %s::jsonb)",
                    (key, _SERVER, json.dumps({_SERVER: saved})),
                    database_url=gateway.database_url,
                )
                caller = McpCaller(gateway, key, "server_mcp", alias="archive")
                peer.drain()
                for method, params in (
                    ("tools/list", {}),
                    ("prompts/list", {}),
                    ("resources/list", {}),
                    ("tools/call", {"name": "archive-add", "arguments": {"a": 2, "b": 3}}),
                    ("prompts/get", {"name": "archive-greeting", "arguments": {"name": "a"}}),
                    ("resources/read", {"uri": "status://ready"}),
                ):
                    answered = caller.rpc(method, params)
                    assert answered.status_code == 200 and '"error"' not in answered.text, (method, answered.text)
                    used = {
                        issuer.access_tokens[
                            TypeAdapter(dict[bytes, bytes])
                            .validate_python(request["headers"])[b"authorization"]
                            .decode()
                            .removeprefix("Bearer ")
                        ]["client_id"]
                        for request in peer.drain()
                        if TypeAdapter(dict[str, object]).validate_python(request["body"]).get("method") == method
                    }
                    assert used == {"reader"}, (saved, method, used)


def test_custom_auth_inline_assignment_without_a_permission_id_selects_the_profile(tmp_path: Path) -> None:
    (tmp_path / "inline_auth.py").write_text(_INLINE_AUTH)
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    general: Final = CONFIGURATION.validate_python(settings["general_settings"])
    config: Final = tmp_path / "config.yaml"
    environment: Final = {"TEST_MACHINE_SECRET": "stub-machine"}
    with mcp_peer() as peer, oauth_server() as issuer, gateway_from_environment() as shared:
        server: Final = {
            **peer.registration(),
            "server_id": _SERVER,
            "alias": "archive",
            "allow_all_keys": True,
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_id": "writer-default",
            "client_secret": "os.environ/TEST_MACHINE_SECRET",
            "token_url": issuer.issuer + "/token",
        }
        server["additional_auth"] = [
            {
                "id": "Reader",
                "auth_type": "oauth2",
                "oauth2_flow": "client_credentials",
                "client_id": "reader",
                "client_secret": "os.environ/TEST_MACHINE_SECRET",
                "token_url": issuer.issuer + "/token",
            }
        ]
        with issuer.lock:
            issuer.clients.update(dict.fromkeys(("reader", "writer-default"), environment["TEST_MACHINE_SECRET"]))
        config.write_text(
            yaml.safe_dump(
                {
                    **settings,
                    "general_settings": {**general, "custom_auth": "inline_auth.authenticate"},
                    "mcp_servers": {"archive": server},
                }
            )
        )
        with owned_proxy(shared, tmp_path, environment, config=config) as gateway:
            peer.drain()
            used: Final = []
            for kind in ("assigned", "unassigned"):
                response = call_tool(gateway, f"{kind}-{uuid4().hex}", _SERVER, "archive-add", {"a": 2, "b": 3})
                assert response.status_code == 200, response.text
                (call,) = tool_calls(peer.drain())
                headers = TypeAdapter(dict[bytes, bytes]).validate_python(call["headers"])
                token = headers[b"authorization"].decode().removeprefix("Bearer ")
                with issuer.lock:
                    used.append(issuer.access_tokens[token]["client_id"])
            assert used == ["reader", "writer-default"]
