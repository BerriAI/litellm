import json
from pathlib import Path
from typing import Final
from uuid import uuid4

import yaml
from integration._support.client import gateway_from_environment
from integration._support.database import write_rows
from integration._support.mcp import call_tool, mcp_peer, tool_calls
from integration._support.process import CONFIGURATION, owned_proxy

_SERVER: Final = "archive-stable"
_DEFAULTS: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_CUSTOM_AUTH: Final = f"""
import os

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role="proxy_admin")
    return UserAPIKeyAuth(
        api_key=api_key,
        user_id="reader",
        object_permission_id=api_key,
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id=api_key, mcp_servers=["{_SERVER}"]),
    )
"""


def test_custom_auth_permission_without_a_stored_row_keeps_calling_a_plain_server(tmp_path: Path) -> None:
    absent, unassigned, assigned = (f"caller-{uuid4().hex}" for _ in range(3))
    (tmp_path / "profile_auth.py").write_text(_CUSTOM_AUTH)
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    general: Final = CONFIGURATION.validate_python(settings["general_settings"])
    config: Final = tmp_path / "config.yaml"
    with mcp_peer() as peer, gateway_from_environment() as shared:
        server: Final = {**peer.registration(), "server_id": _SERVER, "alias": "archive"}
        config.write_text(
            yaml.safe_dump(
                {
                    **settings,
                    "general_settings": {**general, "custom_auth": "profile_auth.authenticate"},
                    "mcp_servers": {"archive": server},
                }
            )
        )
        with owned_proxy(shared, tmp_path, {}, config=config) as gateway:
            for link, grants in ((unassigned, {}), (assigned, {_SERVER: "Reader"})):
                write_rows(
                    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
                    "VALUES (%s, ARRAY[%s], %s::jsonb)",
                    (link, _SERVER, json.dumps(grants)),
                    database_url=gateway.database_url,
                )
            served: Final = tuple(
                call_tool(gateway, link, _SERVER, "archive-add", {"a": 2, "b": 3}) for link in (absent, unassigned)
            )
            assert [response.status_code for response in served] == [200, 200], [r.text for r in served]
            assert len(tool_calls(peer.drain())) == 2
            refused: Final = call_tool(gateway, assigned, _SERVER, "archive-add", {"a": 2, "b": 3})
            assert refused.status_code == 500, refused.text
            assert "Reader" in refused.text and "does not exist" in refused.text
            assert not tool_calls(peer.drain())
