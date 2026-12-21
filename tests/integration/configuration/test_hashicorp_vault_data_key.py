"""``HCP_VAULT_DATA_KEY`` names the field litellm reads and writes in a HashiCorp Vault secret, instead of ``key``."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import yaml
from integration._support.client import JSON_OBJECT, eventually, gateway_from_environment
from integration._support.openai_wire import chat_reply, openai_error
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_VAULT_TOKEN: Final = "integration-vault-token"
_KV: Final = "/v1/secret/data"
_SECRET: Final = "VAULT_DATA_KEY_PROVIDER_KEY"
_MODEL: Final = "vault-data-key-model"


@dataclass(frozen=True, slots=True)
class _Doubles:
    provider_key: str = field(default_factory=lambda: f"provider-key-{uuid.uuid4().hex}")
    sent: dict[str, str] = field(default_factory=dict)
    secrets: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.secrets[f"{_KV}/{_SECRET}"] = {"api_key": self.provider_key, "owner": "platform-team"}

    def vault(self, request: Request) -> Reply:
        if request.headers.get("x-vault-token") != _VAULT_TOKEN:
            return Reply(status=403, body=b'{"errors": ["permission denied"]}')
        if request.method == "POST":
            self.secrets[request.target] = JSON_OBJECT.validate_json(request.body)["data"]
            return Reply(body=b'{"data": {"version": 1}}')
        if request.method == "DELETE":
            self.secrets.pop(request.target, None)
            return Reply(status=204)
        if request.target not in self.secrets:
            return Reply(status=404, body=b'{"errors": []}')
        data: Final = {"data": self.secrets[request.target], "metadata": {"version": 1}}
        return Reply(body=json.dumps({"data": data}).encode())

    def provider(self, request: Request) -> Reply:
        bearer: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
        self.sent[request.body.decode(errors="replace").partition("marker-")[2][:32]] = bearer
        if bearer != self.provider_key:
            return openai_error(401)
        return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "served", stream=False)


def test_vault_reads_and_writes_use_the_field_hcp_vault_data_key_names(tmp_path: Path) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: HashiCorp Vault is an enterprise feature"
    doubles: Final = _Doubles()
    configuration: Final = tmp_path / "vault_data_key.yaml"
    with (
        gateway_from_environment() as gateway,
        wire_server(doubles.vault) as vault,
        wire_server(doubles.provider) as provider,
    ):
        configuration.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": _MODEL,
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": f"{provider.url}/v1",
                                "api_key": f"os.environ/{_SECRET}",
                            },
                        }
                    ],
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "key_management_system": "hashicorp_vault",
                        "key_management_settings": {
                            "access_mode": "read_and_write",
                            "hosted_keys": [_SECRET],
                            "store_virtual_keys": True,
                        },
                    },
                    "router_settings": {"num_retries": 0},
                }
            )
        )
        with owned_proxy_process(
            gateway,
            tmp_path,
            {"HCP_VAULT_ADDR": vault.url, "HCP_VAULT_TOKEN": _VAULT_TOKEN, "HCP_VAULT_DATA_KEY": "api_key"},
            config=configuration,
            workers=2,
        ) as owned:
            marker: Final = uuid.uuid4().hex
            chat: Final = owned.gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": _MODEL, "messages": [{"role": "user", "content": f"marker-{marker}"}]},
            )
            alias: Final = f"vault-data-key-{uuid.uuid4().hex}"
            path: Final = f"{_KV}/litellm/{alias}"
            generated: Final = owned.gateway.request("POST", "/key/generate", {"key_alias": alias})
            assert generated.status_code == 200, generated.text
            key: Final = JSON_OBJECT.validate_json(generated.content)
            stored: Final = eventually(lambda: doubles.secrets.get(path), lambda value: value is not None)
            rotated: Final = owned.gateway.request(
                "POST", f"/key/{key['token']}/regenerate", {"key_alias": f"{alias}-rotated"}
            )
            assert rotated.status_code == 200, rotated.text
            eventually(lambda: path in doubles.secrets, lambda present: not present)

    assert (chat.status_code, doubles.sent.get(marker)) == (200, doubles.provider_key), chat.text
    assert stored == {"api_key": key["key"]}
    assert doubles.secrets[f"{path}-rotated"] == {
        "api_key": JSON_OBJECT.validate_json(rotated.content)["key"],
        "description": f"Rotated from litellm/{alias}",
    }
