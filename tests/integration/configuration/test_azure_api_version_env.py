import json
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_OPERATOR_API_VERSION: Final = "2025-04-01-preview"
_UPDATED_API_VERSION: Final = "2024-10-21"
_CHAT_COMPLETION: Final = json.dumps(
    {
        "id": "chatcmpl-integration",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-chat",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
).encode()


def _write_config(directory: Path, upstream_url: str) -> Path:
    azure_params: Final = {"model": "azure/gpt-chat", "api_base": upstream_url, "api_key": "synthetic-azure-key"}
    config: Final = directory / "azure_api_version_env.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": "azure-chat",
                        "litellm_params": {**azure_params, "api_version": "os.environ/AZURE_API_VERSION"},
                    },
                    {"model_name": "azure-chat-envfallback", "litellm_params": azure_params},
                ],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "store_model_in_db": True,
                },
            }
        )
    )
    return config


def _chat_api_versions(requests: tuple[Request, ...]) -> tuple[str, ...]:
    return tuple(
        parse_qs(urlsplit(request.target).query).get("api-version", [""])[0]
        for request in requests
        if "/chat/completions" in request.target
    )


def _chat_outcome(candidate: Gateway, wire: Wire, model: str) -> tuple[int, tuple[str, ...]]:
    response: Final = candidate.request(
        "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "version"}]}
    )
    return response.status_code, _chat_api_versions(wire.drain())


@pytest.mark.timeout(240)
def test_an_azure_config_model_reading_azure_api_version_follows_the_operators_value_across_db_syncs(
    gateway: Gateway, tmp_path: Path
) -> None:
    with wire_server(lambda _request: Reply(body=_CHAT_COMPLETION)) as wire:
        config: Final = _write_config(tmp_path, wire.url)
        with owned_proxy(
            gateway,
            tmp_path,
            {"STORE_MODEL_IN_DB": "True", "AZURE_API_VERSION": _OPERATOR_API_VERSION},
            config=config,
            state=OwnedState.PRIVATE,
        ) as candidate:
            served: Final = candidate.get("/v1/models")["data"]
            assert isinstance(served, list)
            assert {"azure-chat", "azure-chat-envfallback"} <= {
                str(entry.get("id")) for entry in served if isinstance(entry, dict)
            }, served
            for model in ("azure-chat", "azure-chat-envfallback"):
                candidate.chat(model)
            assert _chat_api_versions(wire.drain()) == (_OPERATOR_API_VERSION, _OPERATOR_API_VERSION)

            candidate.post("/config/update", {"environment_variables": {"AZURE_API_VERSION": _UPDATED_API_VERSION}})
            eventually(
                lambda: _chat_outcome(candidate, wire, "azure-chat"),
                lambda outcome: outcome == (200, (_UPDATED_API_VERSION,)),
                seconds=75,
            )
