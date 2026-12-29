import json
import os
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
import yaml
from pydantic import JsonValue, TypeAdapter

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import LITELLM_SESSION_TOKEN_PREFIX
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token
from tests.integration._support.client import Gateway, string_value
from tests.integration._support.database import scratch_database
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_REMOVED: Final = ("DATABASE_URL_READ_REPLICA",)


def _reply(request: Request) -> Reply:
    if request.method != "POST" or not request.body:
        return Reply(body=b'{"object":"list","data":[]}')
    model: Final = string_value(_JSON_OBJECT.validate_json(request.body)["model"])
    return Reply(
        body=json.dumps(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "scripted"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }
        ).encode()
    )


def _config(
    directory: Path,
    wire: Wire,
    models: tuple[str, ...],
    general: Mapping[str, JsonValue],
    settings: Mapping[str, JsonValue] = MappingProxyType({}),
) -> Path:
    path: Final = directory / f"disable-master-key-{uuid.uuid4().hex}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_list": [
                    {
                        "model_name": name,
                        "litellm_params": {
                            "model": "openai/scripted",
                            "api_key": "integration-provider-key",
                            "api_base": f"{wire.url}/v1",
                        },
                    }
                    for name in models
                ],
                "general_settings": {"store_model_in_db": False, **general},
                "litellm_settings": {"cache": False, **settings},
                "router_settings": {"num_retries": 0},
            }
        )
    )
    return path


_MARKER: Final = {"openai": 0.05}


def _drop_the_flag_and_mark(served: Path) -> None:
    loaded: Final = _JSON_OBJECT.validate_python(yaml.safe_load(served.read_text()))
    general: Final = _JSON_OBJECT.validate_python(loaded["general_settings"])
    settings: Final = _JSON_OBJECT.validate_python(loaded.get("litellm_settings") or {})
    served.write_text(
        yaml.safe_dump(
            {
                **loaded,
                "general_settings": {key: value for key, value in general.items() if key != "disable_master_key"},
                "litellm_settings": {**settings, "cost_discount_config": _MARKER},
            }
        )
    )


def _login_token_for_an_unknown_admin() -> str:
    expires: Final = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    claims: Final = UserAPIKeyAuth(
        token="ui-token",
        expires=expires + "+00:00",
        user_id=f"integration-unknown-{uuid.uuid4().hex}",
        team_id="litellm-dashboard",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    return encrypt_bearer_token(claims.model_dump_json(exclude_none=True), prefix=LITELLM_SESSION_TOKEN_PREFIX)


def _chat(proxy: Gateway, key: str, model: str) -> int:
    body: Final[dict[str, JsonValue]] = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    return proxy.request("POST", "/v1/chat/completions", body, key=key).status_code


@dataclass(frozen=True, slots=True)
class _Setup:
    database_url: str
    wire: Wire
    allowed: str
    other: str
    master_key: str
    admin_key: str
    user_key: str


def _observe(proxy: Gateway, setup: _Setup) -> dict[str, int]:
    unknown: Final = f"sk-{uuid.uuid4().hex}"
    return {
        "chat by a user key": _chat(proxy, setup.user_key, setup.allowed),
        "chat by a user key on a model it lacks": _chat(proxy, setup.user_key, setup.other),
        "chat by an admin key": _chat(proxy, setup.admin_key, setup.allowed),
        "key generate by an admin key": proxy.request(
            "POST", "/key/generate", {"models": [setup.allowed]}, key=setup.admin_key
        ).status_code,
        "user new by a user key": proxy.request(
            "POST", "/user/new", {"user_role": "proxy_admin"}, key=setup.user_key
        ).status_code,
        "spend logs by a user key": proxy.request("GET", "/spend/logs", key=setup.user_key).status_code,
        "chat by an unknown key": _chat(proxy, unknown, setup.allowed),
        "key generate by an unknown key": proxy.request("POST", "/key/generate", {}, key=unknown).status_code,
        "user new by an unknown key": proxy.request("POST", "/user/new", {}, key=unknown).status_code,
        "spend logs by an unknown key": proxy.request("GET", "/spend/logs", key=unknown).status_code,
        "models with no credential": proxy.client.get("/v1/models").status_code,
    }


@pytest.fixture(scope="module")
def setup(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[_Setup, dict[str, int]]]:
    directory: Final = tmp_path_factory.mktemp("disable-master-key")
    allowed: Final = f"integration-allowed-{uuid.uuid4().hex}"
    other: Final = f"integration-other-{uuid.uuid4().hex}"
    with scratch_database() as database_url, wire_server(_reply) as wire:
        config: Final = _config(directory, wire, (allowed, other), {"master_key": "os.environ/LITELLM_MASTER_KEY"})
        with owned_proxy(
            session_gateway, directory, {"DATABASE_URL": database_url}, config=config, remove_environment=_REMOVED
        ) as first:
            admin_key: Final = string_value(first.post("/user/new", {"user_role": "proxy_admin"})["key"])
            user_id: Final = string_value(first.post("/user/new", {"user_role": "internal_user"})["user_id"])
            user_key: Final = string_value(
                first.post("/key/generate", {"user_id": user_id, "models": [allowed]})["key"]
            )
            value: Final = _Setup(database_url, wire, allowed, other, session_gateway.key, admin_key, user_key)
            yield value, _observe(first, value)


@pytest.mark.parametrize("environment", ("removed", "still set"))
def test_disabled_master_key_boots_and_authorizes_like_a_proxy_with_one(
    gateway: Gateway,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: tuple[_Setup, dict[str, int]],
    environment: str,
) -> None:
    prepared, with_master_key = setup
    assert with_master_key["chat by a user key"] == 200
    assert with_master_key["chat by an unknown key"] == 401
    config: Final = _config(
        tmp_path,
        prepared.wire,
        (prepared.allowed, prepared.other),
        {"disable_master_key": True},
        {"default_internal_user_params": {"teams": [{"team_id": uuid.uuid4().hex, "max_budget_in_team": 10}]}},
    )
    removed: Final = (*_REMOVED, *(("LITELLM_MASTER_KEY",) if environment == "removed" else ()))

    with owned_proxy(
        gateway, tmp_path, {"DATABASE_URL": prepared.database_url}, config=config, remove_environment=removed
    ) as candidate:
        observed: Final = _observe(candidate, prepared)
        master_key_chat: Final = _chat(candidate, prepared.master_key, prepared.allowed)
        master_key_generate: Final = candidate.request("POST", "/key/generate", {}, key=prepared.master_key).status_code
        minted: Final = candidate.post("/key/generate", {"models": [prepared.allowed]}, key=prepared.admin_key)
        minted_chat: Final = _chat(candidate, string_value(minted["key"]), prepared.allowed)
        monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
        monkeypatch.setattr(proxy_server, "master_key", prepared.master_key)
        login_token_generate: Final = candidate.request(
            "POST", "/key/generate", {}, key=_login_token_for_an_unknown_admin()
        ).status_code
        for served in tmp_path.glob("*.yaml"):
            _drop_the_flag_and_mark(served)
        reloaded: Final = candidate.request("GET", "/config/cost_discount_config", key=prepared.admin_key)
        unknown_after_reload: Final = _chat(candidate, f"sk-{uuid.uuid4().hex}", prepared.allowed)

    assert observed == with_master_key
    assert (master_key_chat, master_key_generate) == (401, 401)
    assert minted_chat == 200
    assert login_token_generate == 401
    assert (reloaded.status_code, _JSON_OBJECT.validate_json(reloaded.content), unknown_after_reload) == (
        200,
        {"values": _MARKER},
        401,
    )
