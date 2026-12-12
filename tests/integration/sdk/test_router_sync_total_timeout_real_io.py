from __future__ import annotations

from typing import Final

import pytest
from integration._support.openai_wire import openai_error, posted_targets
from integration._support.wire import Reply, Request, wire_server

import litellm
from litellm import Router
from litellm.types.router import DeploymentTypedDict

_MODEL: Final = "gpt-6.2-sol"
_MIN_BACKOFF_SECONDS: Final = 1
_TOTAL_TIMEOUT_SECONDS: Final = 0.9
_EVERY_ATTEMPT: Final = ("/primary/chat/completions",) * 2 + ("/backup/chat/completions",) * 2


def _overloaded(_request: Request) -> Reply:
    return openai_error(500)


def _deployment(group: str, api_base: str) -> DeploymentTypedDict:
    return DeploymentTypedDict(
        model_name=group,
        litellm_params={
            "model": f"openai/{_MODEL}",
            "api_base": f"{api_base}/{group}",
            "api_key": "<API_KEY>",
            "max_retries": 0,
        },
        model_info={"id": f"{group}-deployment"},
    )


def _router(api_base: str) -> Router:
    return Router(
        model_list=[_deployment("primary", api_base), _deployment("backup", api_base)],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=1,
        retry_after=_MIN_BACKOFF_SECONDS,
        disable_cooldowns=True,
    )


def test_sync_completion_sends_no_request_after_its_total_timeout() -> None:
    pytest.skip("BUG: sync Router.completion ignores total_timeout and keeps retrying and falling back after it passes")
    with wire_server(_overloaded) as wire:
        with pytest.raises(litellm.InternalServerError, match="scripted 500"):
            _router(wire.url).completion(
                model="primary",
                messages=[{"role": "user", "content": "total timeout"}],
                total_timeout=_TOTAL_TIMEOUT_SECONDS,
            )
        targets: Final = posted_targets(wire)

    assert targets == ("/primary/chat/completions",), (
        f"a {_TOTAL_TIMEOUT_SECONDS}s total_timeout has no room for a {_MIN_BACKOFF_SECONDS}s backoff, got {targets}"
    )


def test_sync_completion_without_total_timeout_spends_every_retry_and_fallback() -> None:
    with wire_server(_overloaded) as wire:
        with pytest.raises(litellm.InternalServerError, match="scripted 500"):
            _router(wire.url).completion(model="primary", messages=[{"role": "user", "content": "no total timeout"}])
        targets: Final = posted_targets(wire)

    assert targets == _EVERY_ATTEMPT, targets
