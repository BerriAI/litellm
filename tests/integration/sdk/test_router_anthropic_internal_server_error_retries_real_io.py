from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from integration._support.anthropic_sse import error_body
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm import Router
from litellm.types.router import RetryPolicy

_MODEL: Final = "claude-scripted-9"
_GROUP: Final = "claude"
_API_KEY: Final = "synthetic-anthropic-overloaded-key"
_PROMPT: Final = "draft the summary while the provider is overloaded"
_RETRIES: Final = 4
# A second healthy deployment takes each retry at once, so the test waits out no backoff.
_DEPLOYMENTS: Final = ("east", "west")
_TARGETS: Final = tuple(f"/{name}/v1/messages" for name in _DEPLOYMENTS)
_OVERLOADED: Final = Reply(status=529, body=error_body(529, "Overloaded"))
_API_ERROR: Final = Reply(status=500, body=error_body(500, "Internal server error"))
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])

pytestmark: Final = pytest.mark.timeout(120)


def _every_request(reply: Reply) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        assert (request.method, request.target in _TARGETS) == ("POST", True), (request.method, request.target)
        body: Final = _JSON_OBJECT.validate_json(request.body)
        assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": _PROMPT}]}], body
        return reply

    return respond


def _router(wire: Wire) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _GROUP,
                "litellm_params": {
                    "model": f"anthropic/{_MODEL}",
                    "api_base": f"{wire.url}/{name}",
                    "api_key": _API_KEY,
                },
            }
            for name in _DEPLOYMENTS
        ],
        retry_policy=RetryPolicy(InternalServerErrorRetries=_RETRIES),
        retry_after=0,
        disable_cooldowns=True,
    )


def _complete(router: Router, stream: bool) -> object:
    response: Final = router.completion(
        model=_GROUP, messages=[{"role": "user", "content": _PROMPT}], stream=stream, max_tokens=64
    )
    return tuple(response) if stream else response


@pytest.mark.parametrize("stream", (False, True), ids=("plain", "streamed"))
@pytest.mark.parametrize("answer", (_OVERLOADED, _API_ERROR), ids=("529-overloaded", "500-api-error"))
def test_sync_router_retries_an_anthropic_server_error_as_its_retry_policy_allows(answer: Reply, stream: bool) -> None:
    with wire_server(_every_request(answer)) as wire:
        with pytest.raises(litellm.InternalServerError):
            _complete(_router(wire), stream)
        sent: Final = len(wire.drain())
    assert sent == 1 + _RETRIES, (
        f"InternalServerErrorRetries={_RETRIES} allows {1 + _RETRIES} requests, but the Router sent {sent}. "
        "The Router has no num_retries, so 3 requests means it used its default of 2 retries in place of the policy"
    )
