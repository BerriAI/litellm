from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain, product
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, TypeVar

import httpx
import pytest
from integration._support.anthropic_sse import CONTENT_BLOCK_START, sse, text_delta
from integration._support.client import JSON_OBJECT, eventually, gateway_from_environment
from integration._support.openai_wire import openai_error
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.responses_stream import created, delta, frame, response_object
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import owned_config
from integration.routing.test_payment_required_mapping import (
    ANTHROPIC_MODEL,
    OPENAI_MODEL,
    is_model_info_probe,
    model_list_reply,
    provider_calls,
)
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

T = TypeVar("T")
Surface = Literal["chat", "messages", "bridged_responses", "native_responses"]

LIMIT: Final = 10_000
WEIGHT: Final = 10
LARGE_CAP: Final = 5_000

CACHE_READ: Final = 1_000
CACHE_WRITE: Final = 30
UNCACHED_INPUT: Final = 20
OUTPUT: Final = 40
WEIGHTED_USAGE: Final = 20 + 30 + 10 * 40

ANTHROPIC_INPUT_USAGE: Final = MappingProxyType(
    {
        "input_tokens": UNCACHED_INPUT,
        "cache_creation_input_tokens": CACHE_WRITE,
        "cache_read_input_tokens": CACHE_READ,
    }
)
OPENAI_USAGE: Final = MappingProxyType(
    {
        "input_tokens": UNCACHED_INPUT + CACHE_WRITE + CACHE_READ,
        "input_tokens_details": {"cached_tokens": CACHE_READ},
        "output_tokens": OUTPUT,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": UNCACHED_INPUT + CACHE_WRITE + CACHE_READ + OUTPUT,
    }
)

SERVED_BY: Final = "x-litellm-model-id"
HELD: Final = "hold this stream open"
FAILING: Final = "fail this request"
PLAIN: Final = "answer this request"

SURFACES: Final[tuple[Surface, ...]] = ("chat", "messages", "bridged_responses", "native_responses")
PATHS: Final[Mapping[Surface, str]] = MappingProxyType(
    {
        "chat": "/v1/chat/completions",
        "messages": "/v1/messages",
        "bridged_responses": "/v1/responses",
        "native_responses": "/v1/responses",
    }
)
SETTLE_CASES: Final = tuple(product(SURFACES, (False, True)))
ATTEMPTS: Final = ("first", "retry")
CONTROL_GROUP: Final = "control-without-a-weighted-budget"
MIXED_GROUP: Final = "one-weighted-budget-of-two-deployments"
PAIR_CASES: Final = ("one-full", "both-full")
CAPPED_CASE: Final = "capped-deployment"
DEPLOYMENT_CAP: Final = 4_000


def _settle_case(surface: Surface, stream: bool) -> str:
    return f"settle-{surface}-{'stream' if stream else 'whole'}"


CLAUDE_CASES: Final = (
    "reservation",
    "headers",
    "failure",
    *(_settle_case(surface, stream) for surface, stream in SETTLE_CASES if surface != "native_responses"),
)
OPENAI_CASES: Final = tuple(_settle_case("native_responses", stream) for stream in (False, True))


@dataclass(frozen=True, slots=True)
class Rig:
    owned: OwnedProxy
    upstream: Wire
    release: threading.Event


def _anthropic_reply(stream: bool, gate: threading.Event | None) -> Reply:
    message: Final[Mapping[str, JsonValue]] = {
        "id": "msg_weighted",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
    }
    if not stream:
        return Reply(
            body=json.dumps(
                {
                    **message,
                    "content": [{"type": "text", "text": "weighted"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {**ANTHROPIC_INPUT_USAGE, "output_tokens": OUTPUT},
                }
            ).encode()
        )
    started: Final = sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                **message,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {**ANTHROPIC_INPUT_USAGE, "output_tokens": 1},
            },
        },
    )
    finished: Final = (
        sse("content_block_stop", {"type": "content_block_stop", "index": 0})
        + sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": OUTPUT},
            },
        )
        + sse("message_stop", {"type": "message_stop"})
    )
    return Reply(
        content_type="text/event-stream",
        chunks=(started + CONTENT_BLOCK_START + text_delta("weighted"), finished),
        gate_after_first=gate,
    )


def _native_responses_reply(stream: bool) -> Reply:
    identity: Final = "resp_weighted"
    completed: Final = response_object(
        identity,
        "completed",
        output=[
            {
                "id": f"msg_{identity}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "weighted", "annotations": []}],
            }
        ],
        usage=dict(OPENAI_USAGE),
    )
    if not stream:
        return Reply(body=json.dumps(completed).encode())
    return Reply(
        content_type="text/event-stream",
        chunks=(
            frame(created(identity)),
            frame(delta(identity, "weighted")),
            frame({"type": "response.completed", "sequence_number": 9, "response": completed}),
        ),
    )


def _reply_for(release: threading.Event) -> Callable[[Request], Reply]:
    def reply(request: Request) -> Reply:
        if is_model_info_probe(request):
            return model_list_reply()
        body: Final = JSON_OBJECT.validate_json(request.body)
        if FAILING.encode() in request.body:
            return openai_error(500)
        stream: Final = body.get("stream") is True
        if request.target.endswith("/responses"):
            return _native_responses_reply(stream)
        return _anthropic_reply(stream, release if HELD.encode() in request.body else None)

    return reply


def _deployment(
    group: str, params: Mapping[str, JsonValue], budget: Mapping[str, JsonValue], *, order: int | None = None
) -> JsonValue:
    if order is None:
        return {"model_name": group, "litellm_params": {**params, **budget}, "model_info": {"id": group}}
    return {
        "model_name": group,
        "litellm_params": {**params, **budget, "order": order},
        "model_info": {"id": f"{group}-{order}"},
    }


def _config(directory: Path, upstream: Wire) -> Path:
    claude: Final = {"model": ANTHROPIC_MODEL, "api_base": upstream.url, "api_key": "synthetic-provider-key"}
    openai: Final = {"model": OPENAI_MODEL, "api_base": upstream.url + "/v1", "api_key": "synthetic-provider-key"}
    budget: Final = {"weighted_tpm": LIMIT, "output_token_weight": WEIGHT}
    claude_groups: Final = (f"{case}-{attempt}" for case, attempt in product(CLAUDE_CASES, ATTEMPTS))
    openai_groups: Final = (f"{case}-{attempt}" for case, attempt in product(OPENAI_CASES, ATTEMPTS))
    return owned_config(
        directory,
        tuple(
            chain(
                (_deployment(group, claude, budget) for group in claude_groups),
                (_deployment(group, openai, budget) for group in openai_groups),
                (_deployment(f"forwarded-{name}", claude, budget) for name in SURFACES[:-1]),
                (_deployment(f"forwarded-{SURFACES[-1]}", openai, budget),),
                (_deployment(CONTROL_GROUP, claude, {}),),
                (
                    _deployment(f"{case}-{attempt}", claude, budget, order=order)
                    for case, attempt, order in product(PAIR_CASES, ATTEMPTS, (1, 2))
                ),
                (
                    _deployment(f"{CAPPED_CASE}-{attempt}", claude, {**budget, "max_tokens": DEPLOYMENT_CAP})
                    for attempt in ATTEMPTS
                ),
                (_deployment(MIXED_GROUP, claude, limits, order=order) for order, limits in ((1, budget), (2, {}))),
            )
        ),
        litellm_settings={"cache": False},
        router_settings={
            "optional_pre_call_checks": ["enforce_model_rate_limits"],
            "num_retries": 0,
            "disable_cooldowns": True,
        },
    )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("weighted-tpm")
    release: Final = threading.Event()
    with (
        gateway_from_environment() as gateway,
        wire_server(_reply_for(release)) as upstream,
        owned_proxy_process(gateway, directory, {}, config=_config(directory, upstream)) as owned,
    ):
        yield Rig(owned, upstream, release)


def _body(surface: Surface, group: str, text: str, max_tokens: int | None, stream: bool) -> dict[str, JsonValue]:
    common: Final[Mapping[str, JsonValue]] = {"model": group, "stream": stream}
    if surface in ("bridged_responses", "native_responses"):
        return {**common, "input": text, **({} if max_tokens is None else {"max_output_tokens": max_tokens})}
    return {
        **common,
        "messages": [{"role": "user", "content": text}],
        **({} if max_tokens is None else {"max_tokens": max_tokens}),
    }


def _send(
    rig: Rig, surface: Surface, group: str, text: str, max_tokens: int, *, stream: bool = False
) -> httpx.Response:
    return rig.owned.gateway.request("POST", PATHS[surface], _body(surface, group, text, max_tokens, stream))


def _served_by(response: httpx.Response) -> str:
    """The deployment that answered, or the refusal, whose headers name a deployment that did not."""
    return response.headers[SERVED_BY] if response.status_code == 200 else f"refused with {response.status_code}"


def _reported_usage(refused: httpx.Response) -> int:
    assert refused.status_code == 429, f"a request over the weighted budget was served: {refused.text}"
    reported: Final = re.search(r"current usage=(\d+)", refused.text)
    assert reported is not None, refused.text
    return int(reported.group(1))


def _probe_surface(group: str) -> Surface:
    return "native_responses" if "native_responses" in group else "chat"


def _estimated_input(rig: Rig, group: str, text: str = PLAIN) -> int:
    """The input estimate of `text`, read from a refusal no budget could admit, which leaves the counter alone."""
    return _reported_usage(_send(rig, _probe_surface(group), group, text, LIMIT)) - LIMIT


def _counted(rig: Rig, group: str, estimate: int) -> int:
    """What the budget holds, read from the refusal of a request that alone fills the whole budget."""
    filling: Final = _send(rig, _probe_surface(group), group, PLAIN, LIMIT - estimate)
    return 0 if filling.status_code == 200 else _reported_usage(filling) - LIMIT


def _utc_minute() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M")


def _in_one_minute(case: str, observe: Callable[[str], T]) -> T:
    """`observe` on a group of its own, repeated once on a fresh group when the budget's minute turned under it."""
    started: Final = _utc_minute()
    observed: Final = observe(f"{case}-{ATTEMPTS[0]}")
    return observed if _utc_minute() == started else observe(f"{case}-{ATTEMPTS[1]}")


@contextmanager
def _held_stream(rig: Rig, group: str, max_tokens: int | None) -> Iterator[httpx.Headers]:
    rig.release.clear()
    gateway: Final = rig.owned.gateway
    try:
        with gateway.client.stream(
            "POST",
            PATHS["chat"],
            json=_body("chat", group, HELD, max_tokens, True),
            headers={"Authorization": f"Bearer {gateway.key}"},
        ) as held:
            assert held.status_code == 200, held.read().decode()
            yield held.headers
            rig.release.set()
            held.read()
    finally:
        rig.release.set()


def test_an_open_request_holds_its_input_estimate_and_max_tokens_unweighted(rig: Rig) -> None:
    def observe(group: str) -> tuple[int, int]:
        held_estimate: Final = _estimated_input(rig, group, HELD)
        room: Final = LIMIT - (held_estimate + 400) - _estimated_input(rig, group)
        with _held_stream(rig, group, 400):
            over: Final = _send(rig, "chat", group, PLAIN, room + 1)
            fits: Final = _send(rig, "chat", group, PLAIN, room)
        return over.status_code, fits.status_code

    assert _in_one_minute("reservation", observe) == (429, 200)


def test_an_open_request_without_a_cap_holds_the_deployment_max_tokens_the_provider_is_sent(rig: Rig) -> None:
    def observe(group: str) -> tuple[int, tuple[JsonValue, ...]]:
        estimate: Final = _estimated_input(rig, group)
        held_estimate: Final = _estimated_input(rig, group, HELD)
        rig.upstream.drain()
        with _held_stream(rig, group, None):
            held_output: Final = _counted(rig, group, estimate) - held_estimate
        sent: Final = (JSON_OBJECT.validate_json(request.body) for request in provider_calls(rig.upstream))
        return held_output, tuple(body.get("max_tokens") for body in sent)

    assert _in_one_minute(CAPPED_CASE, observe) == (DEPLOYMENT_CAP, (DEPLOYMENT_CAP,))


@pytest.mark.parametrize(("surface", "stream"), SETTLE_CASES)
def test_a_finished_request_counts_uncached_input_cache_writes_and_weighted_output(
    rig: Rig, surface: Surface, stream: bool
) -> None:
    def observe(group: str) -> int:
        estimate: Final = _estimated_input(rig, group)
        answered: Final = _send(rig, surface, group, PLAIN, LARGE_CAP, stream=stream)
        assert answered.status_code == 200, answered.text
        return eventually(lambda: _counted(rig, group, estimate), lambda counted: counted < LARGE_CAP)

    assert _in_one_minute(_settle_case(surface, stream), observe) == WEIGHTED_USAGE


def test_response_headers_report_the_weighted_budget(rig: Rig) -> None:
    def observe(group: str) -> tuple[str | None, int]:
        first: Final = _send(rig, "chat", group, PLAIN, LARGE_CAP)
        assert first.headers.get("x-ratelimit-limit-weighted-tokens") == str(LIMIT), dict(first.headers)
        estimate: Final = _estimated_input(rig, group)
        eventually(lambda: _counted(rig, group, estimate), lambda counted: counted < LARGE_CAP)
        held_estimate: Final = _estimated_input(rig, group, HELD)
        with _held_stream(rig, group, 400) as headers:
            assert 1 <= int(headers["x-ratelimit-reset-weighted-tokens"]) <= 60
            return headers.get("x-ratelimit-remaining-weighted-tokens"), held_estimate

    remaining, held_estimate = _in_one_minute("headers", observe)
    assert remaining == str(LIMIT - WEIGHTED_USAGE - (held_estimate + 400))


def test_a_failed_request_gives_its_reservation_back(rig: Rig) -> None:
    def observe(group: str) -> tuple[int, int]:
        estimate: Final = _estimated_input(rig, group)
        failed: Final = _send(rig, "chat", group, FAILING, LARGE_CAP)
        nearly_all: Final = eventually(
            lambda: _send(rig, "chat", group, PLAIN, LIMIT - estimate).status_code,
            lambda status: status == 200,
            return_last_on_timeout=True,
        )
        return failed.status_code, nearly_all

    assert _in_one_minute("failure", observe) == (500, 200)


def test_a_full_deployment_is_skipped_for_the_next_one_and_keeps_no_reservation(rig: Rig) -> None:
    def observe(group: str) -> tuple[str, str, str]:
        estimate: Final = _estimated_input(rig, group)
        with _held_stream(rig, group, LIMIT - _estimated_input(rig, group, HELD)) as held:
            skipped: Final = _send(rig, "chat", group, PLAIN, 400)
        all_that_is_left: Final = eventually(
            lambda: _served_by(_send(rig, "chat", group, PLAIN, LIMIT - WEIGHTED_USAGE - estimate)),
            lambda served_by: served_by == f"{group}-1",
            return_last_on_timeout=True,
        )
        return (
            held[SERVED_BY].removeprefix(group),
            _served_by(skipped).removeprefix(group),
            all_that_is_left.removeprefix(group),
        )

    assert _in_one_minute("one-full", observe) == ("-1", "-2", "-1")


def test_a_group_whose_deployments_are_all_full_answers_429(rig: Rig) -> None:
    def observe(group: str) -> tuple[str, str, int]:
        filling: Final = LIMIT - _estimated_input(rig, group, HELD)
        with _held_stream(rig, group, filling) as first, _held_stream(rig, group, filling) as second:
            refused: Final = _send(rig, "chat", group, PLAIN, 1)
            return first[SERVED_BY].removeprefix(group), second[SERVED_BY].removeprefix(group), refused.status_code

    assert _in_one_minute("both-full", observe) == ("-1", "-2", 429)


def test_a_group_with_one_weighted_deployment_reports_that_deployments_limit(rig: Rig) -> None:
    answered: Final = _send(rig, "chat", MIXED_GROUP, PLAIN, 16)

    assert answered.status_code == 200, answered.text
    assert answered.headers.get("x-ratelimit-limit-weighted-tokens") == str(LIMIT), dict(answered.headers)


@pytest.mark.parametrize("surface", SURFACES)
def test_the_provider_never_receives_the_budget_settings(rig: Rig, surface: Surface) -> None:
    rig.upstream.drain()

    answered: Final = _send(rig, surface, f"forwarded-{surface}", PLAIN, 16)

    assert answered.status_code == 200, answered.text
    forwarded: Final = tuple(
        JSON_OBJECT.validate_json(request.body) for request in rig.upstream.drain() if not is_model_info_probe(request)
    )
    assert len(forwarded) == 1
    assert {"weighted_tpm", "output_token_weight"} & forwarded[0].keys() == set()


def test_a_deployment_without_the_setting_has_no_weighted_budget(rig: Rig) -> None:
    answers: Final = tuple(_send(rig, "chat", CONTROL_GROUP, PLAIN, 2 * LIMIT) for _ in range(2))

    assert [answer.status_code for answer in answers] == [200, 200], [answer.text for answer in answers]
    assert not any("weighted" in name for answer in answers for name in answer.headers)
