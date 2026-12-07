import dataclasses
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import httpx

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.openai_wire import chat_reply
from tests.integration._support.wire import Reply, Request, wire_server

HELD_REPLY_SECONDS: Final = 30
HOLD: Final = "hold this call open"
FAIL: Final = "fail this call"
QUICK: Final = "answer this call"


def _provider(release: threading.Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        body: Final = json.loads(request.body)
        text: Final = body["messages"][0]["content"]
        if text == FAIL:
            assert release.wait(timeout=HELD_REPLY_SECONDS)
            return Reply(status=500, body=json.dumps({"error": {"message": "synthetic provider outage"}}).encode())
        if body.get("stream"):
            return dataclasses.replace(
                chat_reply("chatcmpl-stream", "gpt-4o-mini", "held stream", stream=True), gate_after_first=release
            )
        if text == HOLD:
            assert release.wait(timeout=HELD_REPLY_SECONDS)
        return chat_reply("chatcmpl-user-cap", "gpt-4o-mini", "served", stream=False)

    return respond


def _chat(gateway: Gateway, model: str, key: str, text: str = QUICK) -> httpx.Response:
    return gateway.request(
        "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": text}]}, key=key
    )


def _status(gateway: Gateway, model: str, key: str) -> int:
    return _chat(gateway, model, key).status_code


def test_user_cap_is_shared_by_the_users_keys_and_freed_when_the_held_call_finishes(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        capped_user: Final = scenario.user(max_parallel_requests=1)
        first_key: Final = scenario.key(models=[model], user_id=capped_user)
        second_key: Final = scenario.key(models=[model], user_id=capped_user)
        other_user_key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        held: Final = pool.submit(_chat, gateway, model, first_key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            refused: Final = _chat(gateway, model, second_key)
            assert refused.status_code == 429, refused.text
            assert wire.received.qsize() == 1, "the refused call must not reach the provider"
            other_user: Final = _chat(gateway, model, other_user_key)
            assert other_user.status_code == 200, other_user.text
        finally:
            release.set()
        assert held.result().status_code == 200
        eventually(lambda: _status(gateway, model, second_key), lambda status: status == 200)


def test_key_cap_stricter_than_the_user_cap_still_refuses_on_that_key_only(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        user: Final = scenario.user(max_parallel_requests=2)
        strict_key: Final = scenario.key(models=[model], user_id=user, max_parallel_requests=1)
        loose_key: Final = scenario.key(models=[model], user_id=user)
        held: Final = pool.submit(_chat, gateway, model, strict_key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            refused: Final = _chat(gateway, model, strict_key)
            assert refused.status_code == 429, refused.text
            served: Final = _chat(gateway, model, loose_key)
            assert served.status_code == 200, served.text
        finally:
            release.set()
        assert held.result().status_code == 200


def test_user_without_a_cap_runs_calls_in_parallel(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user())
        held: Final = pool.submit(_chat, gateway, model, key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            served: Final = _chat(gateway, model, key)
            assert served.status_code == 200, served.text
        finally:
            release.set()
        assert held.result().status_code == 200


def test_user_slot_is_held_until_the_provider_fails_the_call(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        failing: Final = pool.submit(_chat, gateway, model, key, FAIL)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            assert _status(gateway, model, key) == 429, "the failing call must hold the user's only slot"
        finally:
            release.set()
        assert failing.result().status_code == 500
        eventually(lambda: _status(gateway, model, key), lambda status: status == 200)


def test_user_slot_is_freed_after_the_client_drops_a_stream(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        try:
            with gateway.client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": HOLD}], "stream": True},
                headers={"Authorization": f"Bearer {key}"},
            ) as stream:
                assert stream.status_code == 200
                lines: Final = stream.iter_lines()
                assert next(lines).startswith("data: ")
                assert _status(gateway, model, key) == 429, "the open stream must hold the user's only slot"
            eventually(lambda: _status(gateway, model, key), lambda status: status == 200, seconds=30)
        finally:
            release.set()
