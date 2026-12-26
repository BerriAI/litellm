"""A risky call waits for the person it is for, and their yes covers that one request once."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import httpx
import pytest

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.services.approval_endpoints import router
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.conftest import platform_key
from tests.unit.proxy.agent_sessions.running_proxy import SESSION_ID, TOKEN, Proxy, refusal
from tests.unit.proxy.services.stand_in_api import EVERYTHING, Api, send

PLATFORM: Final = platform_key()
REFUND: Final = {"path": "/apis/stripe/v1/refunds?expand=1", "body": b'{"charge": "ch_1"}'}


@pytest.fixture(autouse=True)
def risky_refunds(proxy: Proxy, api: Api) -> None:
    proxy.app.include_router(router)
    ask_first: Final = {"methods": ["POST"], "paths": ["/v1/refunds", "/v1/payouts/*"], "approval": "required"}
    api.services = [{**api.services[0], "allow": [*EVERYTHING, ask_first]}]
    proxy.stores.agent_session.people = {("user_id", name): (name,) for name in ("alice", "bob")}


async def refund(proxy: Proxy, **changes: object) -> httpx.Response:
    sent: Final = {**REFUND, "headers": {"content-type": "application/json"}, **changes}
    headers: Final = tuple(sent["headers"].items())
    return await send(proxy, "POST", sent["path"], content=sent["body"], headers=headers)


async def asked(proxy: Proxy, **changes: object) -> str:
    answer: Final = await refund(proxy, **changes)
    assert refusal(answer) == (403, "approval_required"), answer.text
    return answer.json()["error"]["approval_id"]


async def decide(
    proxy: Proxy,
    approval_id: str,
    decision: str = "approved",
    *,
    by: str = "alice",
    caller: UserAPIKeyAuth | str = PLATFORM,
) -> httpx.Response:
    body: Final = {"decision": decision, "decided_by": {"user_id": by}}
    if isinstance(caller, str):
        return await proxy.call("POST", f"/v1/agent_approvals/{approval_id}", body, token=caller)
    proxy.app.dependency_overrides[user_api_key_auth] = lambda: caller
    answer: Final = await proxy.call("POST", f"/v1/agent_approvals/{approval_id}", body)
    del proxy.app.dependency_overrides[user_api_key_auth]
    return answer


def next_run(proxy: Proxy, user_id: str = "alice") -> None:
    sessions: Final = proxy.stores.agent_session.rows
    sessions["as_next_run"] = replace(sessions.pop(SESSION_ID), id="as_next_run", user_id=user_id)
    proxy.grant(services=["stripe"], session_id="as_next_run", user_id=user_id)
    key: Final = proxy.stores.key.rows[hash_token(TOKEN)]
    proxy.stores.key.rows[hash_token(TOKEN)] = {**key, "user_id": user_id}
    proxy.cache.flush_cache()
    proxy.team()
    proxy.person()


async def test_a_yes_lets_the_same_request_through_once(proxy: Proxy, api: Api) -> None:
    approval_id: Final = await asked(proxy)
    assert await asked(proxy) == approval_id
    assert api.received == []

    decided: Final = await decide(proxy, approval_id)
    assert (decided.status_code, decided.json().get("status")) == (200, "approved"), decided.text
    assert (await refund(proxy)).status_code == 200
    assert api.sent.content == REFUND["body"]

    assert await asked(proxy) != approval_id
    assert len(api.received) == 1


async def test_a_yes_outlives_the_session_it_was_asked_in(proxy: Proxy, api: Api) -> None:
    await decide(proxy, await asked(proxy))
    next_run(proxy)
    assert (await refund(proxy)).status_code == 200


@pytest.mark.parametrize(
    "changes",
    [
        {"body": b'{"charge": "ch_2"}'},
        {"body": b'{"charge":"ch_1"}'},
        {"path": "/apis/stripe/v1/refunds?expand=2"},
        {"path": "/apis/stripe/v1/refunds"},
        {"path": "/apis/stripe/v1/payouts/1?expand=1"},
        {"headers": {"content-type": "text/plain"}},
        {"headers": {"content-type": "application/json", "stripe-account": "acct_2"}},
    ],
    ids=str,
)
async def test_a_yes_does_not_cover_a_request_that_differs(
    proxy: Proxy, api: Api, changes: Mapping[str, object]
) -> None:
    await decide(proxy, await asked(proxy))
    await asked(proxy, **changes)
    assert api.received == []


async def test_a_header_that_only_names_the_try_does_not_ask_again(proxy: Proxy, api: Api) -> None:
    json_type: Final = {"content-type": "application/json"}
    await decide(proxy, await asked(proxy, headers={**json_type, "traceparent": "00-1", "user-agent": "curl/8"}))
    again: Final = await refund(proxy, headers={**json_type, "traceparent": "00-2", "user-agent": "curl/9"})
    assert again.status_code == 200


async def test_a_yes_for_one_person_does_not_cover_another(proxy: Proxy, api: Api) -> None:
    await decide(proxy, await asked(proxy))
    next_run(proxy, user_id="bob")
    await asked(proxy)
    assert api.received == []


@pytest.mark.parametrize("path", ["/v1/Refunds", "/v1/refunds/", "/v1/%72efunds", "/v1/payouts/", "/v1/PAYOUTS/1/x"])
async def test_another_spelling_of_a_risky_path_asks_too(proxy: Proxy, api: Api, path: str) -> None:
    await asked(proxy, path=f"/apis/stripe{path}")
    assert api.received == []


async def test_other_calls_of_the_service_need_no_approval(proxy: Proxy, api: Api) -> None:
    for method, path in (("GET", "/v1/refunds"), ("POST", "/v1/charges"), ("POST", "/v1/refunds/1")):
        assert (await send(proxy, method, f"/apis/stripe{path}")).status_code == 200, path


async def test_a_session_with_no_person_is_refused_and_no_one_is_asked(proxy: Proxy, api: Api) -> None:
    proxy.grant(services=["stripe"], user_id=None)
    assert refusal(await refund(proxy)) == (403, "request_not_allowed")
    assert (proxy.stores.agent_approval.rows, api.received) == ({}, [])


async def test_a_no_stays_a_no_and_a_yes_can_be_taken_back(proxy: Proxy, api: Api) -> None:
    approval_id: Final = await asked(proxy)
    await decide(proxy, approval_id)
    assert (await decide(proxy, approval_id, "denied")).status_code == 200
    assert refusal(await refund(proxy)) == (403, "request_not_allowed")
    assert refusal(await decide(proxy, approval_id)) == (404, "approval_not_found")
    assert api.received == []


async def test_only_the_platform_that_may_act_for_the_team_reports_and_only_for_that_person(
    proxy: Proxy, api: Api
) -> None:
    approval_id: Final = await asked(proxy)
    other_agent: Final = platform_key(agent_id="another", marked_for="another")
    other_team: Final = platform_key(("team-c",))

    assert refusal(await decide(proxy, approval_id, caller=TOKEN)) == (403, "route_not_allowed")
    assert refusal(await decide(proxy, approval_id, caller=MASTER_KEY)) == (403, "session_start_not_allowed")
    assert refusal(await decide(proxy, approval_id, caller=other_agent)) == (404, "approval_not_found")
    assert refusal(await decide(proxy, approval_id, caller=other_team)) == (404, "approval_not_found")
    assert refusal(await decide(proxy, approval_id, by="bob")) == (403, "person_not_allowed")
    assert refusal(await decide(proxy, approval_id, by=LITELLM_PROXY_ADMIN_NAME)) == (403, "person_not_allowed")
    assert await asked(proxy) == approval_id
    assert api.received == []


async def test_an_approval_is_not_spent_when_there_is_no_key_to_send(proxy: Proxy, api: Api) -> None:
    await decide(proxy, await asked(proxy))
    key, api.secret = api.secret, None
    assert refusal(await refund(proxy)) == (503, "credential_unavailable")
    api.secret = key
    assert (await refund(proxy)).status_code == 200


async def test_nothing_is_sent_while_approvals_can_not_be_checked(proxy: Proxy, api: Api) -> None:
    proxy.stores.agent_approval.failure = ConnectionError("down")
    assert refusal(await refund(proxy)) == (503, "session_policy_unavailable")
    assert api.received == []


async def test_only_a_hash_of_the_request_is_kept(proxy: Proxy, api: Api) -> None:
    await asked(proxy)
    kept: Final = str(proxy.stores.agent_approval.rows)
    assert not any(part in kept for part in ("refunds", "ch_1", "expand", TOKEN))
