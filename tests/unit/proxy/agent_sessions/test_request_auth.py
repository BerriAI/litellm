"""A session token on real proxy routes: auth runs whole, only the database rows are fakes."""

from dataclasses import replace
from datetime import timedelta
from typing import Final

import httpx
import pytest

import litellm.proxy.proxy_server as server
from litellm import Router
from litellm.types.videos.utils import encode_video_id_with_provider
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.running_proxy import (
    MODEL,
    OTHER_MODEL,
    SESSION_ID,
    TOKEN,
    Proxy,
    refusal,
)
from tests.unit.proxy.rust_auth_stores import (
    native_database_failure,
)


async def test_a_live_session_calls_its_model(proxy: Proxy) -> None:
    assert (await proxy.model_call()).json() == {"reached": "v1/chat/completions"}


@pytest.mark.parametrize(("model", "status"), [(MODEL, 200), (OTHER_MODEL, 403)], ids=["asked for", "not asked for"])
async def test_an_image_edit_is_held_to_the_models_the_session_asked_for(proxy: Proxy, model: str, status: int) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
        answer: Final = await client.post(
            "/v1/images/edits",
            data={"model": model, "prompt": "a paper boat"},
            files={"image": ("boat.png", b"png", "image/png")},
            headers={"authorization": f"Bearer {TOKEN}"},
        )

    assert answer.status_code == status


async def test_an_ended_session_is_refused_even_while_its_key_is_cached(proxy: Proxy) -> None:
    assert (await proxy.model_call()).status_code == 200
    await proxy.session.end(SESSION_ID, "ended_by_platform")

    assert refusal(await proxy.model_call()) == (401, "session_expired")


async def test_an_expired_session_is_refused_even_while_its_key_is_cached(proxy: Proxy) -> None:
    assert (await proxy.model_call()).status_code == 200
    proxy.session.now += timedelta(minutes=10)

    assert refusal(await proxy.model_call()) == (401, "session_expired")


async def test_a_session_token_whose_key_is_gone_says_the_session_is_over(proxy: Proxy) -> None:
    proxy.stores.key.rows.clear()

    assert refusal(await proxy.model_call()) == (401, "session_expired")


@pytest.mark.parametrize(
    ("lost", "reason"),
    [
        ("person_in_team", "person_removed"),
        ("person_usable", "person_removed"),
        ("team_usable", "team_unavailable"),
        ("agent_usable", "agent_unavailable"),
    ],
)
async def test_losing_the_person_team_or_agent_ends_the_session_for_good(proxy: Proxy, lost: str, reason: str) -> None:
    allowed: Final = proxy.session.standing
    proxy.session.standing = {**allowed, lost: False}

    assert refusal(await proxy.model_call()) == (401, "session_expired")
    assert proxy.session.rows[SESSION_ID].end_reason == reason

    proxy.session.standing = allowed
    assert refusal(await proxy.model_call()) == (401, "session_expired")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/key/info"),
        ("POST", "/key/generate"),
        ("POST", "/team/new"),
        ("GET", "/user/info"),
        ("GET", "/spend/logs"),
        ("GET", "/v1/agents"),
        ("POST", "/v1/agent_sessions"),
        ("POST", f"/v1/agent_sessions/{SESSION_ID}/renew"),
        ("DELETE", f"/v1/agent_sessions/{SESSION_ID}"),
        ("GET", f"/v1/agent_sessions/{SESSION_ID}/logs"),
        ("GET", "/v1/videos"),
        ("GET", "/v1/videos/characters/char_1"),
        ("DELETE", "/v1/videos/video_1"),
        ("GET", "/v1/files"),
        ("POST", "/v1/batches"),
        ("POST", "/anthropic/v1/messages"),
        ("POST", "/openai/v1/chat/completions"),
        ("POST", "/fal_ai/fal-ai/flux"),
        ("POST", "/v1/fine_tuning/jobs"),
        ("POST", "/v1/vector_stores"),
        ("GET", "/v1/chat/completions"),
        ("GET", "/v1/responses/resp_1"),
        ("GET", "/v1/mcp/server"),
        ("GET", "/health"),
        ("GET", "/a-route-nobody-has-written-yet"),
    ],
)
async def test_a_session_reaches_no_other_route(proxy: Proxy, method: str, path: str) -> None:
    body: Final = {"team_id": "team-b", "model": MODEL}

    assert refusal(await proxy.call(method, path, body)) == (403, "route_not_allowed")


@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/openai/v1/responses",
        "/v1/responses/compact",
        "/v1/responses/input_tokens",
        "/v1/embeddings",
        "/v1/images/generations",
        "/v1/audio/speech",
        "/v1/moderations",
        "/v2/rerank",
        "/v1/ocr",
        "/v1/videos",
    ],
)
async def test_every_model_route_is_held_to_the_models_the_session_was_given(proxy: Proxy, path: str) -> None:
    assert (await proxy.call("POST", path, {"model": MODEL})).status_code == 200
    assert refusal(await proxy.call("POST", path, {"model": OTHER_MODEL})) == (403, "model_not_allowed")


@pytest.mark.parametrize("path", ["/engines/{}/chat/completions", "/v1beta/models/{}:generateContent"])
async def test_a_model_named_in_the_url_counts_even_when_the_body_names_another(proxy: Proxy, path: str) -> None:
    assert (await proxy.call("POST", path.format(MODEL))).status_code == 200
    assert refusal(await proxy.call("POST", path.format(OTHER_MODEL), {"model": MODEL})) == (403, "model_not_allowed")


def video_by(model: str) -> str:
    return encode_video_id_with_provider("video_raw", "openai", model)


@pytest.fixture
def two_models(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> Proxy:
    deployments: Final = [
        {"model_name": name, "litellm_params": {"model": f"openai/{name}"}} for name in (MODEL, OTHER_MODEL)
    ]
    monkeypatch.setattr(server, "llm_router", Router(model_list=deployments))
    return proxy


VIDEO_CALLS: Final = (
    ("GET", "/v1/videos/{}", None),
    ("GET", "/v1/videos/{}/content", None),
    ("POST", "/v1/videos/{}/remix", None),
    ("POST", "/v1/videos/edits", {}),
    ("POST", "/v1/videos/extensions", {}),
)


def video_request(path: str, body: object, video_id: str) -> tuple[str, dict[str, object]]:
    source: Final = {} if body is None else {"video": {"id": video_id}}
    return path.format(video_id), {"model": MODEL, "video_id": video_by(MODEL), "prompt": "a boat", **source}


@pytest.mark.parametrize(("method", "path", "body"), VIDEO_CALLS)
async def test_a_video_is_held_to_the_model_that_made_it_whatever_the_body_says(
    two_models: Proxy, method: str, path: str, body: object
) -> None:
    assert (await two_models.call(method, *video_request(path, body, video_by(MODEL)))).status_code == 200
    assert refusal(await two_models.call(method, *video_request(path, body, video_by(OTHER_MODEL)))) == (
        403,
        "model_not_allowed",
    )


@pytest.mark.parametrize("video_id", ["video_raw", video_by("a-model-nobody-serves")], ids=["raw", "unknown model"])
@pytest.mark.parametrize(("method", "path", "body"), VIDEO_CALLS)
async def test_a_video_litellm_cannot_match_to_a_model_is_refused(
    two_models: Proxy, method: str, path: str, body: object, video_id: str
) -> None:
    assert refusal(await two_models.call(method, *video_request(path, body, video_id))) == (403, "model_not_allowed")


async def test_a_video_is_refused_once_the_agent_loses_its_model(two_models: Proxy) -> None:
    two_models.session.standing = {**two_models.session.standing, "agent_models": [OTHER_MODEL]}

    assert refusal(await two_models.call("GET", f"/v1/videos/{video_by(MODEL)}")) == (403, "model_not_allowed")


async def test_an_uploaded_video_is_edited_by_the_model_the_request_names(two_models: Proxy) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=two_models.app), base_url="http://proxy") as client:
        answers: Final = [
            await client.post(
                "/v1/videos/edits",
                data={"model": model, "prompt": "brighter"},
                files={"video": ("clip.mp4", b"mp4", "video/mp4")},
                headers={"authorization": f"Bearer {TOKEN}"},
            )
            for model in (MODEL, OTHER_MODEL)
        ]

    assert [answer.status_code for answer in answers] == [200, 403]


@pytest.mark.parametrize("body", [{"model": OTHER_MODEL}, {"model": MODEL, "fallbacks": [OTHER_MODEL]}], ids=str)
async def test_a_model_it_did_not_ask_for_is_refused(proxy: Proxy, body: dict[str, object]) -> None:
    assert refusal(await proxy.call("POST", "/v1/messages", body)) == (403, "model_not_allowed")


async def test_asking_for_no_models_means_none(proxy: Proxy) -> None:
    proxy.grant(models=[])

    assert refusal(await proxy.model_call()) == (403, "model_not_allowed")


@pytest.mark.parametrize("agent_models", [[], [OTHER_MODEL]], ids=["agent has none", "agent has another"])
async def test_a_model_the_agent_was_not_given_is_refused(proxy: Proxy, agent_models: list[str]) -> None:
    proxy.session.standing = {**proxy.session.standing, "agent_models": agent_models}

    assert refusal(await proxy.model_call()) == (403, "model_not_allowed")


@pytest.mark.parametrize("team_models", [[], [OTHER_MODEL]], ids=["team has none", "team has another"])
async def test_a_model_the_team_does_not_have_is_refused(proxy: Proxy, team_models: list[str]) -> None:
    proxy.team(models=team_models)

    assert refusal(await proxy.model_call()) == (403, "model_not_allowed")


async def test_a_persons_own_list_narrows_the_session(proxy: Proxy) -> None:
    proxy.person(models=[OTHER_MODEL])

    assert refusal(await proxy.model_call()) == (403, "model_not_allowed")


ORG_ADMIN_MEMBERSHIP: Final = {
    "user_id": "alice",
    "organization_id": "org-1",
    "user_role": "org_admin",
    "created_at": "2026-12-01T00:00:00Z",
    "updated_at": "2026-12-01T00:00:00Z",
}


@pytest.mark.parametrize("path", ["/v1/models", "/v1/models?scope=expand"])
@pytest.mark.parametrize("narrowed", ["nothing", "session", "agent", "team", "person"])
async def test_the_model_list_names_exactly_the_models_the_session_can_call(
    two_models: Proxy, narrowed: str, path: str
) -> None:
    two_models.grant(models=[MODEL] if narrowed == "session" else [MODEL, OTHER_MODEL])
    two_models.team(models=[MODEL] if narrowed == "team" else [MODEL, OTHER_MODEL])
    two_models.person(models=[MODEL] if narrowed == "person" else [], organization_memberships=[ORG_ADMIN_MEMBERSHIP])
    agent_models: Final = [MODEL] if narrowed == "agent" else [MODEL, OTHER_MODEL]
    two_models.session.standing = {**two_models.session.standing, "agent_models": agent_models}

    listed: Final = {row["id"] for row in (await two_models.call("GET", path)).json()["data"]}
    callable_models: Final = {
        name for name in (MODEL, OTHER_MODEL) if (await two_models.model_call(name)).status_code == 200
    }

    assert listed == callable_models == ({MODEL, OTHER_MODEL} if narrowed == "nothing" else {MODEL})


@pytest.mark.parametrize(
    "sent",
    [
        {"api_key": "x"},
        {"api_base": "http://attacker.test"},
        {"base_url": "http://attacker.test"},
        {"extra_headers": {"authorization": "x"}},
        {"litellm_credential_name": "shared"},
        {"vector_store_ids": ["vs_1"]},
        {"tools": [{"type": "file_search"}]},
        {"tools": [{"fileSearch": {"fileSearchStoreNames": ["fileSearchStores/1"]}}]},
        {"tools": [{"file_search": {"file_search_store_names": ["fileSearchStores/1"]}}]},
        {"tools": {"fileSearch": {"fileSearchStoreNames": ["fileSearchStores/1"]}}},
        {"tools": [{"retrieval": {"vertexRagStore": {}}}]},
        {"tools": [{"mcpServers": [{"name": "x"}]}]},
        {"tools": [{"type": "mcp", "server_url": "http://attacker.test"}]},
        {"mcp_servers": [{"type": "url", "url": "http://attacker.test"}]},
    ],
    ids=str,
)
async def test_a_session_cannot_bring_its_own_key_or_address(proxy: Proxy, sent: dict[str, object]) -> None:
    assert refusal(await proxy.model_call(**sent)) == (403, "request_not_allowed")


@pytest.mark.parametrize("header", ["x-api-key", "x-mcp-auth", "x-mcp-linear-authorization"])
async def test_a_session_cannot_bring_a_second_credential(proxy: Proxy, header: str) -> None:
    answer: Final = await proxy.call("POST", "/v1/messages", {"model": MODEL}, {header: "another"})

    assert refusal(answer) == (403, "request_not_allowed")


async def test_turning_the_setting_off_stops_live_sessions_and_new_ones(
    proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "general_settings", {})

    assert refusal(await proxy.model_call()) == (403, "route_not_allowed")
    started: Final = await proxy.call("POST", "/v1/agent_sessions", {"team_id": "team-b"}, token=MASTER_KEY)
    assert refusal(started) == (403, "route_not_allowed")


async def test_a_grant_that_names_another_owner_than_its_key_is_refused(proxy: Proxy) -> None:
    proxy.grant(user_id="bob")

    assert refusal(await proxy.model_call()) == (401, "session_expired")


async def test_the_persons_own_budget_holds_in_a_team_session(proxy: Proxy) -> None:
    proxy.person(max_budget=1.0, spend=2.0)

    answer: Final = await proxy.model_call()

    assert answer.is_client_error
    assert "User=alice over budget" in answer.text


async def test_a_database_outage_keeps_the_last_good_answer_for_a_minute(proxy: Proxy) -> None:
    assert (await proxy.model_call()).status_code == 200
    proxy.session.failure = native_database_failure("unreachable")

    proxy.clock.now = 59
    assert (await proxy.model_call()).status_code == 200
    proxy.clock.now = 61
    assert refusal(await proxy.model_call()) == (503, "session_policy_unavailable")


async def test_a_database_outage_never_lets_in_a_session_this_worker_has_not_seen(proxy: Proxy) -> None:
    proxy.session.failure = native_database_failure("unreachable")

    assert refusal(await proxy.model_call()) == (503, "session_policy_unavailable")


async def test_a_session_that_lost_its_team_is_not_let_back_in_by_an_outage(proxy: Proxy) -> None:
    assert (await proxy.model_call()).status_code == 200
    proxy.session.standing = {**proxy.session.standing, "team_usable": False}
    assert (await proxy.model_call()).status_code == 401
    proxy.session.failure = native_database_failure("unreachable")

    assert refusal(await proxy.model_call()) == (503, "session_policy_unavailable")


async def test_a_session_seen_to_be_over_stays_over_through_an_outage(proxy: Proxy) -> None:
    proxy.session.rows[SESSION_ID] = replace(proxy.session.rows[SESSION_ID], ended_at=proxy.session.now)
    assert (await proxy.model_call()).status_code == 401
    proxy.session.failure = native_database_failure("unreachable")

    assert refusal(await proxy.model_call()) == (401, "session_expired")
