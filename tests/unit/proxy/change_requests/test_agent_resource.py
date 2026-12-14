from collections.abc import Sequence, Set
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.endpoints import merged_agent_card
from litellm.proxy.change_requests.agent_config import (
    ADMIN_ONLY_FIELDS,
    NEW_AGENT_CONFIG,
    PROPOSABLE_FIELDS,
    agent_config,
)
from litellm.proxy.change_requests.agent_resource import AgentResource, _changes
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.proxy.change_requests.versions import Version
from litellm.types.agents import AgentCard, AgentResponse

BASE_URL: Final = "http://gateway.example/"
UPSTREAM: Final = "https://93.184.215.14/a2a"
OTHER_HOST: Final = "https://93.184.215.15/a2a"
STORED_KEY: Final = "-".join(("stored", "provider", "credential"))
CARD: Final[SnapshotConfig] = {"name": "Support", "url": UPSTREAM, "protocolVersion": "1.0"}
LIVE: Final = Version(
    3,
    agent_config(
        AgentResponse(
            agent_id="agent-1",
            agent_name="support",
            agent_card_params=CARD,
            litellm_params={"model": "a2a/support", "api_base": UPSTREAM, "api_key": STORED_KEY},
            static_headers={"X-Team": "support"},
        )
    ),
    "admin",
    datetime(2026, 1, 2, tzinfo=timezone.utc),
)
RESOURCE: Final = AgentResource(MagicMock())


@pytest.mark.asyncio
@given(cost=st.integers(min_value=0, max_value=10_000))
async def test_model_edits_keep_the_writer_cost_and_guardrails(cost: int) -> None:
    params: Final[SnapshotConfig] = {"model": "old", "cost_per_query": cost, "guardrails": ["pii"]}
    live: Final = LIVE._replace(config={**LIVE.config, "static_headers": {}, "litellm_params": dict(params)})
    patch: Final[SnapshotConfig] = {"litellm_params_patch": {"model": "new"}}
    edited: Final = await RESOURCE.validate("agent-1", live, patch, BASE_URL)
    assert edited == {**live.config, "litellm_params": {**params, "model": "new"}}


@pytest.mark.asyncio
async def test_param_patch_clears_only_nulls_and_full_params_still_replace() -> None:
    params: Final = {"model": "old", "cost_per_query": 11, "make_public": True, "output_cost_per_token": 1}
    live: Final = LIVE._replace(config={**LIVE.config, "static_headers": {}, "litellm_params": params})
    patch: Final[SnapshotConfig] = {
        "litellm_params_patch": {"model": None, "cost_per_query": None, "input_cost_per_token": 0}
    }
    edited: Final = await RESOURCE.validate("agent-1", live, patch, BASE_URL)
    assert edited == {
        **live.config,
        "litellm_params": {"make_public": True, "input_cost_per_token": 0, "output_cost_per_token": 1},
    }
    replaced: Final = await RESOURCE.validate("agent-1", live, {"litellm_params": {"model": "new"}}, BASE_URL)
    assert replaced == {**live.config, "litellm_params": {"model": "new"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"litellm_params_patch": {"is_public": True}},
        {"litellm_params_patch": {"make_public": True}},
        {"litellm_params_patch": {"api_base": OTHER_HOST}},
        {"litellm_params_patch": {"cost_per_query": "invalid"}},
        {"litellm_params_patch": {"model": "new"}, "litellm_params": {}},
    ],
)
async def test_param_edits_reject_unknown_invalid_or_ambiguous_input(change: SnapshotConfig) -> None:
    refused: Final = await RESOURCE.validate("agent-1", LIVE, change, BASE_URL)
    assert isinstance(refused, Refusal) and refused.status_code == 400


@pytest.mark.asyncio
async def test_a_proposed_card_is_merged_exactly_as_post_v1_agents_merges_it() -> None:
    request: Final[SnapshotConfig] = {"agent_name": "fresh", "agent_card_params": dict(CARD)}
    config: Final = await RESOURCE.validate("new-id", None, request, BASE_URL)
    assert isinstance(config, dict)
    assert config["agent_card_params"] == merged_agent_card(
        TypeAdapter(AgentCard).validate_python(CARD), agent_id="new-id", request_base_url=BASE_URL, agent_name="fresh"
    )
    assert config == {**NEW_AGENT_CONFIG, "agent_name": "fresh", "agent_card_params": config["agent_card_params"]}


@pytest.mark.asyncio
async def test_an_unsupported_protocol_version_is_refused_with_post_v1_agents_400() -> None:
    card: Final[SnapshotConfig] = {**CARD, "protocolVersion": "0.0.1"}
    with pytest.raises(HTTPException) as on_post:
        merged_agent_card(TypeAdapter(AgentCard).validate_python(card), agent_id="agent-1", request_base_url=BASE_URL)
    refusal: Final = await RESOURCE.validate("agent-1", LIVE, {"agent_card_params": dict(card)}, BASE_URL)
    assert refusal == Refusal(status_code=on_post.value.status_code, detail=str(on_post.value.detail))


@pytest.mark.asyncio
async def test_a_card_that_is_not_an_object_is_refused() -> None:
    refusal: Final = await RESOURCE.validate("agent-1", LIVE, {"agent_card_params": "card"}, BASE_URL)
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 400


@pytest.mark.asyncio
async def test_a_redacted_secret_is_restored_from_the_live_agent_and_dropped_on_a_create() -> None:
    change: Final[SnapshotConfig] = {
        "agent_name": "support-v2",
        "litellm_params": {"model": "a2a/support", "api_base": UPSTREAM, "api_key": REDACTED_BY_LITELM_STRING},
    }
    updated: Final = await RESOURCE.validate("agent-1", LIVE, change, BASE_URL)
    created: Final = await RESOURCE.validate("new-id", None, change, BASE_URL)
    assert isinstance(updated, dict)
    assert isinstance(created, dict)
    assert updated["litellm_params"] == {"model": "a2a/support", "api_base": UPSTREAM, "api_key": STORED_KEY}
    assert created["litellm_params"] == {"model": "a2a/support", "api_base": UPSTREAM}


MOVED: Final = Refusal(
    status_code=400,
    detail="A change to litellm_params, static_headers, extra_headers, or the card url must send the agent's "
    "credentials and headers again",
)
NEW_HEADERS: Final[SnapshotConfig] = {"static_headers": {"X-Team": "support-v2"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {
            "litellm_params": {"model": "a2a/support", "api_base": OTHER_HOST, "api_key": REDACTED_BY_LITELM_STRING},
            **NEW_HEADERS,
        },
        {"litellm_params": {"model": "a2a/support", "api_base": OTHER_HOST}, **NEW_HEADERS},
        {"agent_card_params": {**CARD, "url": OTHER_HOST}, **NEW_HEADERS},
        {"litellm_params": {"model": "a2a/support", "api_base": OTHER_HOST, "api_key": "new-credential"}},
        {"litellm_params": {"model": "openai/support", "api_base": UPSTREAM, "api_key": REDACTED_BY_LITELM_STRING}},
        {
            "litellm_params": {
                "model": "a2a/support",
                "api_base": UPSTREAM,
                "api_key": REDACTED_BY_LITELM_STRING,
                "databricks_oauth": {"workspace_url": OTHER_HOST},
            }
        },
        {"extra_headers": ["Authorization"]},
        {"litellm_params_patch": {"model": "new"}, **NEW_HEADERS},
    ],
    ids=(
        "api-base-echoing-the-key",
        "api-base-omitting-the-key",
        "card-url-keeping-the-key",
        "keeping-the-headers",
        "provider-switch-echoing-the-key",
        "any-new-url-echoing-the-key",
        "forwarding-caller-headers-to-a-kept-key",
        "model-patch-keeping-the-key",
    ),
)
async def test_moving_the_upstream_while_keeping_a_hidden_value_is_refused(change: SnapshotConfig) -> None:
    assert await RESOURCE.validate("agent-1", LIVE, change, BASE_URL) == MOVED


@pytest.mark.asyncio
@pytest.mark.parametrize("addition", [{"tools": []}, {"metadata": {}}, {"metadata": {"tags": []}}])
async def test_adding_an_empty_call_parameter_requires_resubmission(addition: SnapshotConfig) -> None:
    params: Final = LIVE.config["litellm_params"]
    assert isinstance(params, dict)
    updated: Final = {**params, **addition}
    masked: Final[SnapshotConfig] = {"litellm_params": {**updated, "api_key": REDACTED_BY_LITELM_STRING}}
    assert await RESOURCE.validate("agent-1", LIVE, masked, BASE_URL) == MOVED
    explicit: Final[SnapshotConfig] = {"litellm_params": updated, **NEW_HEADERS}
    assert await RESOURCE.validate("agent-1", LIVE, explicit, BASE_URL) == {**LIVE.config, **explicit}


@pytest.mark.asyncio
async def test_moving_the_upstream_with_new_credentials_and_headers_is_accepted() -> None:
    params: Final[SnapshotConfig] = {"model": "a2a/support", "api_base": OTHER_HOST, "api_key": "new-credential"}
    moved: Final = await RESOURCE.validate("agent-1", LIVE, {"litellm_params": dict(params), **NEW_HEADERS}, BASE_URL)
    assert isinstance(moved, dict)
    assert (moved["litellm_params"], moved["static_headers"]) == (params, NEW_HEADERS["static_headers"])


def _with_model_list(*entries: tuple[str, str]) -> Version:
    params: Final = {
        "model": "a2a/support",
        "model_list": [{"litellm_params": {"base_url": host, "api_key": key}} for host, key in entries],
    }
    return LIVE._replace(config={**LIVE.config, "litellm_params": params, "static_headers": None})


@pytest.mark.asyncio
async def test_swapping_nested_upstreams_while_echoing_their_keys_is_refused() -> None:
    live: Final = _with_model_list((UPSTREAM, STORED_KEY), (OTHER_HOST, "-".join(("second", "credential"))))
    swapped: Final[SnapshotConfig] = {
        "litellm_params": {
            "model": "a2a/support",
            "model_list": [
                {"litellm_params": {"base_url": host, "api_key": REDACTED_BY_LITELM_STRING}}
                for host in (OTHER_HOST, UPSTREAM)
            ],
        }
    }
    assert await RESOURCE.validate("agent-1", live, swapped, BASE_URL) == MOVED


@pytest.mark.asyncio
async def test_a_list_in_litellm_params_is_kept_as_a_list() -> None:
    params: Final[SnapshotConfig] = {
        "model": "a2a/support",
        "api_base": UPSTREAM,
        "api_key": REDACTED_BY_LITELM_STRING,
        "guardrails": ["pii"],
    }
    live: Final = LIVE._replace(config={**LIVE.config, "litellm_params": {**params, "api_key": STORED_KEY}})
    updated: Final = await RESOURCE.validate(
        "agent-1", live, {"agent_name": "support-v2", "litellm_params": dict(params)}, BASE_URL
    )
    assert isinstance(updated, dict)
    assert updated["litellm_params"] == {**params, "api_key": STORED_KEY}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["agent_card_patch", "agent_card_params"])
async def test_card_edits_keep_only_live_legacy_capabilities_and_strip_alternate_interfaces(field: str) -> None:
    legacy: Final[SnapshotConfig] = {
        "pushNotifications": True,
        "stateTransitionHistory": True,
        "extensions": [{"uri": "https://example.org"}],
    }
    card: Final[SnapshotConfig] = {
        **CARD,
        "capabilities": {**legacy, "streaming": True},
        "additionalInterfaces": [{"url": UPSTREAM, "transport": "JSONRPC"}],
    }
    live: Final = LIVE._replace(config={**LIVE.config, "agent_card_params": dict(card)})
    renamed: Final = await RESOURCE.validate("agent-1", live, {"agent_name": "renamed"}, BASE_URL)
    assert renamed == {**live.config, "agent_name": "renamed"}

    change: Final[SnapshotConfig] = {field: {"description": "Updated"}}
    edited: Final = await RESOURCE.validate("agent-1", live, change, BASE_URL)
    supported: Final = {**CARD, "description": "Updated", "capabilities": {"streaming": True}}
    expected: Final = merged_agent_card(
        TypeAdapter(AgentCard).validate_python(supported),
        agent_id="agent-1",
        request_base_url=BASE_URL,
        agent_name="support",
    )
    assert edited == {
        **live.config,
        "agent_card_params": {**expected, "capabilities": {**legacy, "streaming": True}},
    }
    toggles: Final[SnapshotConfig] = {"streaming": False, "pushNotifications": False, "extensions": []}
    disabled: Final = await RESOURCE.validate("agent-1", live, {field: {"capabilities": dict(toggles)}}, BASE_URL)
    assert isinstance(disabled, dict)
    stored: Final = disabled["agent_card_params"]
    assert isinstance(stored, dict) and stored["capabilities"] == legacy


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("field", ["agent_card_patch", "agent_card_params"])
async def test_sparse_card_edits_keep_the_writer_name_and_unedited_capabilities(streaming: bool, field: str) -> None:
    card: Final[SnapshotConfig] = {
        **CARD,
        "name": "Updated by admin",
        "description": "Old",
        "capabilities": {"streaming": True},
    }
    live: Final = LIVE._replace(config={**LIVE.config, "agent_card_params": dict(card)})
    toggles: Final[SnapshotConfig] = {"pushNotifications": False} if streaming else {"streaming": False}
    change: Final[SnapshotConfig] = {field: {"description": "", "capabilities": dict(toggles)}}
    edited: Final = await RESOURCE.validate("agent-1", live, change, BASE_URL)
    assert isinstance(edited, dict)
    stored: Final = edited["agent_card_params"]
    assert isinstance(stored, dict)
    assert (stored["name"], stored["description"], stored["url"]) == ("Updated by admin", "", UPSTREAM)
    assert stored["capabilities"] == ({"streaming": True} if streaming else {})


@pytest.mark.asyncio
async def test_card_patch_rejects_create_and_conflicting_card_even_when_echoed() -> None:
    patch: Final[SnapshotConfig] = {"agent_card_patch": {"description": "Updated"}}
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
    refused: Final = Refusal(status_code=400, detail="agent_card_patch requires an edit without agent_card_params")
    assert await RESOURCE.validate("new-id", None, {"agent_name": "fresh", **patch}, BASE_URL) == refused
    assert await RESOURCE.validate("agent-1", LIVE, {**shown, **patch}, BASE_URL) == refused


@pytest.mark.asyncio
async def test_card_patch_cannot_move_the_live_url_with_hidden_credentials() -> None:
    assert await RESOURCE.validate("agent-1", LIVE, {"agent_card_patch": {"url": OTHER_HOST}}, BASE_URL) == MOVED


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"agent_card_patch": None}, {"agent_card_patch": {}}])
async def test_card_patch_requires_a_nonempty_object(change: SnapshotConfig) -> None:
    assert await RESOURCE.validate("agent-1", LIVE, change, BASE_URL) == Refusal(
        status_code=400, detail="Invalid agent_card_patch"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [None, "http://gateway.example/a2a/agent-1"], ids=("left-out", "as-shown"))
@pytest.mark.parametrize("field", ["agent_card_patch", "agent_card_params"])
async def test_a_card_edit_keeps_the_live_url_when_it_is_left_out_or_echoed_as_shown(
    url: str | None, field: str
) -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
    assert isinstance(shown["agent_card_params"], dict)
    assert shown["agent_card_params"]["url"] == "http://gateway.example/a2a/agent-1"
    card: Final[SnapshotConfig] = {
        "name": "Support",
        "description": "Answers billing questions",
        "protocolVersion": "1.0",
    }
    edited: Final = await RESOURCE.validate(
        "agent-1", LIVE, {field: dict(card) if url is None else {**card, "url": url}}, BASE_URL
    )
    assert isinstance(edited, dict)
    assert isinstance(edited["agent_card_params"], dict)
    assert (edited["agent_card_params"]["url"], edited["agent_card_params"]["description"]) == (
        UPSTREAM,
        "Answers billing questions",
    )
    assert (edited["litellm_params"], edited["static_headers"]) == (
        LIVE.config["litellm_params"],
        {"X-Team": "support"},
    )


def _created_without_a_card_url(request_base_url: str = BASE_URL) -> Version:
    card: Final = merged_agent_card(
        TypeAdapter(AgentCard).validate_python({"name": "Help", "protocolVersion": "1.0"}),
        agent_id="agent-1",
        request_base_url=request_base_url,
    )
    return LIVE._replace(
        config={
            **LIVE.config,
            "agent_card_params": dict(card),
            "litellm_params": {"model": "a2a/support"},
            "static_headers": {},
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_base_url", "proxy_base_url"),
    [("https://93.184.215.16/", None), ("http://127.0.0.1:4000/", None), (BASE_URL, "https://93.184.215.16/proxy")],
    ids=("public", "local", "proxy-base-url"),
)
@pytest.mark.parametrize("echo_url", [True, False], ids=("url-as-shown", "url-left-out"))
async def test_a_card_edit_on_an_agent_without_a_card_url_stays_without_one(
    request_base_url: str, proxy_base_url: str | None, echo_url: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if proxy_base_url is not None:
        monkeypatch.setenv("PROXY_BASE_URL", proxy_base_url)
    else:
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    live: Final = _created_without_a_card_url(request_base_url)
    shown: Final = RESOURCE.redact("agent-1", live.config, is_admin=False, request_base_url=request_base_url)
    assert isinstance(shown["agent_card_params"], dict)
    assert shown["agent_card_params"]["url"] == f"{(proxy_base_url or request_base_url).rstrip('/')}/a2a/agent-1"
    card: Final = {**shown["agent_card_params"], "description": "Answers billing questions"}
    change: Final[SnapshotConfig] = {
        "agent_card_params": card if echo_url else {key: value for key, value in card.items() if key != "url"}
    }
    edited: Final = await RESOURCE.validate("agent-1", live, change, request_base_url)
    assert isinstance(edited, dict), edited
    stored: Final = live.config["agent_card_params"]
    assert isinstance(stored, dict) and "url" not in stored
    assert edited == {**live.config, "agent_card_params": {**stored, "description": "Answers billing questions"}}


@pytest.mark.asyncio
async def test_renaming_with_the_full_team_view_keeps_an_empty_card_empty() -> None:
    live: Final = LIVE._replace(config={**LIVE.config, "agent_card_params": {}})
    shown: Final = RESOURCE.redact("agent-1", live.config, is_admin=False, request_base_url=BASE_URL)
    assert shown["agent_card_params"] == {}
    edited: Final = await RESOURCE.validate("agent-1", live, {**shown, "agent_name": "renamed"}, BASE_URL)
    assert edited == {**live.config, "agent_name": "renamed"}


@pytest.mark.asyncio
async def test_a_new_card_url_on_an_agent_without_one_is_kept() -> None:
    live: Final = _created_without_a_card_url()
    card: Final = live.config["agent_card_params"]
    assert isinstance(card, dict)
    edited: Final = await RESOURCE.validate(
        "agent-1", live, {"agent_card_params": {**card, "url": OTHER_HOST}}, BASE_URL
    )
    assert isinstance(edited, dict), edited
    assert isinstance(edited["agent_card_params"], dict)
    assert edited["agent_card_params"]["url"] == OTHER_HOST


@pytest.mark.asyncio
async def test_null_headers_keep_the_hidden_headers_and_empty_headers_clear_them() -> None:
    live: Final = LIVE._replace(config={**LIVE.config, "extra_headers": ["X-Caller"]})
    params: Final[SnapshotConfig] = {"model": "a2a/support", "api_base": UPSTREAM, "api_key": "new-credential"}
    echoed: Final = await RESOURCE.validate(
        "agent-1", live, {"agent_name": "renamed", "static_headers": None, "extra_headers": None}, BASE_URL
    )
    empty_headers: Final[SnapshotConfig] = {"static_headers": {}, "extra_headers": []}
    cleared: Final = await RESOURCE.validate(
        "agent-1", live, {"litellm_params": dict(params), **empty_headers}, BASE_URL
    )
    kept_key: Final = await RESOURCE.validate("agent-1", live, empty_headers, BASE_URL)
    assert echoed == {**live.config, "agent_name": "renamed"}
    assert cleared == {**live.config, "litellm_params": params, **empty_headers}
    assert kept_key == MOVED


@pytest.mark.asyncio
async def test_a_new_header_value_equal_to_a_hidden_one_elsewhere_is_not_a_kept_value() -> None:
    live: Final = LIVE._replace(
        config={**LIVE.config, "static_headers": {"Content-Type": "application/json", "X-Api-Key": "support"}}
    )
    params: Final[SnapshotConfig] = {"model": "a2a/support", "api_base": OTHER_HOST, "api_key": "new-credential"}
    moved: Final = await RESOURCE.validate(
        "agent-1",
        live,
        {"litellm_params": dict(params), "static_headers": {"Content-Type": "application/json", "X-Api-Key": "new"}},
        BASE_URL,
    )
    assert isinstance(moved, dict)


HIDDEN: Final = LIVE._replace(
    config={
        **LIVE.config,
        "extra_headers": ["X-Caller"],
        "kill_switch": {"url": "https://93.184.215.14/stop", "method": "POST"},
    }
)


@pytest.mark.asyncio
async def test_a_proposal_reads_the_latest_version_when_the_replica_lags() -> None:
    row: Final = SimpleNamespace(
        version=LIVE.number,
        agent_access_groups=LIVE.config["agent_access_groups"],
        updated_by=LIVE.by,
        updated_at=LIVE.at,
        model_dump=lambda: {**LIVE.config, "agent_id": "agent-1"},
    )
    client: Final = MagicMock(
        writer_db=MagicMock(litellm_agentstable=MagicMock(find_unique=AsyncMock(return_value=row))),
        db=MagicMock(litellm_agentstable=MagicMock(find_unique=AsyncMock(return_value=None))),
    )
    assert await AgentResource(client).read(UserAPIKeyAuth(), "agent-1") == LIVE


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [False, True], ids=["unsupported-mode", "policy-outage"])
async def test_read_returns_a_refusal_when_agent_policy_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, outage: bool
) -> None:
    from litellm.proxy import proxy_server

    row: Final = SimpleNamespace(
        model_dump=lambda: {**LIVE.config, "agent_id": "agent-1", "execution_mode": "future-mode"}
    )
    lookup: Final = AsyncMock(return_value=row, side_effect=ConnectionError() if outage else None)
    client: Final = MagicMock(writer_db=MagicMock(litellm_agentstable=MagicMock(find_unique=lookup)))
    monkeypatch.setattr(proxy_server, "prisma_client", client)

    result: Final = await AgentResource(client).read(UserAPIKeyAuth(), "agent-1")
    assert result == Refusal(status_code=503, detail="Agent policy could not be loaded")


@pytest.mark.asyncio
async def test_read_only_directs_config_agents_to_yaml_when_the_writer_has_no_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.change_requests import agent_resource

    registry: Final = AgentRegistry()
    registry.load_agents_from_db_and_config(
        db_agents=[{"agent_id": "deleted", "agent_name": "deleted", "agent_card_params": CARD}],
        agent_config=[{"agent_name": "configured", "agent_card_params": {"name": "Support", "url": UPSTREAM}}],
    )
    monkeypatch.setattr(agent_resource, "global_agent_registry", registry)
    table: Final = MagicMock(find_unique=AsyncMock(return_value=None))
    client: Final = MagicMock(writer_db=MagicMock(litellm_agentstable=table))
    resource: Final = AgentResource(client)
    configured: Final = registry.get_agent_by_name("configured")
    assert configured is not None
    for agent_id in registry.ids_for_agent(configured.agent_id):
        assert await resource.read(UserAPIKeyAuth(), agent_id) == Refusal(
            status_code=400, detail=f"Agent {agent_id} is defined in config.yaml; change it there"
        )
    assert await resource.read(UserAPIKeyAuth(), "deleted") == Refusal(
        status_code=404, detail="Agent with ID deleted not found"
    )


@pytest.mark.asyncio
@given(
    keys=st.lists(st.text(alphabet="abc123", min_size=1, max_size=8), min_size=1, max_size=5),
    echoed=st.sets(st.sampled_from(("agent_card_params", "static_headers", "extra_headers", "kill_switch"))),
)
async def test_renaming_with_masked_model_keys_and_any_subset_of_hidden_fields(
    keys: Sequence[str], echoed: Set[str]
) -> None:
    params: Final = {"model_list": [{"litellm_params": {"api_key": f"fake-{key}"}} for key in keys]}
    live: Final = HIDDEN._replace(config={**HIDDEN.config, "litellm_params": params})
    shown: Final = RESOURCE.redact("agent-1", live.config, is_admin=False, request_base_url=BASE_URL)
    assert shown["litellm_params"] == {
        "model_list": [{"litellm_params": {"api_key": REDACTED_BY_LITELM_STRING}} for _ in keys]
    }
    patch: Final = {field: shown[field] for field in echoed | {"litellm_params"}}
    proposed: Final = await RESOURCE.validate("agent-1", live, {**patch, "agent_name": "renamed"}, BASE_URL)
    assert proposed == {**HIDDEN.config, "litellm_params": params, "agent_name": "renamed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_public", [True, False])
async def test_renaming_with_the_listed_params_keeps_the_stored_params(is_public: bool) -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
    params: Final = shown["litellm_params"]
    assert isinstance(params, dict)
    listed: Final = {**params, "is_public": is_public}
    change: Final[SnapshotConfig] = {"agent_name": "renamed", "litellm_params": listed}
    proposed: Final = await RESOURCE.validate("agent-1", LIVE, change, BASE_URL)
    assert proposed == {**LIVE.config, "agent_name": "renamed"}
    edited: Final[SnapshotConfig] = {"litellm_params": {**listed, "model": "a2a/other"}}
    assert await RESOURCE.validate("agent-1", LIVE, edited, BASE_URL) == MOVED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", [{"agent_card_params": {**CARD, "url": OTHER_HOST}}, {"litellm_params": {"api_base": OTHER_HOST}}]
)
@pytest.mark.parametrize("headers", [{"static_headers": {"X-Team": "support"}}, {"extra_headers": ["Authorization"]}])
async def test_an_upstream_change_cannot_carry_unsent_headers(change: SnapshotConfig, headers: SnapshotConfig) -> None:
    live: Final = LIVE._replace(
        config={**LIVE.config, "litellm_params": {"api_base": UPSTREAM}, "static_headers": {}, **headers}
    )
    assert await RESOURCE.validate("agent-1", live, change, BASE_URL) == MOVED
    cleared: Final = {**change, "static_headers": {}, "extra_headers": []}
    result: Final = await RESOURCE.validate("agent-1", live, cleared, BASE_URL)
    assert isinstance(result, dict)
    assert (result["static_headers"], result["extra_headers"]) == ({}, [])


@pytest.mark.asyncio
async def test_a_card_url_edit_requires_resubmitting_databricks_oauth_credentials() -> None:
    params: Final[SnapshotConfig] = {
        "model": "a2a/test",
        "databricks_oauth": {"client_id": "test-client", "client_secret": "fake-secret", "workspace_url": UPSTREAM},
    }
    live: Final = LIVE._replace(config={**LIVE.config, "static_headers": None, "litellm_params": dict(params)})
    change: Final[SnapshotConfig] = {"agent_card_params": {**CARD, "url": OTHER_HOST}}
    assert await RESOURCE.validate("agent-1", live, change, BASE_URL) == MOVED


@pytest.mark.asyncio
async def test_a_listed_parameter_with_a_changed_json_type_is_an_edit() -> None:
    live: Final = LIVE._replace(
        config={
            **LIVE.config,
            "static_headers": None,
            "litellm_params": {"model": "a2a/test", "extra_body": {"flag": 1}},
        }
    )
    change: Final[SnapshotConfig] = {
        "litellm_params": {"model": "a2a/test", "extra_body": {"flag": True}, "is_public": False}
    }
    proposed: Final = await RESOURCE.validate("agent-1", live, change, BASE_URL)
    assert not isinstance(proposed, Refusal)
    params: Final = proposed["litellm_params"]
    assert isinstance(params, dict)
    body: Final = params["extra_body"]
    assert isinstance(body, dict) and body["flag"] is True


@pytest.mark.asyncio
async def test_resubmitting_the_body_a_team_reader_was_shown_proposes_only_its_edit() -> None:
    shown: Final = RESOURCE.redact("agent-1", HIDDEN.config, is_admin=False, request_base_url=BASE_URL)
    assert (shown["static_headers"], shown["extra_headers"], shown["kill_switch"]) == (None, None, None)
    proposed: Final = await RESOURCE.validate("agent-1", HIDDEN, {**shown, "agent_name": "support-v2"}, BASE_URL)
    assert proposed == {**HIDDEN.config, "agent_name": "support-v2"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (
            {"kill_switch": {"url": "https://93.184.215.15/stop", "method": "POST"}},
            Refusal(status_code=400, detail="Only a proxy admin can change: kill_switch"),
        ),
        ({"static_headers": {}}, MOVED),
        ({"extra_headers": ["X-Other"]}, MOVED),
    ],
    ids=("kill-switch", "cleared-headers", "other-extra-headers"),
)
async def test_a_hidden_field_sent_with_a_value_other_than_the_one_shown_is_still_a_change(
    change: SnapshotConfig, refusal: Refusal
) -> None:
    assert await RESOURCE.validate("agent-1", HIDDEN, change, BASE_URL) == refusal


@pytest.mark.asyncio
async def test_new_headers_sent_with_new_credentials_replace_the_hidden_ones() -> None:
    change: Final[SnapshotConfig] = {
        "litellm_params": {"model": "a2a/support", "api_base": UPSTREAM, "api_key": "new-credential"},
        "static_headers": {"X-Team": "support-v2"},
        "extra_headers": [],
    }
    assert await RESOURCE.validate("agent-1", HIDDEN, change, BASE_URL) == {**HIDDEN.config, **change}


def test_an_admin_reads_a_proposal_with_secrets_masked_and_static_headers_hidden() -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=True, request_base_url=BASE_URL)
    assert shown == {
        **LIVE.config,
        "static_headers": None,
        "litellm_params": {"model": "a2a/support", "api_base": UPSTREAM, "api_key": REDACTED_BY_LITELM_STRING},
    }
    assert LIVE.config["static_headers"] == {"X-Team": "support"}


def test_a_team_reader_sees_what_get_v1_agents_shows_a_non_admin() -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
    assert "agent_access_groups" not in shown
    card: Final = shown["agent_card_params"]
    assert (shown["static_headers"], shown["identity"], shown["kill_switch"]) == (None, None, None)
    assert isinstance(card, dict)
    assert card["url"] == "http://gateway.example/a2a/agent-1"
    assert shown["litellm_params"] == {
        "model": "a2a/support",
        "api_base": UPSTREAM,
        "api_key": REDACTED_BY_LITELM_STRING,
    }


def test_a_deploy_writes_only_the_proposable_fields_that_differ_from_the_live_config() -> None:
    proposed: Final = {
        **LIVE.config,
        "agent_name": "support-v2",
        "static_headers": None,
        "tpm_limit": 99,
        "kill_switch": {"url": "https://93.184.215.14/stop", "method": "POST"},
    }
    assert _changes(proposed, LIVE.config, PROPOSABLE_FIELDS) == {"agent_name": "support-v2", "static_headers": None}


def test_a_new_agent_writes_every_field_the_proposal_sets() -> None:
    written: Final = _changes(LIVE.config, NEW_AGENT_CONFIG, PROPOSABLE_FIELDS)
    assert set(written) == {"agent_name", "agent_card_params", "litellm_params", "static_headers"}


def test_a_rollback_sends_every_field_that_differs_including_the_nulls_the_writers_cannot_store() -> None:
    older: Final = {**LIVE.config, "tpm_limit": None, "litellm_params": None, "object_permission": None}
    newer: Final[SnapshotConfig] = {**LIVE.config, "tpm_limit": 5, "object_permission": {"models": ["gpt-a"]}}
    assert _changes(older, newer, PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS) == {
        "tpm_limit": None,
        "litellm_params": None,
        "object_permission": None,
    }


@pytest.mark.asyncio
async def test_card_patch_cannot_create_a_partial_agent_card() -> None:
    live: Final = LIVE._replace(config={**LIVE.config, "agent_card_params": {}})
    edit: Final[SnapshotConfig] = {"agent_card_patch": {"description": "Updated"}}
    result: Final = await RESOURCE.validate("agent-1", live, edit, BASE_URL)
    assert result == Refusal(status_code=400, detail="agent_card_patch requires an existing agent card")


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["cost_per_query", "input_cost_per_token", "output_cost_per_token"])
@pytest.mark.parametrize("price", [0, 0.125, None])
async def test_price_edits_preserve_the_destination_and_stored_credentials(field: str, price: float | None) -> None:
    params: Final = LIVE.config["litellm_params"]
    assert isinstance(params, dict)
    live: Final = LIVE._replace(config={**LIVE.config, "litellm_params": {**params, field: 1}})
    edited: Final = await RESOURCE.validate("agent-1", live, {"litellm_params_patch": {field: price}}, BASE_URL)
    expected: Final = params if price is None else {**params, field: price}
    assert edited == {**LIVE.config, "litellm_params": expected}
