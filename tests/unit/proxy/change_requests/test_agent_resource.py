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
from litellm.proxy.agent_endpoints.endpoints import merged_agent_card
from litellm.proxy.change_requests.agent_config import NEW_AGENT_CONFIG, PROPOSABLE_FIELDS, agent_config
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
    ],
    ids=(
        "api-base-echoing-the-key",
        "api-base-omitting-the-key",
        "card-url-keeping-the-key",
        "keeping-the-headers",
        "provider-switch-echoing-the-key",
        "any-new-url-echoing-the-key",
        "forwarding-caller-headers-to-a-kept-key",
    ),
)
async def test_moving_the_upstream_while_keeping_a_hidden_value_is_refused(change: SnapshotConfig) -> None:
    assert await RESOURCE.validate("agent-1", LIVE, change, BASE_URL) == MOVED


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
@pytest.mark.parametrize("url", [None, "http://gateway.example/a2a/agent-1"], ids=("left-out", "as-shown"))
async def test_a_card_edit_keeps_the_live_url_when_it_is_left_out_or_echoed_as_shown(url: str | None) -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
    assert isinstance(shown["agent_card_params"], dict)
    assert shown["agent_card_params"]["url"] == "http://gateway.example/a2a/agent-1"
    card: Final[SnapshotConfig] = {
        "name": "Support",
        "description": "Answers billing questions",
        "protocolVersion": "1.0",
    }
    edited: Final = await RESOURCE.validate(
        "agent-1", LIVE, {"agent_card_params": dict(card) if url is None else {**card, "url": url}}, BASE_URL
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


def test_an_admin_reads_every_field_with_secrets_masked() -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=True, request_base_url=BASE_URL)
    assert shown == {
        **LIVE.config,
        "litellm_params": {"model": "a2a/support", "api_base": UPSTREAM, "api_key": REDACTED_BY_LITELM_STRING},
    }


def test_a_team_reader_sees_what_get_v1_agents_shows_a_non_admin() -> None:
    shown: Final = RESOURCE.redact("agent-1", LIVE.config, is_admin=False, request_base_url=BASE_URL)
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
