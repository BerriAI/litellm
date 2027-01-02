import hashlib
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Literal

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, object_value, string_value
from integration._support.database import read_rows
from integration._support.process import OwnedState, owned_proxy
from integration.spend._background_responses import (
    ONE_POLL_SECONDS,
    PRICE,
    PROMPT,
    background_routes,
    create_background_response,
    managed_rows,
    scripted_upstream,
)
from pydantic import JsonValue
from redis import Redis


def _counted_spend(tag: str) -> float:
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])) as cache:
        return float(cache.get(f"spend:tag:{tag}") or 0)


def _untracked_tag(tag: str) -> str:
    return f"{tag}-untracked"


def test_updating_an_unattached_budget_persists_its_limits(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        budget: Final = gateway.post("/budget/new", {"max_budget": 10, "rpm_limit": 20})
        budget_id: Final = string_value(budget["budget_id"])
        scenario.cleanups.callback(gateway.post, "/budget/delete", {"id": budget_id})
        updated: Final = gateway.post("/budget/update", {"budget_id": budget_id, "max_budget": 15, "rpm_limit": 30})
        assert (updated["budget_id"], updated["max_budget"], updated["rpm_limit"]) == (budget_id, 15, 30)
        assert read_rows(
            'SELECT max_budget, rpm_limit FROM "LiteLLM_BudgetTable" WHERE budget_id=%s', (budget_id,)
        ) == [{"max_budget": 15.0, "rpm_limit": 30}]


def _tagged_request(
    gateway: Gateway,
    model: str,
    tag: str,
    tag_source: Literal["body", "header", "root", "key"],
    text: str,
    *,
    key: str | None = None,
) -> httpx.Response:
    tags: Final[list[JsonValue]] = [_untracked_tag(tag), tag]
    body: Final[dict[str, JsonValue]] = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        **({"metadata": {"tags": tags}} if tag_source == "body" else {}),
        **({"tags": tags} if tag_source == "root" else {}),
    }
    headers: Final[dict[str, str]] = (
        {"x-litellm-tags": f"{_untracked_tag(tag)}, {tag}"} if tag_source == "header" else {}
    )
    request_key: Final[str | None] = key if tag_source == "key" else None
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        body,
        key=request_key,
        headers=headers,
    )


_TAG_SOURCES: Final = ("body", "header", "root", "key")
_TAG_SOURCE_IDS: Final = ("metadata-tag-list", "comma-separated-tag-header", "root-tag-list", "key-tag-list")


def test_spend_over_a_tag_max_budget_rejects_the_next_request(gateway: Gateway) -> None:
    tag: Final = f"tag-budget-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        gateway.post("/tag/new", {"name": tag, "max_budget": 0.0001})
        scenario.cleanups.callback(delete_tag)
        first: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag spend {tag}"}],
                "metadata": {"tags": [tag]},
            },
        )
        assert first.status_code == 200, first.text

        def rejection() -> int:
            return gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"tag budget probe {tag}"}],
                    "metadata": {"tags": [tag]},
                },
            ).status_code

        status: Final = eventually(rejection, lambda code: code != 200, seconds=70)
        assert status in (400, 422, 429), status
        blocked: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag budget probe {tag}"}],
                "metadata": {"tags": [tag]},
            },
        )
        assert "budget" in blocked.text.lower(), blocked.text
        control: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"untagged probe {tag}"}],
                "metadata": {"tags": [f"other-{tag}"]},
            },
        )
        assert control.status_code == 200, control.text


def test_tag_new_counts_spend_from_creation_not_before(gateway: Gateway) -> None:
    tag: Final = f"tag-created-late-{uuid.uuid4().hex}"

    earlier: Final = f"tag-created-early-{uuid.uuid4().hex}"

    def delete_tag(name: str) -> None:
        gateway.post("/tag/delete", {"name": name})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)

        gateway.post("/tag/new", {"name": earlier})
        scenario.cleanups.callback(delete_tag, earlier)

        def tagged(text: str, *tags: str) -> httpx.Response:
            return gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"{text} {uuid.uuid4().hex}"}],
                    "metadata": {"tags": [tag, *tags]},
                },
            )

        untracked: Final = tagged("spend before the tag exists", earlier)
        assert untracked.status_code == 200, untracked.text
        counted: Final = eventually(lambda: _counted_spend(earlier), lambda spend: spend > 0.0001, seconds=70)
        assert counted > 0.0001, counted
        gateway.post("/tag/new", {"name": tag, "max_budget": 0.0001})
        scenario.cleanups.callback(delete_tag, tag)
        admitted: Final = tagged("first request under the new budget")
        counter_after: Final = _counted_spend(tag)
        row_after: Final = read_rows('SELECT spend FROM "LiteLLM_TagTable" WHERE tag_name=%s', (tag,))
        assert admitted.status_code == 200, (
            f"{admitted.text} with the Redis counter at {counter_after!r} and the tag row at {row_after!r}"
        )
        blocked: Final = eventually(
            lambda: tagged("budget probe"), lambda response: response.status_code != 200, seconds=70
        )
        assert blocked.status_code == 422, blocked.text
        assert "budget" in blocked.text.lower(), blocked.text


def test_tag_new_admits_its_first_request_after_older_spend_is_written_to_the_database(gateway: Gateway) -> None:
    tag: Final = f"tag-created-late-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        key: Final = scenario.key()

        def tagged(text: str) -> httpx.Response:
            return gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"{text} {uuid.uuid4().hex}"}],
                    "metadata": {"tags": [tag]},
                },
                key=key,
            )

        untracked: Final = tagged("spend before the tag exists")
        assert untracked.status_code == 200, untracked.text
        gateway.post("/tag/new", {"name": tag, "max_budget": 0.0001})
        scenario.cleanups.callback(delete_tag)
        key_hash: Final = hashlib.sha256(key.encode()).hexdigest()
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=%s', (key_hash,)),
            lambda rows: float(str(rows[0]["spend"])) > 0,
            seconds=70,
        )
        admitted: Final = tagged("first request under the new budget")
        assert admitted.status_code == 200, admitted.text


@pytest.mark.parametrize("ledger", [False, True], ids=["queue", "ledger"])
def test_tags_created_while_earlier_requests_are_still_being_counted_start_from_zero(
    gateway: Gateway, tmp_path: Path, ledger: bool
) -> None:
    config: Final = tmp_path / "tag-race.yaml"
    settings: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    config.write_text(
        yaml.safe_dump(
            {**settings, "general_settings": {**settings["general_settings"], "use_spend_logs_ledger": ledger}}
        )
    )
    earlier: Final = f"tag-created-early-{uuid.uuid4().hex}"
    late_tags: Final = tuple(f"tag-created-late-{uuid.uuid4().hex}" for _ in range(40))

    def delete_tag(name: str) -> None:
        candidate.post("/tag/delete", {"name": name})

    with (
        owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.SHARED_WITH_WORKER) as candidate,
        candidate.scenario() as scenario,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        candidate.post("/tag/new", {"name": earlier})
        scenario.cleanups.callback(delete_tag, earlier)

        def tagged(*tags: str) -> httpx.Response:
            return candidate.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"tag creation race {uuid.uuid4().hex}"}],
                    "metadata": {"tags": list(tags)},
                },
            )

        def spend_then_create(tag: str) -> int:
            status: Final = tagged(earlier, tag).status_code
            candidate.post("/tag/new", {"name": tag, "max_budget": 0.0001})
            scenario.cleanups.callback(delete_tag, tag)
            return status

        assert tuple(pool.map(spend_then_create, late_tags)) == (200,) * len(late_tags)
        eventually(
            lambda: _counted_spend(earlier),
            lambda spend: spend == pytest.approx(0.4 * len(late_tags)),
            seconds=70,
        )
        assert {tag: spend for tag in late_tags if (spend := _counted_spend(tag))} == {}
        refused: Final = tuple(response.text for response in pool.map(tagged, late_tags) if response.status_code != 200)
        assert refused == ()


def test_tag_object_rpm_limit_rejects_the_second_request_across_keys(gateway: Gateway) -> None:
    tag: Final = f"tag-rpm-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        key_a: Final = scenario.key()
        key_b: Final = scenario.key()
        gateway.post("/tag/new", {"name": tag, "rpm_limit": 1})
        scenario.cleanups.callback(delete_tag)
        first: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag rpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key_a,
        )
        assert first.status_code == 200, first.text
        second: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag rpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key_b,
        )
        assert second.status_code == 429, second.text
        assert "tag" in second.text.lower(), second.text
        control: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"other tag rpm {tag}"}],
                "metadata": {"tags": [f"other-{tag}"]},
            },
            key=key_b,
        )
        assert control.status_code == 200, control.text


def test_tag_object_rpm_limit_is_shared_across_teams_organizations_and_users(gateway: Gateway) -> None:
    tag: Final = f"tag-rpm-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    def delete_organization(identity: str) -> None:
        deleted: Final = gateway.request("DELETE", "/organization/delete", {"organization_ids": [identity]})
        assert deleted.status_code == 200, deleted.text

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        org_a: Final = gateway.post("/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"})
        org_b: Final = gateway.post("/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"})
        org_a_id: Final = string_value(org_a["organization_id"])
        org_b_id: Final = string_value(org_b["organization_id"])
        scenario.cleanups.callback(delete_organization, org_a_id)
        scenario.cleanups.callback(delete_organization, org_b_id)
        team_a: Final = scenario.team(organization_id=org_a_id)
        team_b: Final = scenario.team(organization_id=org_b_id)
        user_1: Final = scenario.user()
        user_2: Final = scenario.user()
        key_team_a: Final = scenario.key(team_id=team_a)
        key_team_b: Final = scenario.key(team_id=team_b)
        key_user_1: Final = scenario.key(user_id=user_1)
        key_user_2: Final = scenario.key(user_id=user_2)
        gateway.post("/tag/new", {"name": tag, "rpm_limit": 3})
        scenario.cleanups.callback(delete_tag)

        def tagged_request(key: str, request_tag: str) -> httpx.Response:
            return gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"tag rpm {request_tag}"}],
                    "metadata": {"tags": [request_tag]},
                },
                key=key,
            )

        for scoped_key in (key_team_a, key_team_b, key_user_1):
            admitted: Final = tagged_request(scoped_key, tag)
            assert admitted.status_code == 200, admitted.text
        blocked: Final = tagged_request(key_user_2, tag)
        assert blocked.status_code == 429, blocked.text
        assert "tag" in blocked.text.lower(), blocked.text
        control: Final = tagged_request(key_user_2, f"other-{tag}")
        assert control.status_code == 200, control.text


def test_tag_object_tpm_limit_rejects_the_next_request_once_tokens_are_charged(gateway: Gateway) -> None:
    tag: Final = f"tag-tpm-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        key: Final = scenario.key()
        gateway.post("/tag/new", {"name": tag, "tpm_limit": 39})
        scenario.cleanups.callback(delete_tag)
        first: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag tpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key,
        )
        assert first.status_code == 200, first.text

        with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])) as cache:
            charged: Final = eventually(
                lambda: int(cache.get(f"{{tag:{tag}}}:tokens") or 0),
                lambda tokens: tokens >= 40,
                seconds=70,
            )
        assert charged >= 40, charged
        second: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag tpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key,
        )
        assert second.status_code == 429, second.text
        assert "tag" in second.text.lower(), second.text
        assert "token" in second.text.lower(), second.text
        control: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"other tag tpm {tag}"}],
                "metadata": {"tags": [f"other-{tag}"]},
            },
            key=key,
        )
        assert control.status_code == 200, control.text


def test_key_tag_rpm_limit_rejects_the_second_request_carrying_that_tag(gateway: Gateway) -> None:
    tag: Final = f"tag-rpm-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        key: Final = scenario.key(metadata={"tag_rpm_limit": {tag: 1}})
        first: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag rpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key,
        )
        assert first.status_code == 200, first.text
        second: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag rpm {tag}"}],
                "metadata": {"tags": [tag]},
            },
            key=key,
        )
        assert second.status_code == 429, second.text
        assert "rpm" in second.text.lower() or "rate" in second.text.lower(), second.text
        control: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"other tag rpm {tag}"}],
                "metadata": {"tags": [f"other-{tag}"]},
            },
            key=key,
        )
        assert control.status_code == 200, control.text


def test_tag_budget_duration_resets_spend_and_unblocks_the_tag(gateway: Gateway, tmp_path: Path) -> None:
    tag: Final = f"tag-reset-{uuid.uuid4().hex}"
    with (
        owned_proxy(
            gateway,
            tmp_path,
            {"PROXY_BUDGET_RESCHEDULER_MIN_TIME": "2", "PROXY_BUDGET_RESCHEDULER_MAX_TIME": "3"},
        ) as candidate,
        candidate.scenario() as scenario,
    ):

        def delete_tag() -> None:
            candidate.post("/tag/delete", {"name": tag})

        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        candidate.post("/tag/new", {"name": tag, "max_budget": 0.0001, "budget_duration": "5s"})
        scenario.cleanups.callback(delete_tag)
        first: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag spend {tag}"}],
                "metadata": {"tags": [tag]},
            },
        )
        assert first.status_code == 200, first.text

        def rejection() -> int:
            return candidate.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"tag reset probe {tag}"}],
                    "metadata": {"tags": [tag]},
                },
            ).status_code

        status: Final = eventually(rejection, lambda code: code != 200, seconds=70)
        assert status in (400, 422, 429), status
        blocked: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"tag reset probe {tag}"}],
                "metadata": {"tags": [tag]},
            },
        )
        assert "budget" in blocked.text.lower(), blocked.text
        recovered: Final = eventually(rejection, lambda code: code == 200, seconds=70)
        assert recovered == 200, recovered


@pytest.mark.parametrize("tag_source", _TAG_SOURCES, ids=_TAG_SOURCE_IDS)
def test_tag_budget_update_invalidates_blocked_request(
    gateway: Gateway,
    tag_source: Literal["body", "header", "root", "key"],
) -> None:
    tag: Final = f"tag-budget-update-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        tag_key: Final = scenario.key(metadata={"tags": [_untracked_tag(tag), tag]}) if tag_source == "key" else None
        gateway.post("/tag/new", {"name": tag, "max_budget": 0.0001})
        scenario.cleanups.callback(delete_tag)
        first: Final = _tagged_request(gateway, model, tag, tag_source, f"tag budget update {tag}", key=tag_key)
        assert first.status_code == 200, first.text

        def blocked_response() -> httpx.Response:
            return _tagged_request(gateway, model, tag, tag_source, f"tag budget blocked {tag}", key=tag_key)

        blocked: Final = eventually(blocked_response, lambda response: response.status_code != 200, seconds=70)
        assert blocked.status_code == 422, blocked.text
        assert "budget" in blocked.text.lower(), blocked.text
        updated: Final = gateway.request("POST", "/tag/update", {"name": tag, "max_budget": 100})
        assert updated.status_code == 200, updated.text
        restored: Final = _tagged_request(gateway, model, tag, tag_source, f"tag budget restored {tag}", key=tag_key)
        assert restored.status_code == 200, restored.text


@pytest.mark.parametrize("tag_source", _TAG_SOURCES, ids=_TAG_SOURCE_IDS)
def test_tag_rpm_update_invalidates_cached_limit(
    gateway: Gateway,
    tag_source: Literal["body", "header", "root", "key"],
) -> None:
    tag: Final = f"tag-rpm-update-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        tag_key: Final = scenario.key(metadata={"tags": [_untracked_tag(tag), tag]}) if tag_source == "key" else None
        gateway.post("/tag/new", {"name": tag, "rpm_limit": 100})
        scenario.cleanups.callback(delete_tag)
        first: Final = _tagged_request(gateway, model, tag, tag_source, f"tag rpm first {tag}", key=tag_key)
        assert first.status_code == 200, first.text
        second: Final = _tagged_request(gateway, model, tag, tag_source, f"tag rpm second {tag}", key=tag_key)
        assert second.status_code == 200, second.text
        updated: Final = gateway.request("POST", "/tag/update", {"name": tag, "rpm_limit": 1})
        assert updated.status_code == 200, updated.text
        blocked: Final = _tagged_request(gateway, model, tag, tag_source, f"tag rpm blocked {tag}", key=tag_key)
        assert blocked.status_code == 429, blocked.text
        assert tag in blocked.text, blocked.text


def test_tag_budget_duration_can_be_cleared_and_limits_are_read_back(gateway: Gateway) -> None:
    tag: Final = f"tag-budget-duration-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.post("/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        gateway.post(
            "/tag/new",
            {"name": tag, "max_budget": 100, "rpm_limit": 100, "budget_duration": "30d"},
        )
        scenario.cleanups.callback(delete_tag)
        first: Final = _tagged_request(gateway, model, tag, "body", f"tag duration first {tag}")
        assert first.status_code == 200, first.text
        updated: Final = gateway.request(
            "POST",
            "/tag/update",
            {"name": tag, "budget_duration": None, "rpm_limit": 1},
        )
        assert updated.status_code == 200, updated.text
        blocked: Final = _tagged_request(gateway, model, tag, "body", f"tag duration blocked {tag}")
        assert blocked.status_code == 429, blocked.text
        assert tag in blocked.text, blocked.text

        info_response: Final = gateway.request("POST", "/tag/info", {"names": [tag]})
        assert info_response.status_code == 200, info_response.text
        tag_info: Final = object_value(info_response.json())[tag]
        budget_info: Final = object_value(object_value(tag_info)["litellm_budget_table"])
        assert {
            "max_budget": budget_info["max_budget"],
            "rpm_limit": budget_info["rpm_limit"],
            "budget_duration": budget_info["budget_duration"],
            "budget_reset_at": budget_info["budget_reset_at"],
        } == {"max_budget": 100, "rpm_limit": 1, "budget_duration": None, "budget_reset_at": None}, info_response.text

        tag_rows: Final = read_rows('SELECT budget_id FROM "LiteLLM_TagTable" WHERE tag_name = %s', (tag,))
        assert len(tag_rows) == 1, tag_rows
        budget_rows: Final = read_rows(
            'SELECT max_budget, rpm_limit, budget_duration, budget_reset_at FROM "LiteLLM_BudgetTable" '
            "WHERE budget_id = %s",
            (str(tag_rows[0]["budget_id"]),),
        )
        assert budget_rows == [{"max_budget": 100, "rpm_limit": 1, "budget_duration": None, "budget_reset_at": None}], (
            budget_rows
        )


@pytest.mark.parametrize("tag_source", _TAG_SOURCES, ids=_TAG_SOURCE_IDS)
def test_tag_delete_evicts_blocked_limit(
    gateway: Gateway,
    tag_source: Literal["body", "header", "root", "key"],
) -> None:
    tag: Final = f"tag-delete-cache-{uuid.uuid4().hex}"

    def delete_tag() -> None:
        gateway.request("POST", "/tag/delete", {"name": tag})

    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.01, output_cost_per_token=0.01)
        tag_key: Final = scenario.key(metadata={"tags": [_untracked_tag(tag), tag]}) if tag_source == "key" else None
        created: Final = gateway.request("POST", "/tag/new", {"name": tag, "rpm_limit": 1})
        assert created.status_code == 200, created.text
        scenario.cleanups.callback(delete_tag)
        first: Final = _tagged_request(gateway, model, tag, tag_source, f"tag delete first {tag}", key=tag_key)
        assert first.status_code == 200, first.text
        blocked: Final = _tagged_request(gateway, model, tag, tag_source, f"tag delete blocked {tag}", key=tag_key)
        assert blocked.status_code == 429, blocked.text

        deleted: Final = gateway.request("POST", "/tag/delete", {"name": tag})
        assert deleted.status_code == 200, deleted.text
        restored: Final = _tagged_request(gateway, model, tag, tag_source, f"tag deleted {tag}", key=tag_key)
        assert restored.status_code == 200, restored.text
        tag_rows: Final = read_rows('SELECT tag_name FROM "LiteLLM_TagTable" WHERE tag_name = %s', (tag,))
        assert tag_rows == [], tag_rows


def test_tag_info_returns_404_for_deleted_tag(gateway: Gateway) -> None:
    tag: Final = f"tag-info-deleted-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:

        def delete_tag() -> None:
            gateway.request("POST", "/tag/delete", {"name": tag})

        created: Final = gateway.request("POST", "/tag/new", {"name": tag})
        assert created.status_code == 200, created.text
        scenario.cleanups.callback(delete_tag)
        deleted: Final = gateway.request("POST", "/tag/delete", {"name": tag})
        assert deleted.status_code == 200, deleted.text
        missing: Final = gateway.request("POST", "/tag/info", {"names": [tag]})
        assert missing.status_code == 404, missing.text
        assert missing.text == f"""{{"detail":"Tags not found: ['{tag}']"}}""", missing.text


def test_tag_partial_update_keeps_description_and_models(gateway: Gateway) -> None:
    tag: Final = f"tag-partial-update-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        gateway.post(
            "/tag/new",
            {"name": tag, "description": "description", "models": [model]},
        )

        def delete_tag() -> None:
            gateway.post("/tag/delete", {"name": tag})

        scenario.cleanups.callback(delete_tag)
        updated: Final = gateway.request(
            "POST",
            "/tag/update",
            {"name": tag, "max_budget": 5},
        )
        assert updated.status_code == 200, updated.text
        info: Final = gateway.request("POST", "/tag/info", {"names": [tag]})
        assert info.status_code == 200, info.text
        tag_info: Final = object_value(info.json())[tag]
        assert {
            "description": object_value(tag_info)["description"],
            "models": object_value(tag_info)["models"],
        } == {"description": "description", "models": [model]}, info.text


@pytest.mark.timeout(300)
def test_a_tag_created_while_a_customer_organizations_background_response_runs_is_charged_when_it_finishes(
    gateway: Gateway,
) -> None:
    tag: Final = f"tag-created-mid-job-{uuid.uuid4().hex}"
    organization: Final = f"tag-mid-job-org-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        upstream: Final = scripted_upstream(scenario, background_routes("queued"))
        key: Final = scenario.key(metadata={"customer_org_id": organization})
        scenario.cleanups.callback(
            gateway.request,
            "DELETE",
            f"/management/v1/customer_organizations/{organization}",
            params={"cascade": "true"},
        )
        response_id: Final = create_background_response(
            scenario,
            key,
            upstream.model,
            body={
                "model": upstream.model,
                "input": PROMPT,
                "background": True,
                "store": False,
                "litellm_metadata": {"tags": [tag]},
            },
            headers={"x-litellm-customer-org-alias": organization},
        )
        gateway.post("/tag/new", {"name": tag})
        scenario.cleanups.callback(gateway.post, "/tag/delete", {"name": tag})
        assert [row["status"] for row in managed_rows(response_id)] == ["queued"], (
            "the tag must exist before the job ends"
        )
        upstream.script(background_routes("completed"))
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_TagTable" WHERE tag_name=%s', (tag,)),
            lambda rows: [float(row["spend"]) for row in rows] == [pytest.approx(PRICE)],
            seconds=ONE_POLL_SECONDS + 70,
        )
