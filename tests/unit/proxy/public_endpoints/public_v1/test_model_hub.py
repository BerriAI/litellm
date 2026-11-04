from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import litellm
from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.proxy_server import app, proxy_config
from litellm.types.router import DeploymentTypedDict, ModelGroupInfo
from tests._master_key import MASTER_KEY
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

client = TestClient(app)

MODEL_HUB_PATH = "/public/v1/model_hub"
LEGACY_MODEL_HUB_PATH = "/public/model_hub"


@dataclass(frozen=True)
class _FakeRouter:
    """Stands in for the running Router: `_get_model_group_info` only ever asks it these."""

    infos: Mapping[str, ModelGroupInfo]
    model_group_alias: Mapping[str, str] = MappingProxyType({})
    team_model_to_deployment_indices: Mapping[tuple[str, str], Sequence[int]] = MappingProxyType({})

    def get_model_group_info(self, model_group: str, team_id: str | None = None) -> ModelGroupInfo | None:
        return self.infos.get(model_group)

    def get_model_list_of_routed_group(self, model_group: str, team_id: str | None = None) -> list[DeploymentTypedDict]:
        return []

    def get_model_ids(self, model_name: str) -> tuple[str, ...]:
        return (f"{model_name}-deployment",) if model_name in self.infos else ()


def _info(
    name: str,
    *,
    mode: str = "chat",
    providers: Sequence[str] = ("openai",),
    **overrides: object,
) -> ModelGroupInfo:
    return ModelGroupInfo(model_group=name, mode=mode, providers=list(providers), **overrides)


def _publish(monkeypatch, infos: Sequence[ModelGroupInfo], prisma_client: object | None = None) -> None:
    monkeypatch.setattr(litellm, "public_model_groups", [info.model_group for info in infos])
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        route_entry_points_to_stubs(_FakeRouter(infos=MappingProxyType({info.model_group: info for info in infos}))),
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)


def _named(count: int, **overrides: object) -> Sequence[ModelGroupInfo]:
    return tuple(_info(f"model-{index:03d}", **overrides) for index in range(count))


def _get(query: str = "", **kwargs):
    suffix = f"?{query}" if query else ""
    return client.get(f"{MODEL_HUB_PATH}{suffix}", **kwargs)


def _groups(response) -> list[str]:
    return [row["model_group"] for row in response.json()["data"]]


def _health_check(
    model_name: str,
    status: str = "healthy",
    *,
    model_id: str | None = None,
    checked_at: datetime = datetime(2026, 8, 1, 9, 30, tzinfo=timezone.utc),
):
    check = MagicMock()
    check.model_name = model_name
    check.model_id = model_id
    check.status = status
    check.response_time_ms = 12.5
    check.checked_at = checked_at
    return check


def _recording_prisma(checks: Sequence[object] = ()):
    """A prisma client whose only exercised call is the health-check read, recorded for assertions."""
    read = AsyncMock(return_value=list(checks))
    prisma_client = MagicMock()
    prisma_client.get_latest_health_checks_for_models = read
    return prisma_client, read


def _asked_about(read) -> list[str]:
    return list(read.call_args.args[0]) if read.call_args.args else list(read.call_args.kwargs["model_names"])


def test_the_route_is_registered_as_a_public_route():
    """`public_routes` membership is an exact-string check, so the path has to match literally."""
    assert MODEL_HUB_PATH in LiteLLMRoutes.public_routes.value


def test_a_page_slices_the_published_model_groups(monkeypatch):
    _publish(monkeypatch, _named(120))

    response = _get("page=2&page_size=25")

    assert response.status_code == 200, response.text
    assert _groups(response) == [f"model-{index:03d}" for index in range(25, 50)]
    assert response.json()["meta"] == {"total_count": 120, "page": 2, "page_size": 25, "total_pages": 5}


def test_every_page_link_resolves_to_the_page_it_names(monkeypatch):
    _publish(monkeypatch, _named(120))

    links = _get("page=2&page_size=25").json()["links"]

    assert client.get(links["first"]).json()["meta"]["page"] == 1
    assert client.get(links["prev"]).json()["meta"]["page"] == 1
    assert client.get(links["self"]).json()["meta"]["page"] == 2
    assert client.get(links["next"]).json()["meta"]["page"] == 3
    assert client.get(links["last"]).json()["meta"]["page"] == 5


def test_total_count_counts_the_whole_match_set_not_the_page(monkeypatch):
    _publish(monkeypatch, (*_named(30), _info("embedder-1", mode="embedding")))

    response = _get("filter[mode]=chat&page_size=5")

    assert len(response.json()["data"]) == 5
    assert response.json()["meta"]["total_count"] == 30


def test_health_is_resolved_only_for_the_rows_on_the_page(monkeypatch):
    """The bug this endpoint exists to fix: enriching before slicing costs the whole collection.

    An enrich-then-slice implementation asks about all 200 model groups here, not the 10 served.
    """
    prisma_client, read = _recording_prisma()
    _publish(monkeypatch, _named(200), prisma_client=prisma_client)

    response = _get("page=1&page_size=10")

    assert len(response.json()["data"]) == 10
    assert _asked_about(read) == [f"model-{index:03d}" for index in range(10)]


def test_health_is_asked_about_the_second_page_not_the_first(monkeypatch):
    prisma_client, read = _recording_prisma()
    _publish(monkeypatch, _named(200), prisma_client=prisma_client)

    _get("page=4&page_size=10")

    assert _asked_about(read) == [f"model-{index:03d}" for index in range(30, 40)]


def test_the_latest_health_check_lands_on_its_row(monkeypatch):
    prisma_client, _ = _recording_prisma([_health_check("model-001", status="unhealthy")])
    _publish(monkeypatch, _named(3), prisma_client=prisma_client)

    rows = {row["model_group"]: row for row in _get().json()["data"]}

    assert rows["model-001"]["health_status"] == "unhealthy"
    assert rows["model-001"]["health_response_time"] == 12.5
    assert rows["model-001"]["health_checked_at"] == "2026-08-01T09:30:00+00:00"
    assert rows["model-000"]["health_status"] is None


def test_a_stale_row_sorting_after_the_fresh_one_does_not_speak_for_the_group(monkeypatch):
    """The read orders by model_id with NULL last; that order used to pick the group's health."""
    fresh = _health_check(
        "model-001", model_id="model-001-deployment", checked_at=datetime(2026, 10, 16, 11, 10, tzinfo=timezone.utc)
    )
    stale = _health_check("model-001", status="unhealthy", checked_at=datetime(2026, 9, 4, 11, 20, tzinfo=timezone.utc))
    prisma_client, _ = _recording_prisma([fresh, stale])
    _publish(monkeypatch, _named(3), prisma_client=prisma_client)

    rows = {row["model_group"]: row for row in _get().json()["data"]}

    assert rows["model-001"]["health_status"] == "healthy"
    assert rows["model-001"]["health_checked_at"] == "2026-10-16T11:10:00+00:00"


@pytest.mark.parametrize("retired_status,active_status", [("unhealthy", "healthy"), ("healthy", "unhealthy")])
@pytest.mark.parametrize("retired_hour", [10, 12], ids=["older-retired-check", "newer-retired-check"])
def test_retired_deployment_cannot_override_active_health(
    monkeypatch: pytest.MonkeyPatch, retired_status: str, active_status: str, retired_hour: int
) -> None:
    active: Final = _health_check(
        "model-001",
        status=active_status,
        model_id="model-001-deployment",
        checked_at=datetime(2026, 10, 16, 11, 10, tzinfo=timezone.utc),
    )
    retired: Final = _health_check(
        "model-001",
        status=retired_status,
        model_id="retired-deployment",
        checked_at=datetime(2026, 10, 16, retired_hour, 0, tzinfo=timezone.utc),
    )
    prisma_client, _ = _recording_prisma((active, retired))
    _publish(monkeypatch, _named(3), prisma_client=prisma_client)

    rows: Final = {row["model_group"]: row for row in _get().json()["data"]}

    assert rows["model-001"]["health_status"] == active_status
    assert rows["model-001"]["health_checked_at"] == "2026-10-16T11:10:00+00:00"


def test_a_health_read_that_returns_nothing_still_serves_the_page(monkeypatch):
    prisma_client, read = _recording_prisma()
    read.return_value = []
    _publish(monkeypatch, _named(3), prisma_client=prisma_client)

    response = _get()

    assert response.status_code == 200, response.text
    assert _groups(response) == ["model-000", "model-001", "model-002"]


def test_rows_are_alphabetical_by_default(monkeypatch):
    _publish(monkeypatch, (_info("zeta"), _info("alpha"), _info("mid")))

    assert _groups(_get()) == ["alpha", "mid", "zeta"]


def test_a_descending_sort_reverses_the_order(monkeypatch):
    _publish(monkeypatch, (_info("zeta"), _info("alpha"), _info("mid")))

    assert _groups(_get("sort=-model_group")) == ["zeta", "mid", "alpha"]


def test_sorting_by_a_numeric_field_puts_the_unset_ones_last_in_both_directions(monkeypatch):
    _publish(
        monkeypatch,
        (
            _info("cheap", input_cost_per_token=0.000001),
            _info("unpriced"),
            _info("dear", input_cost_per_token=0.00003),
        ),
    )

    assert _groups(_get("sort=input_cost_per_token")) == ["cheap", "dear", "unpriced"]
    assert _groups(_get("sort=-input_cost_per_token")) == ["dear", "cheap", "unpriced"]


def test_an_undeclared_sort_field_is_a_problem_naming_the_allowed_fields(monkeypatch):
    _publish(monkeypatch, _named(3))

    response = _get("sort=health_status")

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert "health_status" in body["detail"]
    assert body["allowed"] == [
        "input_cost_per_token",
        "max_input_tokens",
        "max_output_tokens",
        "mode",
        "model_group",
        "output_cost_per_token",
        "providers",
        "rpm",
        "tpm",
    ]


def test_a_repeated_sort_field_is_rejected_rather_than_sorted_twice(monkeypatch):
    """The route is unauthenticated and sorts in memory once per key, so an unbounded
    key list is CPU any caller can spend."""
    _publish(monkeypatch, _named(3))

    response = _get("sort=model_group,model_group")

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["type"] == "urn:litellm:error:duplicate-sort-field"


def test_an_unknown_query_parameter_is_a_problem_outside_management_v1(monkeypatch):
    """The `ManagementProblem` handler is registered on the app, not on the `/management/v1` prefix."""
    _publish(monkeypatch, _named(3))

    response = _get("limit=10")

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/problem+json")
    assert "limit" in response.json()["detail"]


def test_a_repeated_query_parameter_is_rejected(monkeypatch):
    _publish(monkeypatch, _named(3))

    response = _get("page=1&page=99")

    assert response.status_code == 400
    assert "page" in response.json()["detail"]


def test_a_mode_filter_narrows_the_list(monkeypatch):
    _publish(monkeypatch, (_info("chatter"), _info("embedder", mode="embedding")))

    assert _groups(_get("filter[mode]=embedding")) == ["embedder"]
    assert _groups(_get("filter[mode][in]=chat,embedding")) == ["chatter", "embedder"]


def test_a_provider_filter_matches_a_model_group_serving_that_provider(monkeypatch):
    _publish(
        monkeypatch,
        (
            _info("openai-only"),
            _info("mixed", providers=["azure", "bedrock"]),
        ),
    )

    assert _groups(_get("filter[providers][contains]=bedrock")) == ["mixed"]
    assert _groups(_get("filter[providers][contains]=openai")) == ["openai-only"]
    assert _groups(_get("filter[providers][contains]=e, b")) == []


def test_the_search_matches_model_group_names_case_insensitively(monkeypatch):
    _publish(monkeypatch, (_info("gpt-4o"), _info("claude-opus"), _info("GPT-5")))

    assert _groups(_get("q=gpt")) == ["GPT-5", "gpt-4o"]


@pytest.fixture
def guarded(monkeypatch):
    """A proxy with a master key set, so anything but a public route would demand credentials."""
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})


def test_an_unauthenticated_caller_is_served(monkeypatch, guarded):
    _publish(monkeypatch, _named(2))

    response = _get()

    assert response.status_code == 200, response.text
    assert len(response.json()["data"]) == 2


def test_a_bad_api_key_does_not_turn_a_public_route_into_a_401(monkeypatch, guarded):
    _publish(monkeypatch, _named(2))

    response = _get(headers={"Authorization": "Bearer sk-definitely-not-a-real-key"})

    assert response.status_code == 200, response.text
    assert len(response.json()["data"]) == 2


def test_no_published_model_groups_yields_an_empty_but_coherent_envelope(monkeypatch):
    _publish(monkeypatch, ())
    monkeypatch.setattr(litellm, "public_model_groups", None)

    response = _get()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data"] == []
    assert body["meta"] == {"total_count": 0, "page": 1, "page_size": 50, "total_pages": 0}
    assert body["links"]["first"].endswith("page=1")
    assert body["links"]["last"].endswith("page=1")
    assert body["links"]["next"] is None
    assert body["links"]["prev"] is None


def test_no_router_answers_with_a_problem_rather_than_the_openai_error_shape(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)

    response = _get()

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["type"] == "urn:litellm:error:no-llm-router"


def test_an_unexpected_router_failure_answers_as_a_problem_not_the_openai_error_shape(monkeypatch):
    class _Exploding:
        team_model_to_deployment_indices: Final[Mapping[tuple[str, str], Sequence[int]]] = MappingProxyType({})

        def get_model_group_info(self, model_group: str, team_id: str | None = None) -> ModelGroupInfo:
            raise RuntimeError("router blew up")

    monkeypatch.setattr(litellm, "public_model_groups", ["boom"])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", route_entry_points_to_stubs(_Exploding()))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)

    response = _get()

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["type"] == "urn:litellm:error:internal-server-error"


@pytest.mark.parametrize("query", ["", "page=1&page_size=2"])
def test_the_endpoint_it_supersedes_still_answers_with_its_bare_array(monkeypatch, query: str):
    """`/public/model_hub` is what the shipped UI calls; this PR must not move it at all."""
    _publish(monkeypatch, _named(3))
    suffix = f"?{query}" if query else ""

    response = client.get(f"{LEGACY_MODEL_HUB_PATH}{suffix}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body, list)
    assert [row["model_group"] for row in body] == ["model-000", "model-001", "model-002"]


FACET_PATHS = ("providers", "modes", "features")


def _facet(name: str, query: str = ""):
    suffix = f"?{query}" if query else ""
    return client.get(f"{MODEL_HUB_PATH}/{name}{suffix}")


def test_providers_filter_accepts_several_providers_at_once(monkeypatch):
    """The hub's provider control is a multi-select, so the route has to OR the values."""
    _publish(
        monkeypatch,
        (
            _info("gpt-4", providers=("openai",)),
            _info("claude", providers=("anthropic",)),
            _info("mistral-large", providers=("mistral",)),
            _info("router", providers=("openai", "anthropic")),
        ),
    )

    response = _get("filter[providers][in]=openai,anthropic")

    assert response.status_code == 200, response.text
    assert sorted(_groups(response)) == ["claude", "gpt-4", "router"]


def test_features_filter_matches_a_model_with_any_of_the_named_features(monkeypatch):
    """Selecting two features widens the result set, the way the hub's multi-select always did."""
    _publish(
        monkeypatch,
        (
            _info("sees", supports_vision=True),
            _info("calls", supports_function_calling=True),
            _info("both", supports_vision=True, supports_function_calling=True),
            _info("plain"),
        ),
    )

    response = _get("filter[features][in]=vision,function_calling")

    assert response.status_code == 200, response.text
    assert sorted(_groups(response)) == ["both", "calls", "sees"]


def test_a_single_feature_filter_selects_only_models_with_it(monkeypatch):
    _publish(
        monkeypatch, (_info("sees", supports_vision=True), _info("plain"), _info("reasons", supports_reasoning=True))
    )

    assert _groups(_get("filter[features][in]=vision")) == ["sees"]
    assert _groups(_get("filter[features][in]=reasoning")) == ["reasons"]


def test_providers_and_limits_are_sortable(monkeypatch):
    """The hub sorted on these columns before it paged; they stay sortable now that the route orders."""
    _publish(
        monkeypatch,
        (
            _info("b-model", providers=("mistral",), rpm=10),
            _info("a-model", providers=("anthropic",), rpm=30),
            _info("c-model", providers=("openai",), rpm=20),
        ),
    )

    assert _groups(_get("sort=providers")) == ["a-model", "b-model", "c-model"]
    assert _groups(_get("sort=-rpm")) == ["a-model", "c-model", "b-model"]


@pytest.mark.parametrize("facet", FACET_PATHS)
def test_a_facet_serves_the_distinct_values_of_its_column(monkeypatch, facet):
    _publish(
        monkeypatch,
        (
            _info("a", providers=("openai",), mode="chat", supports_vision=True),
            _info("b", providers=("anthropic", "openai"), mode="embedding", supports_vision=True),
            _info("c", providers=("mistral",), mode="chat"),
        ),
    )

    response = _facet(facet)

    assert response.status_code == 200, response.text
    assert (
        response.json()["data"]
        == {
            "providers": ["anthropic", "mistral", "openai"],
            "modes": ["chat", "embedding"],
            "features": ["vision"],
        }[facet]
    )


def test_a_facet_offers_only_values_the_table_can_show(monkeypatch):
    """Section 12's reason for hanging facets off the resource: the dropdown matches the filtered table."""
    _publish(
        monkeypatch,
        (
            _info("chat-openai", providers=("openai",), mode="chat"),
            _info("embed-cohere", providers=("cohere",), mode="embedding"),
        ),
    )

    assert _facet("providers", "filter[mode][in]=chat").json()["data"] == ["openai"]
    assert _facet("providers", "q=embed").json()["data"] == ["cohere"]


def test_a_facet_pages_and_reports_whether_more_remain(monkeypatch):
    _publish(monkeypatch, tuple(_info(f"m-{index}", providers=(f"p-{index:02d}",)) for index in range(5)))

    first = _facet("providers", "page_size=2")
    last = _facet("providers", "page=3&page_size=2")

    assert first.json()["data"] == ["p-00", "p-01"]
    assert first.json()["meta"] == {"page": 1, "page_size": 2, "has_more": True}
    assert last.json()["data"] == ["p-04"]
    assert last.json()["meta"]["has_more"] is False


def test_a_facet_rejects_a_sort_it_does_not_offer(monkeypatch):
    """Facet values are always ascending, so `sort` is not part of the facet contract."""
    _publish(monkeypatch, _named(3))

    response = _facet("providers", "sort=-providers")

    assert response.status_code == 400
    assert response.json()["type"].endswith("unknown-query-parameter")


@pytest.mark.parametrize("facet", FACET_PATHS)
def test_a_facet_is_reachable_without_a_key(facet):
    assert f"{MODEL_HUB_PATH}/{facet}" in LiteLLMRoutes.public_routes.value


PASS_THROUGH_TARGET = "https://nlp.internal.example/v1"


def _configure_pass_throughs(monkeypatch, *endpoints: Mapping[str, object]) -> None:
    """Pass-through endpoints as the config sync publishes them into the in-memory settings store."""
    monkeypatch.setitem(
        proxy_config.settings,
        "pass_through_endpoints",
        [{"target": PASS_THROUGH_TARGET, **endpoint} for endpoint in endpoints],
    )


def _pass_through_row(model_group: str, path: str, methods: list[str] | None = None) -> dict[str, object]:
    return {
        **ModelGroupInfo(model_group=model_group, providers=[], mode="passthrough").model_dump(mode="json"),
        "is_public_model_group": True,
        "custom_tags": None,
        "custom_metadata": None,
        "supports_background_chat": False,
        "health_status": None,
        "health_response_time": None,
        "health_checked_at": None,
        "pass_through_path": path,
        "pass_through_methods": methods,
    }


def test_a_pass_through_endpoint_opted_into_the_hub_is_listed_under_its_display_name(monkeypatch: pytest.MonkeyPatch):
    _publish(monkeypatch, (_info("gpt-4o"),))
    _configure_pass_throughs(
        monkeypatch,
        {"path": "/clinical-ner", "display_name": "Clinical NER", "show_in_model_hub": True},
        {"path": "/kept-private", "display_name": "Kept private", "show_in_model_hub": False},
        {"path": "/unnamed-tagger", "show_in_model_hub": True},
        {"path": "/default-hidden"},
    )

    response = _get()

    assert response.status_code == 200, response.text
    assert _groups(response) == ["/unnamed-tagger", "Clinical NER", "gpt-4o"]
    assert response.json()["data"][:2] == [
        _pass_through_row("/unnamed-tagger", "/unnamed-tagger"),
        _pass_through_row("Clinical NER", "/clinical-ner"),
    ]


@pytest.mark.parametrize("route", [MODEL_HUB_PATH, LEGACY_MODEL_HUB_PATH])
@pytest.mark.parametrize("invalid", [None, "invalid", 17, [], {}, {"path": "/missing-target"}])
def test_invalid_pass_through_entries_do_not_hide_valid_hub_rows(monkeypatch: pytest.MonkeyPatch, route, invalid):
    _publish(monkeypatch, ())
    monkeypatch.setitem(
        proxy_config.settings,
        "pass_through_endpoints",
        [
            {"path": "/first", "target": PASS_THROUGH_TARGET, "show_in_model_hub": True},
            invalid,
            {"path": "/last", "target": PASS_THROUGH_TARGET, "show_in_model_hub": True},
        ],
    )

    response = client.get(route)

    assert response.status_code == 200, response.text
    rows = response.json()["data"] if route == MODEL_HUB_PATH else response.json()
    assert rows == [_pass_through_row("/first", "/first"), _pass_through_row("/last", "/last")]


def test_a_pass_through_row_carries_the_methods_its_route_accepts(monkeypatch: pytest.MonkeyPatch):
    _publish(monkeypatch, (_info("gpt-4o"),))
    _configure_pass_throughs(
        monkeypatch, {"path": "/catalog", "display_name": "Catalog", "show_in_model_hub": True, "methods": ["GET"]}
    )

    response = _get()

    assert response.status_code == 200, response.text
    assert response.json()["data"][0] == _pass_through_row("Catalog", "/catalog", methods=["GET"])


def test_a_pass_through_row_is_filterable_by_its_mode_and_offered_by_the_modes_facet(monkeypatch: pytest.MonkeyPatch):
    _publish(monkeypatch, (_info("gpt-4o"), _info("embedder", mode="embedding")))
    _configure_pass_throughs(
        monkeypatch, {"path": "/clinical-ner", "display_name": "Clinical NER", "show_in_model_hub": True}
    )

    assert _groups(_get("filter[mode]=passthrough")) == ["Clinical NER"]
    assert _groups(_get("filter[mode]=chat")) == ["gpt-4o"]
    assert _facet("modes").json()["data"] == ["chat", "embedding", "passthrough"]


def test_a_pass_through_endpoint_is_listed_even_when_no_model_group_is_published(monkeypatch: pytest.MonkeyPatch):
    _publish(monkeypatch, ())
    monkeypatch.setattr(litellm, "public_model_groups", None)
    _configure_pass_throughs(
        monkeypatch, {"path": "/clinical-ner", "display_name": "Clinical NER", "show_in_model_hub": True}
    )

    response = _get()

    assert response.status_code == 200, response.text
    assert response.json()["data"] == [_pass_through_row("Clinical NER", "/clinical-ner")]


def test_a_pass_through_named_like_a_model_does_not_borrow_its_health(monkeypatch: pytest.MonkeyPatch):
    prisma_client, read = _recording_prisma([_health_check("gpt-4o", status="unhealthy")])
    prisma_client.get_all_latest_health_checks = AsyncMock(return_value=[_health_check("gpt-4o", status="unhealthy")])
    _publish(monkeypatch, (_info("gpt-4o"),), prisma_client=prisma_client)
    _configure_pass_throughs(monkeypatch, {"path": "/gpt-4o", "display_name": "gpt-4o", "show_in_model_hub": True})

    rows = _get().json()["data"]
    legacy_rows = client.get(LEGACY_MODEL_HUB_PATH).json()

    assert [(row["pass_through_path"], row["health_status"]) for row in rows] == [
        (None, "unhealthy"),
        ("/gpt-4o", None),
    ]
    assert _asked_about(read) == ["gpt-4o"]
    assert [(row["pass_through_path"], row["health_status"]) for row in legacy_rows] == [
        (None, "unhealthy"),
        ("/gpt-4o", None),
    ]


def test_a_pass_through_only_proxy_without_a_router_still_publishes_its_endpoints(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    _configure_pass_throughs(
        monkeypatch, {"path": "/clinical-ner", "display_name": "Clinical NER", "show_in_model_hub": True}
    )

    response = _get()
    legacy = client.get(LEGACY_MODEL_HUB_PATH)

    assert response.status_code == 200, response.text
    assert response.json()["data"] == [_pass_through_row("Clinical NER", "/clinical-ner")]
    assert legacy.status_code == 200, legacy.text
    assert legacy.json() == [_pass_through_row("Clinical NER", "/clinical-ner")]


def test_the_endpoint_it_supersedes_lists_pass_through_rows_after_the_model_groups(monkeypatch: pytest.MonkeyPatch):
    _publish(monkeypatch, _named(2))
    _configure_pass_throughs(
        monkeypatch, {"path": "/clinical-ner", "display_name": "Clinical NER", "show_in_model_hub": True}
    )

    response = client.get(LEGACY_MODEL_HUB_PATH)

    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["model_group"] for row in body] == ["model-000", "model-001", "Clinical NER"], body
    assert body[2] == _pass_through_row("Clinical NER", "/clinical-ner")
