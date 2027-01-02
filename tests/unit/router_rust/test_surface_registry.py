import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest

import litellm
from litellm import Router
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment

PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a5md7k8bk571"
SYSTEM_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-haiku-5-5"
UNPRICED_HINT: Final = "records $0 spend"


def _unpriced_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and UNPRICED_HINT in record.getMessage()
    ]


def _profile_deployment(
    model_name: str,
    litellm_params: dict[str, object],
    model_info: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"aws_region_name": "us-east-1", **litellm_params},
        "model_info": model_info or {},
    }


@pytest.mark.parametrize(
    "model_info",
    [
        None,
        {"regional_processing_uplift_multiplier_us": 1.1},
        {"output_vector_size": 1024},
        {"cache_read_input_token_cost": 0.0000001},
        {"base_model": "anthropic.claude-haiku-5-5-typo"},
        {"base_model": PROFILE_ARN},
    ],
    ids=[
        "no-pricing",
        "uplift-multiplier-only",
        "output-vector-size-only",
        "cache-read-price-only",
        "base_model-the-cost-map-lacks",
        "base_model-is-the-profile-arn",
    ],
)
def test_loading_an_application_profile_arn_without_base_model_warns_once(
    model_info: dict[str, object] | None, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                _profile_deployment("claude-arn-nobase", {"model": f"bedrock/converse/{PROFILE_ARN}"}, model_info)
            ]
        )

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-arn-nobase'" in warnings[0]
    assert PROFILE_ARN in warnings[0]


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"base_model": "anthropic.claude-haiku-5-5"}),
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"base_model": "us.anthropic.claude-haiku-5-5"}),
        ({"model": f"bedrock/converse/{PROFILE_ARN}", "base_model": "anthropic.claude-haiku-5-5"}, None),
        (
            {
                "model": f"bedrock/converse/{PROFILE_ARN}",
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000005,
            },
            None,
        ),
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"input_cost_per_token": 0.000001}),
        ({"model": "bedrock/converse/anthropic.claude-haiku-5-5", "model_id": PROFILE_ARN}, None),
        ({"model": f"bedrock/converse/{SYSTEM_PROFILE_ARN}"}, None),
        ({"model": PROFILE_ARN, "custom_llm_provider": "openai"}, None),
    ],
    ids=[
        "model_info-base_model",
        "model_info-cross-region-base_model",
        "litellm_params-base_model",
        "litellm_params-custom-pricing",
        "model_info-custom-pricing",
        "named-model-with-profile-model_id",
        "system-inference-profile",
        "not-bedrock",
    ],
)
def test_a_deployment_litellm_can_price_loads_without_the_warning(
    litellm_params: dict[str, object],
    model_info: dict[str, object] | None,
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn", litellm_params, model_info)])

    assert _unpriced_warnings(caplog) == []


@pytest.mark.parametrize(
    ("litellm_params_base_model", "model_info_base_model", "named_field"),
    [
        ("anthropic.claude-haiku-5-5-typo", "us.anthropic.claude-haiku-5-5", "litellm_params.base_model"),
        (PROFILE_ARN, "us.anthropic.claude-haiku-5-5", "litellm_params.base_model"),
        ("us.anthropic.claude-haiku-5-5", "anthropic.claude-haiku-5-5-typo", None),
        (None, "us.anthropic.claude-haiku-5-5", None),
        (None, "anthropic.claude-haiku-5-5-typo", "model_info.base_model"),
        ("", "us.anthropic.claude-haiku-5-5", None),
        ("", "anthropic.claude-haiku-5-5-typo", "model_info.base_model"),
    ],
    ids=[
        "unpriced-litellm_params-over-priced-model_info",
        "profile-arn-litellm_params-over-priced-model_info",
        "priced-litellm_params-over-unpriced-model_info",
        "priced-model_info-only",
        "unpriced-model_info-only",
        "empty-litellm_params-over-priced-model_info",
        "empty-litellm_params-over-unpriced-model_info",
    ],
)
def test_the_warning_fires_exactly_when_calls_log_zero_spend_and_names_the_base_model_that_wins(
    litellm_params_base_model: str | None,
    model_info_base_model: str,
    named_field: str | None,
    caplog: pytest.LogCaptureFixture,
):
    base_model_param: Final = {} if litellm_params_base_model is None else {"base_model": litellm_params_base_model}
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment(
                    "claude-arn",
                    {"model": f"bedrock/converse/{PROFILE_ARN}", **base_model_param},
                    {"base_model": model_info_base_model},
                )
            ]
        )
    warnings: Final = _unpriced_warnings(caplog)

    response: Final = router.completion(
        model="claude-arn", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )

    assert (response._hidden_params["response_cost"] == 0.0) == (named_field is not None)
    assert [named_field in warning for warning in warnings] == ([] if named_field is None else [True])


def test_a_profile_arn_reached_through_model_id_under_a_label_the_cost_map_lacks_warns_and_logs_zero_spend(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment("claude-label", {"model": "bedrock/converse/my-claude", "model_id": PROFILE_ARN})
            ]
        )
    warnings: Final = _unpriced_warnings(caplog)

    response: Final = router.completion(
        model="claude-label", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )

    assert response._hidden_params["response_cost"] == 0.0
    assert len(warnings) == 1
    assert f"'{PROFILE_ARN}'" in warnings[0]


def test_an_application_profile_arn_priced_through_register_model_loads_without_the_warning(
    caplog: pytest.LogCaptureFixture,
):
    model: Final = f"bedrock/converse/{PROFILE_ARN}"
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000005,
                "litellm_provider": "bedrock",
                "mode": "chat",
            }
        }
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn-registered", {"model": model})])

    assert _unpriced_warnings(caplog) == []
    assert litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=1000) == (0.001, 0.005)


def test_an_application_profile_arn_registered_with_only_a_multiplier_still_warns(caplog: pytest.LogCaptureFixture):
    model: Final = f"bedrock/converse/{PROFILE_ARN}"
    litellm.register_model(
        {model: {"regional_processing_uplift_multiplier_us": 1.1, "litellm_provider": "bedrock", "mode": "chat"}}
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn-multiplier-only", {"model": model})])

    assert len(_unpriced_warnings(caplog)) == 1
    assert litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=1000) == (0.0, 0.0)


def test_the_warning_names_a_team_model_by_the_name_the_admin_gave_it(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                _profile_deployment(
                    "model_name_team-1_0b9f2c4e",
                    {"model": f"bedrock/converse/{PROFILE_ARN}"},
                    {"team_id": "team-1", "team_public_model_name": "claude-team"},
                )
            ]
        )

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-team'" in warnings[0]


def test_an_application_profile_arn_deployment_skipped_for_this_environment_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("LITELLM_ENVIRONMENT", "development")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment(
                    "claude-arn-prod-only",
                    {"model": f"bedrock/converse/{PROFILE_ARN}"},
                    {"supported_environments": ["production"]},
                )
            ]
        )

    assert router.get_model_names() == []
    assert _unpriced_warnings(caplog) == []


def test_adding_an_application_profile_arn_without_base_model_warns_once_per_deployment(
    caplog: pytest.LogCaptureFixture,
):
    router: Final = Router(model_list=[])
    deployment: Final = Deployment(
        **_profile_deployment(  # pyright: ignore[reportArgumentType]  # the dict carries Deployment's fields
            "claude-arn-added",
            {"model": f"bedrock/converse/{PROFILE_ARN}"},
            {"id": "claude-arn-added-id"},
        )
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router.add_deployment(deployment)
        router.add_deployment(deployment)

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-arn-added'" in warnings[0]


@pytest.mark.usefixtures("local_model_cost_map")
def test_cached_group_limits_follow_catalog_registration() -> None:
    model: Final = "openai/catalog-refresh-test"
    base: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 4096,
        "max_output_tokens": 1024,
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "cache_read_input_token_cost": 0.001,
        "cache_creation_input_token_cost": 0.001,
    }
    litellm.register_model({model: {**base, "tpm": 1000, "rpm": 100}})
    router: Final = Router(
        model_list=[
            {
                "model_name": "catalog-refresh-group",
                "litellm_params": {"model": model, "api_key": "<API_KEY>"},
                "model_info": {"id": "catalog-refresh-deployment"},
            }
        ]
    )
    try:
        registry: Final = router.registry()
        before: Final = registry.group("catalog-refresh-group", field="cached_info")
        assert before is not None
        assert (before.tpm, before.rpm) == (1000, 100)

        litellm.register_model({model: {**base, "tpm": 2000, "rpm": 200}})

        fresh: Final = registry.group("catalog-refresh-group")
        cached: Final = registry.group("catalog-refresh-group", field="cached_info")
        assert fresh is not None
        assert cached is not None
        assert (fresh.tpm, fresh.rpm) == (2000, 200)
        assert (cached.tpm, cached.rpm) == (2000, 200)
    finally:
        router.retire()


def _local_deployment(model_name: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "hosted_vllm/local-model",
            "api_base": "https://capacity.test/v1",
            "api_key": "<API_KEY>",
        },
        "model_info": {"id": f"{model_name}-id"},
    }


async def _refresh_discovering(router: Router, max_model_len: int) -> None:
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": max_model_len}]})
        )
    ) as client:
        handler.client = client
        router.health().store.in_memory_cache.flush_cache()
        _ = await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))


@pytest.mark.parametrize(("second_max_model_len", "kept"), [(4096, True), (8192, False)])
async def test_a_model_info_refresh_rebuilds_cached_group_info_only_when_discovered_limits_change(
    second_max_model_len: int, kept: bool
) -> None:
    router: Final = Router(model_list=[_local_deployment("local-group")])
    try:
        registry: Final = router.registry()
        await _refresh_discovering(router, 4096)
        before: Final = registry.group("local-group", field="cached_info")

        await _refresh_discovering(router, second_max_model_len)
        after: Final = registry.group("local-group", field="cached_info")

        assert before is not None
        assert after is not None
        assert (after is before) is kept
        assert after.max_input_tokens == second_max_model_len
    finally:
        router.retire()


@pytest.mark.usefixtures("local_model_cost_map")
async def test_a_price_registered_at_runtime_reaches_the_cached_deployment_price_after_a_model_info_refresh() -> None:
    model: Final = "openai/runtime-price-test"
    base: Final = {"litellm_provider": "openai", "mode": "chat", "output_cost_per_token": 0.002}
    litellm.register_model({model: {**base, "input_cost_per_token": 0.001}})
    router: Final = Router(
        model_list=[
            {
                "model_name": "runtime-price-group",
                "litellm_params": {"model": model, "api_key": "<API_KEY>"},
                "model_info": {"id": "runtime-price-deployment"},
            }
        ]
    )
    try:
        registry: Final = router.registry()
        before: Final = registry.deployment_model_info("runtime-price-deployment", model, cached=True)
        litellm.register_model({model: {**base, "input_cost_per_token": 0.005}})

        await _refresh_discovering(router, 4096)
        after: Final = registry.deployment_model_info("runtime-price-deployment", model, cached=True)

        assert before is not None
        assert before["input_cost_per_token"] == 0.001
        assert after is not None
        assert after["input_cost_per_token"] == 0.005
    finally:
        router.retire()


@pytest.mark.usefixtures("local_model_cost_map")
async def test_a_model_info_refresh_with_no_price_change_keeps_the_cached_deployment_price() -> None:
    model: Final = "openai/unchanged-price-test"
    litellm.register_model(
        {model: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.002}}
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "unchanged-price-group",
                "litellm_params": {"model": model, "api_key": "<API_KEY>"},
                "model_info": {"id": "unchanged-price-deployment"},
            }
        ]
    )
    try:
        registry: Final = router.registry()
        await _refresh_discovering(router, 4096)
        before: Final = registry.deployment_model_info("unchanged-price-deployment", model, cached=True)

        await _refresh_discovering(router, 4096)
        after: Final = registry.deployment_model_info("unchanged-price-deployment", model, cached=True)

        assert before is not None
        assert after is before
    finally:
        router.retire()


@pytest.mark.timeout(10)
@pytest.mark.usefixtures("local_model_cost_map")
def test_a_scheduled_price_coming_due_reaches_the_cached_deployment_price_without_hanging() -> None:
    model: Final = "openai/scheduled-price-test"
    base: Final = {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    litellm.register_model({model: base})
    router: Final = Router(
        model_list=[
            {
                "model_name": "scheduled-price-group",
                "litellm_params": {"model": model, "api_key": "<API_KEY>"},
                "model_info": {"id": "scheduled-price-deployment"},
            }
        ]
    )
    try:
        registry: Final = router.registry()
        before: Final = registry.deployment_model_info("scheduled-price-deployment", model, cached=True)
        litellm.register_model(
            {
                model: {
                    **base,
                    "scheduled_pricing": [{"effective_at": "2020-01-01T00:00:00Z", "input_cost_per_token": 0.005}],
                }
            }
        )

        after: Final = registry.deployment_model_info("scheduled-price-deployment", model, cached=True)

        assert before is not None
        assert before["input_cost_per_token"] == 0.001
        assert after is not None
        assert after["input_cost_per_token"] == 0.005
    finally:
        router.retire()


async def test_a_model_re_added_under_the_same_id_gets_its_discovered_limits_after_the_next_refresh() -> None:
    router: Final = Router(model_list=[_local_deployment("local-group")])
    try:
        registry: Final = router.registry()
        await _refresh_discovering(router, 4096)
        _ = await router.aapply(ChangeSet(delete=["local-group-id"]))
        _ = await router.aapply(ChangeSet(upsert=[Deployment(**_local_deployment("local-group"))]))  # pyright: ignore[reportArgumentType]  # the dict carries Deployment's fields
        re_added: Final = registry.group("local-group", field="cached_info")

        await _refresh_discovering(router, 4096)
        refreshed: Final = registry.group("local-group", field="cached_info")

        assert re_added is not None
        assert re_added.max_input_tokens != 4096
        assert refreshed is not None
        assert refreshed.max_input_tokens == 4096
    finally:
        router.retire()


def test_lookups_of_unknown_model_names_keep_known_groups_cached() -> None:
    router: Final = Router(model_list=[_local_deployment("known-group")])
    try:
        registry: Final = router.registry()
        known: Final = registry.group("known-group", field="cached_info")
        missing: Final = tuple(
            registry.group(f"missing-{index}", field="cached_info") for index in range(DEFAULT_MAX_LRU_CACHE_SIZE + 1)
        )

        assert known is not None
        assert missing == (None,) * (DEFAULT_MAX_LRU_CACHE_SIZE + 1)
        assert registry.group("known-group", field="cached_info") is known

        router.add_deployment(Deployment(**_local_deployment("missing-0")))  # pyright: ignore[reportArgumentType]  # the dict carries Deployment's fields
        assert registry.group("missing-0", field="cached_info") is not None
    finally:
        router.retire()


def test_every_configured_group_stays_cached_when_there_are_more_than_the_default_cache_size() -> None:
    names: Final = tuple(f"group-{index}" for index in range(DEFAULT_MAX_LRU_CACHE_SIZE + 1))
    router: Final = Router(model_list=[_local_deployment(name) for name in names])
    try:
        registry: Final = router.registry()
        first: Final = tuple(registry.group(name, field="cached_info") for name in names)
        again: Final = tuple(registry.group(name, field="cached_info") for name in names)

        assert None not in first
        assert all(cached is kept for cached, kept in zip(first, again, strict=True))
    finally:
        router.retire()


def test_lookups_of_wildcard_matched_model_names_keep_configured_groups_cached() -> None:
    wildcard: Final = {**_local_deployment("hosted_vllm/*"), "model_info": {"id": "wildcard-id"}}
    router: Final = Router(model_list=[_local_deployment("known-group"), wildcard])
    try:
        registry: Final = router.registry()
        known: Final = registry.group("known-group", field="cached_info")
        matched: Final = tuple(
            registry.group(f"hosted_vllm/model-{index}", field="cached_info")
            for index in range(DEFAULT_MAX_LRU_CACHE_SIZE + 1)
        )

        assert known is not None
        assert None not in matched
        assert registry.group("known-group", field="cached_info") is known
    finally:
        router.retire()


def test_an_in_place_edit_of_a_deployments_rpm_reaches_the_cached_group_info() -> None:
    deployment: Final = _local_deployment("edited-group")
    router: Final = Router(model_list=[{**deployment, "litellm_params": {**deployment["litellm_params"], "rpm": 10}}])  # pyright: ignore[reportGeneralTypeIssues]  # the helper's params are a dict
    try:
        registry: Final = router.registry()
        before: Final = registry.group("edited-group", field="cached_info")
        registry.all()[0]["litellm_params"]["rpm"] = 2
        after: Final = registry.group("edited-group", field="cached_info")
        assert before is not None
        assert before.rpm == 10
        assert after is not None
        assert after.rpm == 2
    finally:
        router.retire()


@pytest.mark.parametrize("mode", [["chat"], {"a": 1}, 5, []], ids=["list", "dict", "int", "empty-list"])
@pytest.mark.parametrize(
    "model",
    [
        "openai/text-embedding-3-small",
        "openai/a-model-the-cost-map-lacks",
        "openai/ft:gpt-3.5-turbo:an-org::a-job",
        "openai/an-embedding-model-register-model-adds",
    ],
)
def test_a_deployment_whose_mode_is_not_a_string_reports_the_group_mode_of_one_without_a_mode(
    model: str, mode: object
) -> None:
    litellm.register_model(
        {
            "openai/an-embedding-model-register-model-adds": {
                "mode": "embedding",
                "litellm_provider": "openai",
                "input_cost_per_token": 0.000001,
            }
        }
    )
    router: Final = Router(
        model_list=[
            {"model_name": "no-mode", "litellm_params": {"model": model, "api_key": "unused"}},
            {
                "model_name": "odd-mode",
                "litellm_params": {"model": model, "api_key": "unused"},
                "model_info": {"mode": mode},
            },
        ]
    )
    try:
        registry: Final = router.registry()
        no_mode: Final = registry.group("no-mode")
        odd_mode: Final = registry.group("odd-mode")
        assert no_mode is not None
        assert odd_mode is not None
        assert odd_mode.mode == no_mode.mode, f"mode {mode!r} on {model} changed the group's mode"
    finally:
        router.retire()
        litellm.model_cost.pop("openai/an-embedding-model-register-model-adds", None)


@pytest.mark.parametrize("mode", [["chat"], {"a": 1}, 5, []], ids=["list", "dict", "int", "empty-list"])
@pytest.mark.parametrize("requested", ["gpt-4.1-mini", "a-model-the-cost-map-lacks"])
def test_a_wildcard_deployment_whose_mode_is_not_a_string_reports_the_group_mode_of_one_without_a_mode(
    requested: str, mode: object
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "no-mode/*", "litellm_params": {"model": "openai/*", "api_key": "unused"}},
            {
                "model_name": "odd-mode/*",
                "litellm_params": {"model": "openai/*", "api_key": "unused"},
                "model_info": {"mode": mode},
            },
        ]
    )
    try:
        registry: Final = router.registry()
        no_mode: Final = registry.group(f"no-mode/{requested}")
        odd_mode: Final = registry.group(f"odd-mode/{requested}")
        assert no_mode is not None
        assert odd_mode is not None
        assert odd_mode.mode == no_mode.mode, f"mode {mode!r} changed the mode of the wildcard group for {requested}"
    finally:
        router.retire()


@pytest.mark.parametrize("mode", [["chat"], {"a": 1}, 5, []], ids=["list", "dict", "int", "empty-list"])
@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("ai21/j2-light", {}),
        ("text-completion-openai/gpt-3.5-turbo-instruct", {}),
        ("azure_text/a-deployment-name", {"base_model": "azure/gpt-35-turbo-instruct"}),
        ("openai/gpt-4o", {"key": "text-embedding-3-small"}),
        ("openai/a-deployment-name", {"base_model": "text-embedding-3-small"}),
        ("openai/a-model-the-cost-map-lacks", {}),
    ],
    ids=["provider-prefixed", "text-completion", "azure-text-base-model", "custom-key", "base-model", "unmapped"],
)
def test_a_deployment_whose_mode_is_not_a_string_reports_the_group_one_without_a_mode_reports(
    model: str, model_info: Mapping[str, object], mode: object
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "no-mode",
                "litellm_params": {"model": model, "api_key": "unused", "api_base": "https://example.com"},
                "model_info": dict(model_info),
            },
            {
                "model_name": "odd-mode",
                "litellm_params": {"model": model, "api_key": "unused", "api_base": "https://example.com"},
                "model_info": {**model_info, "mode": mode},
            },
        ]
    )
    try:
        registry: Final = router.registry()
        no_mode: Final = registry.group("no-mode")
        odd_mode: Final = registry.group("odd-mode")
        assert no_mode is not None
        assert odd_mode is not None
        assert odd_mode.model_dump(exclude={"model_group"}) == no_mode.model_dump(exclude={"model_group"})
    finally:
        router.retire()


@pytest.mark.parametrize("mode", [["chat"], {"a": 1}, 5, []], ids=["list", "dict", "int", "empty-list"])
@pytest.mark.parametrize("reached_by", ["model", "base_model"])
def test_a_cost_map_row_whose_mode_is_not_a_string_reports_the_group_one_without_a_mode_reports(
    reached_by: str, mode: object
) -> None:
    row: Final = {"litellm_provider": "openai", "input_cost_per_token": 0.000001, "max_tokens": 1000}
    rows: Final = {"openai/a-row-without-a-mode": row, "openai/a-row-with-an-odd-mode": {**row, "mode": mode}}
    litellm.register_model(rows)

    def deployment(model_name: str, key: str) -> dict[str, object]:
        return {
            "model_name": model_name,
            "litellm_params": {
                "model": key if reached_by == "model" else "openai/a-deployment-name",
                "api_key": "unused",
                "api_base": "https://example.com",
            },
            "model_info": {} if reached_by == "model" else {reached_by: key},
        }

    router: Final = Router(
        model_list=[
            deployment("no-mode", "openai/a-row-without-a-mode"),
            deployment("odd-mode", "openai/a-row-with-an-odd-mode"),
        ]
    )
    try:
        registry: Final = router.registry()
        no_mode: Final = registry.group("no-mode")
        odd_mode: Final = registry.group("odd-mode")
        assert no_mode is not None
        assert odd_mode is not None
        assert odd_mode.model_dump(exclude={"model_group"}) == no_mode.model_dump(exclude={"model_group"})
    finally:
        router.retire()
        for key in rows:
            litellm.model_cost.pop(key, None)


_CACHE_RATES_BACKEND: Final = "openai/a-model-with-cache-rates"
_OWN_INPUT_RATE: Final = 1e-07
_CACHE_RATES_ROW: Final = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "input_cost_per_token_above_200k_tokens": 2e-06,
        "cache_read_input_token_cost": 5e-07,
        "cache_read_input_token_cost_above_200k_tokens": 1e-06,
        "input_cost_per_token_batches": 5e-07,
        "cache_read_input_token_cost_batches": 2.5e-07,
        "input_cost_per_token_priority": 2e-06,
        "cache_read_input_token_cost_priority": 1e-06,
        "input_cost_per_token_flex": 6e-07,
    }
)
_UNCACHED_TOKENS: Final = 1000


@pytest.fixture
def cache_rates_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, _CACHE_RATES_BACKEND: dict(_CACHE_RATES_ROW)})


def _priced_deployment(deployment_id: str, prices: Mapping[str, float]) -> dict[str, object]:
    return {
        "model_name": deployment_id,
        "litellm_params": {"model": _CACHE_RATES_BACKEND, "api_key": "<API_KEY>", **prices},
        "model_info": {"id": deployment_id},
    }


def _cached_usage(prompt_tokens: int) -> litellm.Usage:
    return litellm.Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details={"cached_tokens": prompt_tokens - _UNCACHED_TOKENS},
    )


def _prompt_cost(deployment_id: str, prompt_tokens: int, service_tier: str | None = None) -> float:
    return litellm.completion_cost(
        completion_response=litellm.ModelResponse(model="a-model-with-cache-rates", usage=_cached_usage(prompt_tokens)),
        model=_CACHE_RATES_BACKEND,
        custom_llm_provider="openai",
        custom_pricing=True,
        router_model_id=deployment_id,
        service_tier=service_tier,
    )


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize("own_input_rate", [_OWN_INPUT_RATE, 0.0], ids=["below-the-cache-rate", "free"])
@pytest.mark.parametrize("prompt_tokens", [3000, 300000], ids=["short-prompt", "above-the-long-context-threshold"])
def test_a_deployment_priced_below_the_cost_map_cache_rate_bills_cached_tokens_at_its_input_price(
    own_input_rate: float, prompt_tokens: int
) -> None:
    router: Final = Router(model_list=[_priced_deployment("below-cache-rate", {"input_cost_per_token": own_input_rate})])
    try:
        assert _prompt_cost("below-cache-rate", prompt_tokens) == pytest.approx(prompt_tokens * own_input_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize("prompt_tokens", [3000, 300000], ids=["short-prompt", "above-the-long-context-threshold"])
def test_a_batch_on_a_deployment_priced_below_the_cost_map_cache_rate_bills_cached_tokens_at_its_batch_input_price(
    prompt_tokens: int,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    router: Final = Router(model_list=[_priced_deployment("below-cache-rate", {"input_cost_per_token": _OWN_INPUT_RATE})])
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(prompt_tokens),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["below-cache-rate"],
        )
        assert prompt_cost == pytest.approx(prompt_tokens * _OWN_INPUT_RATE / 2)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize(
    ("prices", "service_tier", "fresh_rate", "cached_rate"),
    [
        ({"input_cost_per_token": 8e-07}, None, 8e-07, _CACHE_RATES_ROW["cache_read_input_token_cost"]),
        ({"input_cost_per_token": _OWN_INPUT_RATE, "cache_read_input_token_cost": 3e-07}, None, _OWN_INPUT_RATE, 3e-07),
        (
            {"input_cost_per_token": _OWN_INPUT_RATE},
            "priority",
            _CACHE_RATES_ROW["input_cost_per_token_priority"],
            _CACHE_RATES_ROW["cache_read_input_token_cost_priority"],
        ),
        (
            {"input_cost_per_token": _OWN_INPUT_RATE},
            "flex",
            _CACHE_RATES_ROW["input_cost_per_token_flex"],
            _CACHE_RATES_ROW["cache_read_input_token_cost"],
        ),
    ],
    ids=[
        "input-price-above-the-cache-rate",
        "own-cache-read-price",
        "tier-billed-at-cost-map-rates",
        "tier-without-a-cache-rate-of-its-own",
    ],
)
def test_a_cache_read_rate_at_or_below_the_fresh_rate_or_set_by_the_deployment_is_billed_as_it_is(
    prices: Mapping[str, float], service_tier: str | None, fresh_rate: float, cached_rate: float
) -> None:
    router: Final = Router(model_list=[_priced_deployment("priced", prices)])
    try:
        assert _prompt_cost("priced", 3000, service_tier) == pytest.approx(
            _UNCACHED_TOKENS * fresh_rate + 2000 * cached_rate
        )
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_a_cost_map_cache_rate_cut_below_the_deployment_input_price_bills_after_a_price_data_reload() -> None:
    from litellm.litellm_core_utils.model_cost_table import publish
    from litellm.utils import reapply_runtime_model_cost_registrations

    cut_rate: Final = 5e-08
    router: Final = Router(model_list=[_priced_deployment("below-cache-rate", {"input_cost_per_token": _OWN_INPUT_RATE})])
    try:
        publish(
            {**litellm.model_cost, _CACHE_RATES_BACKEND: {**_CACHE_RATES_ROW, "cache_read_input_token_cost": cut_rate}}
        )
        reapply_runtime_model_cost_registrations()

        assert _prompt_cost("below-cache-rate", 3000) == pytest.approx(
            _UNCACHED_TOKENS * _OWN_INPUT_RATE + 2000 * cut_rate
        )
    finally:
        router.retire()


_TIER_CACHE_RATES_BACKEND: Final = "openai/a-model-with-tier-cache-rates"
_TIER_CACHE_RATES_ROW: Final = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "cache_read_input_token_cost": 5e-07,
        "input_cost_per_token_priority": 2e-06,
        "cache_read_input_token_cost_priority": 1e-06,
    }
)


@pytest.mark.parametrize(
    ("prices", "prompt_tokens", "fresh_rate"),
    [
        ({"input_cost_per_token": _OWN_INPUT_RATE, "input_cost_per_token_above_200k_tokens": 2e-07}, 300000, 2e-07),
        ({"input_cost_per_token_priority": _OWN_INPUT_RATE}, 3000, _OWN_INPUT_RATE),
    ],
    ids=["own-long-context-price-on-a-long-prompt", "own-tier-price-only"],
)
def test_a_priority_request_bills_cached_tokens_at_no_more_than_the_deployment_price_in_force(
    monkeypatch: pytest.MonkeyPatch, prices: Mapping[str, float], prompt_tokens: int, fresh_rate: float
) -> None:
    monkeypatch.setattr(
        litellm, "model_cost", {**litellm.model_cost, _TIER_CACHE_RATES_BACKEND: dict(_TIER_CACHE_RATES_ROW)}
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "tier-priced",
                "litellm_params": {"model": _TIER_CACHE_RATES_BACKEND, "api_key": "<API_KEY>", **prices},
                "model_info": {"id": "tier-priced"},
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=litellm.ModelResponse(
                model="a-model-with-tier-cache-rates", usage=_cached_usage(prompt_tokens)
            ),
            model=_TIER_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id="tier-priced",
            service_tier="priority",
        )
        assert cost == pytest.approx(prompt_tokens * fresh_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize(
    "prices",
    [{"input_cost_per_token": _OWN_INPUT_RATE, "input_cost_per_token_batches": 1e-08}, {"input_cost_per_token_batches": 1e-08}],
    ids=["own-input-and-batch-price", "own-batch-price-only"],
)
def test_a_batch_on_a_deployment_with_its_own_batch_price_bills_cached_tokens_at_no_more_than_it(
    prices: Mapping[str, float],
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    router: Final = Router(model_list=[_priced_deployment("own-batch-price", prices)])
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(3000),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["own-batch-price"],
        )
        assert prompt_cost == pytest.approx(3000 * 1e-08)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize("request_input_rate", [5e-08, 0.0], ids=["below-the-deployment-cache-rate", "free"])
def test_a_router_call_with_its_own_input_price_bills_cached_tokens_at_no_more_than_it(
    request_input_rate: float,
) -> None:
    reply: Final = litellm.ModelResponse(
        model="a-model-with-cache-rates",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="ok"))],
        usage=_cached_usage(3000),
    )
    router: Final = Router(model_list=[_priced_deployment("deployment-price", {"input_cost_per_token": 8e-07})])
    try:
        response: Final = router.completion(
            model="deployment-price",
            messages=[{"role": "user", "content": "hello"}],
            mock_response=reply,
            input_cost_per_token=request_input_rate,
            output_cost_per_token=4e-06,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(3000 * request_input_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize(
    ("deployment_prices", "request_input_rate", "cached_rate"),
    [
        ({"input_cost_per_token": 8e-07, "cache_read_input_token_cost": 3e-07}, 5e-08, 3e-07),
        ({"input_cost_per_token": _OWN_INPUT_RATE}, 8e-07, _OWN_INPUT_RATE),
    ],
    ids=["deployment-cache-read-price", "request-input-price-above-the-deployment-price"],
)
def test_a_router_call_with_its_own_input_price_keeps_a_cache_read_price_it_does_not_undercut(
    deployment_prices: Mapping[str, float], request_input_rate: float, cached_rate: float
) -> None:
    reply: Final = litellm.ModelResponse(
        model="a-model-with-cache-rates",
        choices=[litellm.Choices(message=litellm.Message(role="assistant", content="ok"))],
        usage=_cached_usage(3000),
    )
    router: Final = Router(model_list=[_priced_deployment("deployment-price", deployment_prices)])
    try:
        response: Final = router.completion(
            model="deployment-price",
            messages=[{"role": "user", "content": "hello"}],
            mock_response=reply,
            input_cost_per_token=request_input_rate,
            output_cost_per_token=4e-06,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(
            _UNCACHED_TOKENS * request_input_rate + 2000 * cached_rate
        )
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_a_tier_cache_read_price_the_deployment_sets_at_the_standard_cache_rate_bills_as_set() -> None:
    standard_cache_rate: Final = _CACHE_RATES_ROW["cache_read_input_token_cost"]
    router: Final = Router(
        model_list=[
            _priced_deployment(
                "own-tier-cache",
                {
                    "input_cost_per_token": _OWN_INPUT_RATE,
                    "input_cost_per_token_priority": _OWN_INPUT_RATE,
                    "cache_read_input_token_cost_priority": standard_cache_rate,
                },
            )
        ]
    )
    try:
        assert _prompt_cost("own-tier-cache", 3000, "priority") == pytest.approx(
            _UNCACHED_TOKENS * _OWN_INPUT_RATE + 2000 * standard_cache_rate
        )
        assert _prompt_cost("own-tier-cache", 3000) == pytest.approx(3000 * _OWN_INPUT_RATE)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_a_long_prompt_batch_with_its_own_long_prompt_batch_price_bills_cached_tokens_at_no_more_than_it() -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    long_batch_rate: Final = 1e-08
    router: Final = Router(
        model_list=[
            _priced_deployment("long-batch-price", {"input_cost_per_token_above_200k_tokens_batches": long_batch_rate})
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(300000),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["long-batch-price"],
        )
        assert prompt_cost == pytest.approx(300000 * long_batch_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_an_off_peak_window_the_deployment_prices_bills_cached_tokens_at_no_more_than_its_input_price() -> None:
    window_input_rate: Final = 1e-08
    router: Final = Router(
        model_list=[
            {
                "model_name": "off-peak-price",
                "litellm_params": {"model": _CACHE_RATES_BACKEND, "api_key": "<API_KEY>", "input_cost_per_token": 8e-07},
                "model_info": {
                    "id": "off-peak-price",
                    "off_peak_pricing": {
                        "hours_utc": ["00:00-12:00", "12:00-00:00"],
                        "input_cost_per_token": window_input_rate,
                    },
                },
            }
        ]
    )
    try:
        assert _prompt_cost("off-peak-price", 3000) == pytest.approx(3000 * window_input_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
@pytest.mark.parametrize(
    "own_cache_rate",
    [_CACHE_RATES_ROW["cache_read_input_token_cost"], 3e-07],
    ids=["equal-to-the-cost-map-cache-rate", "its-own-number"],
)
def test_a_batch_bills_cached_tokens_at_half_the_cache_read_price_the_deployment_sets(own_cache_rate: float) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    router: Final = Router(
        model_list=[
            _priced_deployment(
                "own-cache-price",
                {"input_cost_per_token": _OWN_INPUT_RATE, "cache_read_input_token_cost": own_cache_rate},
            )
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(3000),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["own-cache-price"],
        )
        assert prompt_cost == pytest.approx(_UNCACHED_TOKENS * _OWN_INPUT_RATE / 2 + 2000 * own_cache_rate / 2)
    finally:
        router.retire()


@pytest.mark.parametrize(
    ("prompt_tokens", "decisions_cache_field"),
    [(3000, "cache_read_input_token_cost_decisions"), (300000, "cache_read_input_token_cost_above_200k_tokens_decisions")],
    ids=["short-prompt", "above-the-long-context-threshold"],
)
def test_a_decisions_call_on_a_deployment_with_its_own_cache_read_price_bills_cached_tokens_as_before(
    monkeypatch: pytest.MonkeyPatch, prompt_tokens: int, decisions_cache_field: str
) -> None:
    decisions_cache_rates: Final = {
        "cache_read_input_token_cost_decisions": 4e-07,
        "cache_read_input_token_cost_above_200k_tokens_decisions": 8e-07,
    }
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {**litellm.model_cost, _CACHE_RATES_BACKEND: {**_CACHE_RATES_ROW, **decisions_cache_rates}},
    )
    router: Final = Router(
        model_list=[
            _priced_deployment(
                "own-cache-decisions", {"input_cost_per_token": _OWN_INPUT_RATE, "cache_read_input_token_cost": 3e-07}
            )
        ]
    )
    try:
        decisions_cost: Final = litellm.completion_cost(
            completion_response=litellm.ModelResponse(
                model="a-model-with-cache-rates", usage=_cached_usage(prompt_tokens)
            ),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id="own-cache-decisions",
            call_type="decisions",
        )
        assert decisions_cost == pytest.approx(
            _UNCACHED_TOKENS * _OWN_INPUT_RATE
            + (prompt_tokens - _UNCACHED_TOKENS) * decisions_cache_rates[decisions_cache_field]
        )
    finally:
        router.retire()


def test_a_long_prompt_batch_keeps_the_lower_cache_read_rate_of_the_band_in_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    band_cache_rate: Final = 5e-08
    long_batch_rate: Final = 1e-07
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            _CACHE_RATES_BACKEND: {
                **_CACHE_RATES_ROW,
                "cache_read_input_token_cost_above_100k_tokens_batches": band_cache_rate,
            },
        },
    )
    router: Final = Router(
        model_list=[
            _priced_deployment("long-batch-band", {"input_cost_per_token_above_200k_tokens_batches": long_batch_rate})
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(300000),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["long-batch-band"],
        )
        assert prompt_cost == pytest.approx(_UNCACHED_TOKENS * long_batch_rate + 299000 * band_cache_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_an_off_peak_window_keeps_the_explicit_cache_read_price_the_deployment_sets() -> None:
    explicit_cache_rate: Final = 3e-07
    window_input_rate: Final = 1e-07
    router: Final = Router(
        model_list=[
            {
                "model_name": "off-peak-explicit",
                "litellm_params": {"model": _CACHE_RATES_BACKEND, "api_key": "<API_KEY>", "input_cost_per_token": 8e-07},
                "model_info": {
                    "id": "off-peak-explicit",
                    "explicit_cache_read_input_token_cost": explicit_cache_rate,
                    "off_peak_pricing": {
                        "hours_utc": ["00:00-12:00", "12:00-00:00"],
                        "input_cost_per_token": window_input_rate,
                    },
                },
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=litellm.ModelResponse(
                model="a-model-with-cache-rates",
                usage=litellm.Usage(
                    prompt_tokens=3000,
                    completion_tokens=0,
                    total_tokens=3000,
                    prompt_tokens_details={"cached_tokens": 2000, "cache_type": "ephemeral"},
                ),
            ),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id="off-peak-explicit",
        )
        assert cost == pytest.approx(_UNCACHED_TOKENS * window_input_rate + 2000 * explicit_cache_rate)
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_a_negative_deployment_input_price_leaves_the_inherited_cache_read_price_as_it_is_on_a_call() -> None:
    router: Final = Router(model_list=[_priced_deployment("negative-input-call", {"input_cost_per_token": -1e-07})])
    try:
        assert _prompt_cost("negative-input-call", 3000) == pytest.approx(
            2000 * _CACHE_RATES_ROW["cache_read_input_token_cost"]
        )
    finally:
        router.retire()


@pytest.mark.parametrize(
    ("prices", "prompt_tokens"),
    [
        ({"input_cost_per_token": -1e-07, "input_cost_per_token_above_100k_tokens": 1e-07}, 300000),
        ({"input_cost_per_token": 1e-07, "input_cost_per_token_above_100k_tokens": -1e-07}, 150000),
    ],
    ids=["negative-flat-price-under-a-positive-band", "negative-band-over-a-positive-flat-price"],
)
def test_a_negative_deployment_input_price_that_is_not_in_force_still_caps_the_inherited_cache_read_price(
    monkeypatch: pytest.MonkeyPatch, prices: Mapping[str, float], prompt_tokens: int
) -> None:
    fresh_rate_in_force: Final = 1e-07
    row: Final = {k: v for k, v in _CACHE_RATES_ROW.items() if k != "input_cost_per_token_above_200k_tokens"}
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, _CACHE_RATES_BACKEND: row})
    router: Final = Router(model_list=[_priced_deployment("negative-input-not-in-force", prices)])
    try:
        assert _prompt_cost("negative-input-not-in-force", prompt_tokens) == pytest.approx(
            prompt_tokens * fresh_rate_in_force
        )
    finally:
        router.retire()


@pytest.mark.usefixtures("cache_rates_backend")
def test_a_negative_deployment_input_price_leaves_the_inherited_batch_cache_read_price_as_it_is() -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    negative_input_rate: Final = -1e-07
    router: Final = Router(
        model_list=[_priced_deployment("negative-input", {"input_cost_per_token": negative_input_rate})]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            _cached_usage(3000),
            model=_CACHE_RATES_BACKEND,
            custom_llm_provider="openai",
            model_info=litellm.model_cost["negative-input"],
        )
        assert prompt_cost == pytest.approx(
            _UNCACHED_TOKENS * negative_input_rate / 2 + 2000 * _CACHE_RATES_ROW["cache_read_input_token_cost_batches"]
        )
    finally:
        router.retire()
