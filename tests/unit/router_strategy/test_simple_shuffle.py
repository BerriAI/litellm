from collections import Counter
from inspect import isawaitable
from typing import Final

import pytest

from litellm import Router
from litellm.router_api import ChangeSet
from litellm.router_strategy.simple_shuffle import simple_shuffle
from litellm.types.router import Deployment, DeploymentTypedDict, LiteLLMParamsTypedDict

DRAWS = 200


def _deployment(dep_id: str, metric: LiteLLMParamsTypedDict | None = None) -> DeploymentTypedDict:
    params: LiteLLMParamsTypedDict = {"model": "gpt-4o", "api_key": "key", "mock_response": f"from {dep_id}"}
    return {
        "model_name": "test-model",
        "litellm_params": {**params, **(metric or {})},
        "model_info": {"id": dep_id},
    }


async def _draw_model_ids(router: Router) -> Counter[str]:
    counts: Counter[str] = Counter()
    for _ in range(DRAWS):
        response = await router.acompletion(model="test-model", messages=[{"role": "user", "content": "hi"}])
        counts[response._hidden_params["model_id"]] += 1
    return counts


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", [{"weight": 5}, {"rpm": 5}, {"tpm": 5}], ids=["weight", "rpm", "tpm"])
async def test_weighted_pick_when_only_a_later_deployment_carries_the_metric(metric: LiteLLMParamsTypedDict):
    router: Final = Router(
        model_list=[_deployment("unweighted"), _deployment("weighted", metric)],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )

    counts = await _draw_model_ids(router)

    assert counts["weighted"] == DRAWS
    assert counts["unweighted"] == 0


@pytest.mark.asyncio
async def test_uniform_pick_when_every_configured_weight_is_zero():
    router: Final = Router(
        model_list=[_deployment("unweighted"), _deployment("standby", {"weight": 0})],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )

    counts = await _draw_model_ids(router)

    assert counts["unweighted"] > 0
    assert counts["standby"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selector",
    [
        "get_available_deployment",
        "async_get_available_deployment",
        "get_available_deployment_for_pass_through",
        "async_get_available_deployment_for_pass_through",
    ],
)
async def test_scoped_weights_are_request_local_and_respect_eligibility(selector: str) -> None:
    router: Final = Router(
        model_list=[
            {
                **_deployment(
                    deployment_id,
                    {
                        "weight": 100 if deployment_id == "global" else 0,
                        "use_in_pass_through": True,
                    },
                ),
                "model_name": f"model_name_{team_id}_{deployment_id}",
                "model_info": {
                    "id": deployment_id,
                    "team_id": team_id,
                    "team_public_model_name": "test-model",
                    "blocked": blocked,
                },
            }
            for deployment_id, team_id, blocked in (
                ("global", "team-a", False),
                ("scoped", "team-a", False),
                ("blocked", "team-a", True),
                ("foreign", "other-team", False),
            )
        ],
        num_retries=0,
    )

    for weights, expected in (
        ({"test-model": {"global": 0, "scoped": 100, "blocked": 100, "foreign": 100}}, "scoped"),
        ({"test-model": {"global": 100, "scoped": 0}}, "global"),
        ({"test-model": {"foreign": 100}}, "global"),
        ({"test-model": {"blocked": 100}}, "global"),
        (None, "global"),
    ):
        result = getattr(router, selector)(
            model="test-model",
            request_kwargs={"metadata": {"user_api_key_team_id": "team-a"}, "_router_weights": weights},
        )
        deployment = await result if isawaitable(result) else result
        assert deployment["model_info"]["id"] == expected


def test_scoped_weights_approximate_the_configured_split() -> None:
    router = Router(model_list=[_deployment("primary"), _deployment("secondary")], num_retries=0)
    counts = Counter(
        router.get_available_deployment(
            model="test-model",
            request_kwargs={"_router_weights": {"test-model": {"primary": 80, "secondary": 20}}},
        )["model_info"]["id"]
        for _ in range(1000)
    )
    assert 700 < counts["primary"] < 900


@pytest.mark.parametrize(
    "metric",
    [
        {"weight": -1},
        {"weight": -0.5},
        {"weight": float("nan")},
        {"weight": float("inf")},
        {"rpm": -5},
        {"tpm": -5},
        {"rpm": "-5"},
    ],
    ids=[
        "weight-negative",
        "weight-negative-float",
        "weight-nan",
        "weight-inf",
        "rpm-negative",
        "tpm-negative",
        "rpm-negative-string",
    ],
)
def test_router_rejects_a_negative_or_non_finite_shuffle_metric(metric: LiteLLMParamsTypedDict) -> None:
    with pytest.raises(ValueError, match=next(iter(metric))):
        Router(
            model_list=[_deployment("invalid", metric), _deployment("valid", {next(iter(metric)): 1})],  # pyright: ignore[reportArgumentType]  # metric name is dynamic
            routing_strategy="simple-shuffle",
            num_retries=0,
        )


@pytest.mark.parametrize("metric", ["rpm", "tpm"])
def test_router_rejects_a_negative_deployment_level_rpm_or_tpm(metric: str) -> None:
    with pytest.raises(ValueError, match=metric):
        Router(
            model_list=[{**_deployment("invalid", {}), metric: -5}, {**_deployment("valid", {}), metric: 1}],  # pyright: ignore[reportArgumentType]  # metric name is dynamic
            routing_strategy="simple-shuffle",
            num_retries=0,
        )


def test_fractional_weight_still_splits_traffic() -> None:
    router: Final = Router(
        model_list=[_deployment("light", {"weight": 0.25}), _deployment("heavy", {"weight": 1})],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )

    counts: Final = Counter(
        router.get_available_deployment(model="test-model")["model_info"]["id"] for _ in range(1000)
    )

    assert 100 < counts["light"] < 300


@pytest.mark.parametrize("metric", ["weight", "rpm", "tpm"])
@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")], ids=["negative", "nan", "inf"])
def test_simple_shuffle_counts_a_negative_or_non_finite_metric_as_zero(metric: str, invalid: float) -> None:
    valid: Final = {"litellm_params": {metric: 1}}
    candidates: Final = [{"litellm_params": {metric: invalid}}, valid]

    picked: Final = [simple_shuffle(lambda _: None, candidates, "group", None) for _ in range(50)]

    assert all(pick is valid for pick in picked)


def test_router_sends_no_weighted_traffic_to_a_stored_deployment_with_a_negative_weight() -> None:
    router: Final = Router(
        model_list=[_deployment("invalid", {"weight": -1}), _deployment("valid", {"weight": 1})],
        routing_strategy="simple-shuffle",
        num_retries=0,
        ignore_invalid_deployments=True,
    )

    picked: Final = {router.get_available_deployment(model="test-model")["model_info"]["id"] for _ in range(50)}

    assert picked == {"valid"}


@pytest.mark.parametrize("metric", ["weight", "rpm", "tpm"])
@pytest.mark.parametrize("ignore_invalid_deployments", [True, False])
def test_router_never_routes_to_a_deployment_added_later_with_a_negative_metric(
    metric: str, ignore_invalid_deployments: bool
) -> None:
    router: Final = Router(
        model_list=[_deployment("valid", {metric: 1})],
        routing_strategy="simple-shuffle",
        num_retries=0,
        ignore_invalid_deployments=ignore_invalid_deployments,
    )
    change: Final = ChangeSet(upsert=[Deployment.model_validate(_deployment("invalid", {metric: -1}))])

    if ignore_invalid_deployments:
        _ = router.apply(change)
        loaded: Final = {
            entry["model_info"]["id"]: entry["litellm_params"].get(metric) for entry in router.get_model_list()
        }
        assert loaded == {"valid": 1, "invalid": -1}
    else:
        with pytest.raises(ValueError, match="finite values of 0 or more"):
            router.apply(change)

    picked: Final = {router.get_available_deployment(model="test-model")["model_info"]["id"] for _ in range(50)}
    assert picked == {"valid"}


@pytest.mark.parametrize("metric", [{"weight": -1}, {"rpm": -1}, {"tpm": -1}, {"weight": float("nan")}], ids=str)
def test_router_keeps_serving_a_stored_model_whose_only_deployment_has_an_invalid_metric(
    metric: LiteLLMParamsTypedDict,
) -> None:
    router: Final = Router(
        model_list=[_deployment("only", metric)],
        routing_strategy="simple-shuffle",
        num_retries=0,
        ignore_invalid_deployments=True,
    )

    picked: Final = router.get_available_deployment(model="test-model")

    assert picked["model_info"]["id"] == "only"


def test_router_sends_no_weighted_traffic_to_a_stored_negative_deployment_level_rpm() -> None:
    router: Final = Router(
        model_list=[{**_deployment("invalid", {}), "rpm": -5}, {**_deployment("valid", {}), "rpm": 1}],  # pyright: ignore[reportArgumentType]  # deployment-level rpm
        routing_strategy="simple-shuffle",
        num_retries=0,
        ignore_invalid_deployments=True,
    )

    picked: Final = {router.get_available_deployment(model="test-model")["model_info"]["id"] for _ in range(50)}

    assert picked == {"valid"}


@pytest.mark.parametrize(
    ("metric", "warned"),
    [({"weight": -1}, True), ({"rpm": -1}, True), ({"tpm": -1}, True), ({"weight": "-1"}, False)],
    ids=str,
)
def test_router_warns_about_a_stored_metric_simple_shuffle_counts_as_zero(
    metric: LiteLLMParamsTypedDict, warned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="LiteLLM Router"):
        _ = Router(
            model_list=[_deployment("only", metric)],
            routing_strategy="simple-shuffle",
            num_retries=0,
            ignore_invalid_deployments=True,
        )

    field: Final = next(iter(metric))
    warnings: Final = [
        record.getMessage().split(",")[0] for record in caplog.records if "counts it as 0" in record.getMessage()
    ]
    assert warnings == ([f"Deployment 'test-model' has {field}=-1"] if warned else [])
