"""
LIT-7701 attributes a pre_call_hook rejection's failure log to the model
group's single deployment (``model_id`` and ``custom_llm_provider``) and flags
it with ``PROXY_REJECTED_BEFORE_ROUTING_KEY``. The deployment health metrics
must keep treating such rejects as "no deployment picked": a key rate limit or
guardrail block never reached the deployment, so it must not flip
``litellm_deployment_state`` to partial outage or count as a deployment failure
response. A failure raised after the router picked a deployment (a post-call
guardrail block, a provider error) carries no flag and keeps its deployment labels.
"""

from typing import Final

import httpx
import pytest
from fastapi import HTTPException
from prometheus_client import REGISTRY

import litellm
from litellm import Router
from litellm.constants import PROXY_REJECTED_BEFORE_ROUTING_KEY
from litellm.exceptions import GuardrailRaisedException, MalformedRequestFieldError
from litellm.integrations.prometheus import PrometheusLogger
from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError
from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.responses.litellm_completion_transformation.transformation import _redacted_history_error
from litellm.router_api import RoutingContext
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback
from litellm.types.utils import ImageResponse


@pytest.fixture(autouse=True)
def cleanup_prometheus_registry():
    for collector in list(REGISTRY._collector_to_names.keys()):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass

    yield

    for collector in list(REGISTRY._collector_to_names.keys()):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


def _attributed_failure_kwargs(exception: Exception, rejected_before_routing: bool) -> dict:
    return {
        "model": "openai/gpt-4.1",
        "litellm_params": {
            "custom_llm_provider": "openai",
            "metadata": {"model_info": {"id": "dep-1"}, "model_group": "internal-model"},
            **({PROXY_REJECTED_BEFORE_ROUTING_KEY: True} if rejected_before_routing else {}),
        },
        "standard_logging_object": {
            "model_id": "dep-1",
            "model_group": "internal-model",
            "api_base": "https://api.openai.com",
            "metadata": {},
        },
        "exception": exception,
    }


def _model_id_values(metric) -> set[str]:
    index = metric._labelnames.index("model_id")
    return {sample_key[index] for sample_key in metric._metrics}


class _ProviderError(Exception):
    status_code = 500


@pytest.mark.parametrize(
    "rejection",
    [
        HTTPException(status_code=403, detail="guardrail blocked"),
        ProxyException(message="budget exceeded", type="budget_exceeded", param=None, code=400),
        ProxyRateLimitError(detail={"error": "key rpm limit"}),
        GuardrailRaisedException(guardrail_name="pii", message="blocked", status_code=403),
    ],
    ids=["http_exception", "proxy_exception", "proxy_rate_limit", "guardrail_raised"],
)
def test_attributed_proxy_reject_leaves_deployment_healthy(rejection: Exception):
    logger = PrometheusLogger()

    logger.set_llm_deployment_failure_metrics(_attributed_failure_kwargs(rejection, rejected_before_routing=True))

    assert logger.litellm_deployment_state._metrics == {}
    assert _model_id_values(logger.litellm_deployment_failure_responses) == {""}
    assert _model_id_values(logger.litellm_deployment_total_requests) == {""}


@pytest.mark.parametrize(
    "failure",
    [
        _ProviderError("upstream 500"),
        GuardrailRaisedException(guardrail_name="pii", message="response blocked", status_code=400),
    ],
    ids=["provider_error", "post_call_guardrail"],
)
def test_failure_after_routing_still_marks_deployment_partial_outage(failure: Exception):
    logger = PrometheusLogger()

    logger.set_llm_deployment_failure_metrics(_attributed_failure_kwargs(failure, rejected_before_routing=False))

    assert _model_id_values(logger.litellm_deployment_state) == {"dep-1"}
    assert _model_id_values(logger.litellm_deployment_failure_responses) == {"dep-1"}
    assert logger.litellm_deployment_success_responses._metrics == {}


@pytest.mark.parametrize(
    "rejection",
    [
        MalformedRequestFieldError(
            message="tools: Input should be a valid list", model="internal-model", llm_provider="openai"
        ),
        _redacted_history_error(("resp_1",), "internal-model", "openai"),
    ],
    ids=["malformed_field", "redacted_previous_response"],
)
def test_pre_call_rejection_after_routing_leaves_deployment_healthy(rejection: Exception) -> None:
    logger: Final = PrometheusLogger()

    logger.set_llm_deployment_failure_metrics(_attributed_failure_kwargs(rejection, rejected_before_routing=False))

    assert logger.litellm_deployment_state._metrics == {}
    assert _model_id_values(logger.litellm_deployment_failure_responses) == {""}


def _billed_answer() -> ImageResponse:
    return ImageResponse(created=1, data=[])


@pytest.mark.parametrize(
    "refusal",
    [
        ImageRefusalError(
            message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
            model="gemini-3.1-flash-image",
            llm_provider="gemini",
            response=httpx.Response(400, request=httpx.Request("POST", "https://gemini.invalid")),
            provider_specific_fields={"finish_reason": "IMAGE_SAFETY"},
            billed_answer=_billed_answer(),
        ),
        UnservedImageError(
            message="Gemini returned no image, finishReason=STOP",
            model="gemini-3.1-flash-image",
            llm_provider="gemini",
            response=httpx.Response(422, request=httpx.Request("POST", "https://gemini.invalid")),
            billed_answer=_billed_answer(),
        ),
    ],
    ids=["refused_prompt", "answer_without_an_image"],
)
def test_image_prompt_answered_without_an_image_leaves_deployment_healthy(refusal: Exception) -> None:
    logger: Final = PrometheusLogger()

    logger.set_llm_deployment_failure_metrics(_attributed_failure_kwargs(refusal, rejected_before_routing=False))

    assert {
        sample.labels["model_id"]: sample.value for sample in logger.litellm_deployment_state.collect()[0].samples
    } == {"dep-1": 0.0}
    assert logger.litellm_deployment_failure_responses._metrics == {}
    assert _model_id_values(logger.litellm_deployment_success_responses) == {"dep-1"}
    assert _model_id_values(logger.litellm_deployment_total_requests) == {"dep-1"}


def _deployment_states(model_id: str) -> list[float]:
    return [
        sample.value
        for family in REGISTRY.collect()
        for sample in family.samples
        if sample.name == "litellm_deployment_state" and sample.labels["model_id"] == model_id
    ]


async def test_a_cooled_down_deployment_reads_healthy_again_after_its_next_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "my-chat",
                "litellm_params": {"model": "openai/gpt-4.1", "api_key": "<API_KEY>"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    served: Final = {
        "litellm_model_name": "gpt-4.1",
        "model_id": "dep-1",
        "api_base": "https://api.openai.com/v1/",
        "api_provider": "openai",
    }
    logger.set_deployment_healthy(**{**served, "model_id": "dep-2"})

    logger.set_deployment_partial_outage(**served)
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=429, cooldown_time=5
    )
    assert set(_deployment_states("dep-1")) == {2}

    logger.set_deployment_healthy(**served)
    assert set(_deployment_states("dep-1")) == {0}
    assert _deployment_states("dep-2") == [0]


def test_calls_without_a_deployment_id_do_not_share_a_state() -> None:
    logger: Final = PrometheusLogger()
    logger.set_deployment_partial_outage(litellm_model_name="a", model_id="", api_base="", api_provider="openai")
    logger.set_deployment_healthy(litellm_model_name="b", model_id="", api_base="", api_provider="openai")

    assert sorted(_deployment_states("")) == [0, 1]
