"""Fal AI pass-through: upstream URL to model extraction and resolution-keyed spend tracking."""

from collections.abc import Mapping
from datetime import datetime
from typing import Final

import pytest

import litellm
from litellm.constants import EMPTY_MAPPING, USAGE_ONLY_SETTLEMENT_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.fal_ai_passthrough_logging_handler import (
    FalAIPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.provider_bills import Reply
from litellm.proxy.pass_through_endpoints.providers.registry import declared_bill
from litellm.types.utils import ImageResponse

pytestmark: Final = pytest.mark.usefixtures("local_model_cost_map")

UPSTREAM_URL: Final = "https://queue.fal.run/fal-ai/trellis-2"


def _logging_obj(call_id: str = "call-fal") -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "passthrough"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id=call_id,
        function_id="passthrough",
    )


def _bill(
    response_body: Mapping[str, object],
    request_body: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj,
    url_route: str,
    kwargs: Mapping[str, object],
    response_headers: Mapping[str, str] = EMPTY_MAPPING,
    settles_job: bool = False,
) -> PassThroughEndpointLoggingTypedDict:
    logging_obj.model_call_details[USAGE_ONLY_SETTLEMENT_KEY] = settles_job
    reply: Final = Reply(url_route, request_body, response_body, (), response_headers, logging_obj)
    logged: Final = declared_bill("fal_ai", url_route, lambda: reply, kwargs, datetime.now(), datetime.now())
    assert logged is not None
    return logged


def test_is_fal_ai_route_matches_only_the_fal_ai_provider():
    assert FalAIPassthroughLoggingHandler.is_fal_ai_route(UPSTREAM_URL, "fal_ai") is True
    assert FalAIPassthroughLoggingHandler.is_fal_ai_route(UPSTREAM_URL, "deepgram") is False
    assert FalAIPassthroughLoggingHandler.is_fal_ai_route(UPSTREAM_URL, None) is False


def test_handler_extracts_model_urls_and_resolution_keyed_cost():
    upstream_body: Final = {
        "model_glb": {"url": "https://fal.media/model.glb", "content_type": "model/gltf-binary"},
        "images": [{"url": "https://fal.media/preview.png"}],
        "timings": {"inference": 1.2},
    }
    logging_obj: Final = _logging_obj()
    expected_cost: Final = litellm.model_cost["fal_ai/fal-ai/trellis-2"]["output_cost_per_image_1536"]

    handler_result = _bill(
        response_body=upstream_body,
        request_body={"image_url": "https://example.com/in.png", "resolution": 1536},
        logging_obj=logging_obj,
        url_route=UPSTREAM_URL,
        kwargs={"litellm_params": {"metadata": {}}},
    )

    result = handler_result["result"]
    assert isinstance(result, ImageResponse)
    assert [image.url for image in result.data or ()] == [
        "https://fal.media/model.glb",
        "https://fal.media/preview.png",
    ]
    assert result._hidden_params["response_cost"] == pytest.approx(expected_cost)
    assert handler_result["kwargs"]["model"] == "fal-ai/trellis-2"
    assert handler_result["kwargs"]["custom_llm_provider"] == "fal_ai"
    assert handler_result["kwargs"]["response_cost"] == pytest.approx(expected_cost)
    assert handler_result["kwargs"]["litellm_params"] == {"metadata": {}}
    assert logging_obj.model == "fal-ai/trellis-2"
    assert logging_obj.model_call_details["model"] == "fal-ai/trellis-2"
    assert logging_obj.model_call_details["custom_llm_provider"] == "fal_ai"
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(expected_cost)


def test_handler_charges_nothing_and_names_the_model_for_queue_status_and_result_polls():
    for upstream_url in (
        "https://queue.fal.run/fal-ai/trellis-2/requests/req-1/status",
        "https://queue.fal.run/fal-ai/trellis-2/requests/req-1",
    ):
        logging_obj: Final = _logging_obj()
        handler_result = _bill(
            response_body={"status": "COMPLETED"},
            request_body={},
            logging_obj=logging_obj,
            url_route=upstream_url,
            kwargs={},
        )
        assert handler_result["kwargs"]["model"] == "fal-ai/trellis-2"
        assert handler_result["kwargs"]["response_cost"] is None
        assert logging_obj.model_call_details["response_cost"] is None


def test_handler_charges_flat_video_queue_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/test-flat-video",
        {"litellm_provider": "fal_ai", "mode": "video_generation", "output_cost_per_video": 0.37},
    )
    result: Final = _bill(
        response_body={"request_id": "req-1", "status": "IN_QUEUE"},
        request_body={},
        logging_obj=_logging_obj(),
        url_route="https://queue.fal.run/fal-ai/test-flat-video",
        kwargs={},
    )
    assert result["kwargs"]["response_cost"] == pytest.approx(0.37)


def test_handler_charges_for_queue_submit():
    handler_result = _bill(
        response_body={"request_id": "req-1", "status": "IN_QUEUE"},
        request_body={"image_url": "https://example.com/in.png", "resolution": 1536},
        logging_obj=_logging_obj(),
        url_route="https://queue.fal.run/fal-ai/trellis-2",
        kwargs={},
    )
    assert handler_result["kwargs"]["model"] == "fal-ai/trellis-2"
    assert handler_result["kwargs"]["response_cost"] == pytest.approx(
        litellm.model_cost["fal_ai/fal-ai/trellis-2"]["output_cost_per_image_1536"]
    )


def test_handler_strips_queue_base_path_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FAL_AI_QUEUE_API_BASE", "https://gw.example/fal/queue")
    handler_result = _bill(
        response_body={"request_id": "req-1", "status": "IN_QUEUE"},
        request_body={"image_url": "https://example.com/in.png", "resolution": 1536},
        logging_obj=_logging_obj(),
        url_route="https://gw.example/fal/queue/fal-ai/trellis-2",
        kwargs={},
    )

    assert handler_result["kwargs"]["model"] == "fal-ai/trellis-2"
    assert handler_result["kwargs"]["response_cost"] == pytest.approx(
        litellm.model_cost["fal_ai/fal-ai/trellis-2"]["output_cost_per_image_1536"]
    )


def test_handler_without_url_values_returns_empty_image_response_and_no_cost():
    handler_result = _bill(
        response_body={"status": "COMPLETED"},
        request_body={},
        logging_obj=_logging_obj(),
        url_route="https://queue.fal.run/fal-ai/no-such-model",
        kwargs={},
    )

    assert isinstance(handler_result["result"], ImageResponse)
    assert not handler_result["result"].data
    assert handler_result["kwargs"]["response_cost"] is None
    assert handler_result["kwargs"]["model"] == "fal-ai/no-such-model"


_UNIT_PRICED_MODEL: Final = "synthetic/unit-priced-3d/text-to-3d"
_UNIT_PRICED_APP: Final = "synthetic/unit-priced-3d"


@pytest.mark.parametrize(
    ("path", "headers", "settles_job", "expected"),
    [
        ("/text-to-3d", {}, False, None),
        ("/requests/req-1/status", {"x-fal-billable-units": "20"}, True, None),
        ("/requests/req-1/cancel", {"x-fal-billable-units": "20"}, True, None),
        ("/requests/req-1", {}, True, None),
        ("/requests/req-1", {"x-fal-billable-units": "20"}, True, 20 * 0.03),
        ("/requests/req-1", {"x-fal-billable-units": "20"}, False, None),
    ],
)
def test_handler_charges_a_unit_priced_model_only_when_the_proxy_settles_the_job_from_reported_units(
    monkeypatch: pytest.MonkeyPatch, path: str, headers: dict[str, str], settles_job: bool, expected: float | None
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"fal_ai/{_UNIT_PRICED_MODEL}",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.03},
    )
    logging_obj: Final = _logging_obj()
    handler_result: Final = _bill(
        response_body={"model_mesh": {"url": "https://fal.media/model.glb"}},
        request_body={"model": _UNIT_PRICED_MODEL} if settles_job else {"prompt": "a chair"},
        logging_obj=logging_obj,
        url_route=f"https://queue.fal.run/{_UNIT_PRICED_APP}{path}",
        kwargs={},
        response_headers=headers,
        settles_job=settles_job,
    )
    approx_expected: Final = None if expected is None else pytest.approx(expected)
    assert handler_result["kwargs"]["model"] == (
        _UNIT_PRICED_MODEL if path == "/text-to-3d" or settles_job else _UNIT_PRICED_APP
    )
    assert handler_result["kwargs"]["response_cost"] == approx_expected
    assert handler_result["result"]._hidden_params["response_cost"] == approx_expected
    assert logging_obj.model_call_details["response_cost"] == approx_expected


def test_handler_charges_a_priced_submit_whose_path_only_resembles_a_job_url(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "acme/app/requests/x/draw"
    monkeypatch.setitem(
        litellm.model_cost,
        f"fal_ai/{model}",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image": 0.04},
    )
    handler_result: Final = _bill(
        response_body={"request_id": "req-1"},
        request_body={"prompt": "a red boat", "num_images": 2},
        logging_obj=_logging_obj(),
        url_route=f"https://queue.fal.run/{model}",
        kwargs={},
    )
    assert handler_result["kwargs"]["model"] == model
    assert handler_result["kwargs"]["response_cost"] == pytest.approx(0.08)


def test_handler_keeps_a_submit_priced_model_free_on_a_result_that_reports_units() -> None:
    handler_result: Final = _bill(
        response_body={"model_glb": {"url": "https://fal.media/model.glb"}},
        request_body={},
        logging_obj=_logging_obj(),
        url_route="https://queue.fal.run/fal-ai/trellis-2/requests/req-1",
        kwargs={},
        response_headers={"x-fal-billable-units": "20"},
        settles_job=True,
    )
    assert handler_result["kwargs"]["response_cost"] is None
