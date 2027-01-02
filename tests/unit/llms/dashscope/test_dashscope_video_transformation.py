"""
Tests for DashScope (Wan 3.0 / Wan 2.7 / HappyHorse) video generation transformation.
"""

import base64
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final
from unittest.mock import Mock

import httpx
import pytest
import respx

import litellm
from litellm import get_model_info
from litellm.cost.video.pricing import video_generation_cost
from litellm.exceptions import UnsupportedParamsError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.dashscope.qwen_ai_platform import QwenAIPlatformVideoConfig
from litellm.llms.dashscope.qwencloud import QwenCloudVideoConfig
from litellm.llms.dashscope.videos.transformation import (
    DashScopeVideoConfig,
    DashScopeVideoError,
    _parse_task_response,
    _video_url_from_task,
)
from litellm.proxy.auth.auth_checks import _can_object_call_model
from litellm.proxy.auth.auth_utils import _resolve_model_id_with_router
from litellm.router import Router
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes
from litellm.types.videos.utils import (
    decode_video_id_with_provider,
    encode_video_id_with_provider,
)
from litellm.videos.main import (
    avideo_content,
    avideo_generation,
    avideo_status,
    video_content,
    video_generation,
    video_status,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

API_BASE = "https://dashscope.aliyuncs.com"
SYNTHESIS_URL = f"{API_BASE}/api/v1/services/aigc/video-generation/video-synthesis"
TASK_ID = "17ed7e50"
OSS_URL = "https://oss.example.com/video.mp4"
VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42"


def _mock_response(payload: dict, status_code: int = 200) -> Mock:
    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = payload
    mock_response.status_code = status_code
    mock_response.headers = httpx.Headers()
    return mock_response


def _succeeded_task_payload() -> dict:
    return {"output": {"task_id": TASK_ID, "task_status": "SUCCEEDED", "video_url": OSS_URL}}


def _content_transport(sent: list[str]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        if str(request.url) == OSS_URL:
            return httpx.Response(200, content=VIDEO_BYTES)
        return httpx.Response(200, json=_succeeded_task_payload())

    return httpx.MockTransport(respond)


def _write_png(tmp_path: Path) -> Path:
    path: Final = tmp_path / "first.png"
    path.write_bytes(PNG_BYTES)
    return path


def _create(params: dict, model: str = "wan3.0-video", prompt: str = "a cat on a roof", drop_params: bool = False):
    return DashScopeVideoConfig().transform_video_create_request(
        model=model,
        prompt=prompt,
        api_base=API_BASE,
        video_create_optional_request_params=params,
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )


class TestDashScopeVideoCreateRequest:
    def test_body_is_nested_into_input_and_parameters(self):
        """DashScope rejects a flat Sora-shaped body: prompt and media belong
        under ``input``, everything else under ``parameters``."""
        data, files, url = _create({"resolution": "720P", "duration": 10, "ratio": "16:9"})

        assert url == SYNTHESIS_URL
        assert files == ()
        assert data == {
            "model": "wan3.0-video",
            "input": {"prompt": "a cat on a roof"},
            "parameters": {"resolution": "720P", "ratio": "16:9", "duration": 10},
        }

    def test_prompt_only_request_omits_parameters_block(self):
        """With nothing to configure, DashScope's documented text-to-video body
        is just model + input, so no empty parameters block is sent."""
        data, _, _ = _create({})

        assert data == {"model": "wan3.0-video", "input": {"prompt": "a cat on a roof"}}

    def test_media_array_passes_through_into_input(self):
        media = [
            {"type": "reference_image", "url": "https://x/1.png"},
            {"type": "reference_audio", "url": "https://x/1.mp3"},
        ]
        data, _, _ = _create({"media": media, "duration": 5})

        assert data["input"]["media"] == media
        assert "media" not in data["parameters"]

    def test_negative_prompt_goes_to_input_not_parameters(self):
        data, _, _ = _create({"negative_prompt": "blurry", "seed": 7})

        assert data["input"]["negative_prompt"] == "blurry"
        assert data["parameters"] == {"seed": 7}

    def test_reference_video_is_accepted_as_a_media_entry(self):
        """Input video seconds are billed from the completed task's usage, so a
        reference_video entry is sent through like any other media."""
        media = [{"type": "reference_video", "url": "https://x/v.mp4"}]

        data, _, _ = _create({"media": media, "duration": 5}, model="happywan")

        assert data["input"]["media"] == media
        assert data["parameters"] == {"duration": 5}

    @pytest.mark.parametrize("model", ["wan2.7-t2v", "happyhorse-1.0-t2v"])
    def test_a_tier_the_model_is_not_offered_at_raises_unless_dropped(self, model):
        """Regression: 480P on a model with no 480P tier was sent, failed on DashScope's
        side after the create succeeded, and was billed at the 1080P rate."""
        with pytest.raises(UnsupportedParamsError, match="720P, 1080P") as raised:
            _create({"resolution": "480P", "duration": 5}, model=model)

        assert raised.value.status_code == 400

        dropped, _, _ = DashScopeVideoConfig().transform_video_create_request(
            model=model,
            prompt="a cat on a roof",
            api_base=API_BASE,
            video_create_optional_request_params={"resolution": "480P", "duration": 5},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )
        assert dropped["parameters"] == {"duration": 5}

    @pytest.mark.parametrize(
        "params",
        [
            {"seed": "abc"},
            {"seed": -1},
            {"watermark": "no"},
            {"dynamic_range": "HDR"},
            {"dashscope_parameters": {"prompt_extend": "yes"}},
            {"dashscope_parameters": {"duration": "5"}},
        ],
    )
    def test_malformed_parameters_raise_unless_dropped(self, params):
        """Regression: a seed of "abc" was sent, DashScope created the task, then failed
        it, and the caller was billed the full price for a video that never existed."""
        with pytest.raises(UnsupportedParamsError, match="invalid") as raised:
            _create({**params, "resolution": "720P"})

        assert raised.value.status_code == 400

        dropped, _, _ = DashScopeVideoConfig().transform_video_create_request(
            model="wan3.0-video",
            prompt="a cat on a roof",
            api_base=API_BASE,
            video_create_optional_request_params={**params, "resolution": "720P"},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )
        assert dropped["parameters"] == {"resolution": "720P"}

    @pytest.mark.parametrize("model", ["wan3.0-video", "happyhorse-1.1-t2v", "a-model-not-in-the-cost-map"])
    def test_a_tier_the_model_is_priced_at_is_sent(self, model):
        data, _, _ = _create({"resolution": "480P"}, model=model)

        assert data["parameters"] == {"resolution": "480P"}


# DashScope HappyWan API reference: media array limits and combinations, duration range 2-45 seconds, output size
# table per resolution tier, and the 4K-only ratios and dynamic_range hdr option. Read 2026-12-31.
_HAPPYWAN_MODELS: Final = ("happywan", "happywan-prime", "happywan-prime-us")
_HAPPYWAN_4K_MODELS: Final = ("happywan-prime", "happywan-prime-us")
_HAPPYWAN_PROVIDERS: Final = ("dashscope", "qwencloud", "qwen_ai_platform")
_HAPPYWAN_MIN_DURATION: Final = 2
_HAPPYWAN_MAX_DURATION: Final = 45
_HAPPYWAN_FRAMES: Final[dict[str, dict[str, str]]] = {
    "480p": {
        "16:9": "854x480",
        "4:3": "752x560",
        "1:1": "640x640",
        "3:4": "560x752",
        "9:16": "480x854",
        "21:9": "992x432",
    },
    "720p": {
        "16:9": "1280x720",
        "4:3": "1112x834",
        "1:1": "960x960",
        "3:4": "834x1112",
        "9:16": "720x1280",
        "21:9": "1470x630",
    },
    "1080p": {
        "16:9": "1920x1080",
        "4:3": "1664x1248",
        "1:1": "1440x1440",
        "3:4": "1248x1664",
        "9:16": "1080x1920",
        "21:9": "2206x946",
    },
    "4k": {
        "16:9": "3840x2160",
        "4:3": "3336x2502",
        "1:1": "2880x2880",
        "3:4": "2502x3336",
        "9:16": "2160x3840",
        "21:9": "4410x1890",
        "UHD": "3840x2160",
        "DCI": "4096x2160",
    },
}
_HAPPYWAN_MEDIA_LIMITS: Final[dict[str, int]] = {
    "first_frame": 1,
    "last_frame": 1,
    "reference_image": 50,
    "reference_video": 10,
    "reference_audio": 10,
}
_HAPPYWAN_TIER_CASES: Final = tuple(
    (model, tier)
    for model in _HAPPYWAN_MODELS
    for tier in _HAPPYWAN_FRAMES
    if tier != "4k" or model in _HAPPYWAN_4K_MODELS
)
_HAPPYWAN_FRAME_CASES: Final = tuple(
    (model, tier, ratio, pixels)
    for model in _HAPPYWAN_MODELS
    for tier, frames in _HAPPYWAN_FRAMES.items()
    if tier != "4k" or model in _HAPPYWAN_4K_MODELS
    for ratio, pixels in frames.items()
)
_HAPPYWAN_RATIO_CASES: Final = tuple((model, tier, ratio) for model, tier, ratio, _ in _HAPPYWAN_FRAME_CASES)
_HAPPYWAN_BILLING_SIZE_CASES: Final = (
    *tuple(
        (model, size, tier)
        for model in _HAPPYWAN_MODELS
        for tier, size in (
            ("480p", "854x480"),
            ("480p", "752x560"),
            ("720p", "1280x720"),
            ("720p", "1112x834"),
            ("1080p", "1920x1080"),
            ("1080p", "2206x946"),
        )
    ),
    *tuple(
        (model, size, "4k" if model in _HAPPYWAN_4K_MODELS else "1080p")
        for model in _HAPPYWAN_MODELS
        for size in ("3840x2160", "4096x2160", "4410x1890", "2160x3840")
    ),
)
_HAPPYWAN_DELIVERED_TIER_CASES: Final = tuple(
    (model, tier, sr, dynamic_range)
    for model in _HAPPYWAN_MODELS
    for tier, sr, dynamic_range in (
        ("480p", 480, None),
        ("720p", 720, None),
        ("1080p", 1080, None),
        *((("4k", 2160, None), ("4k_hdr", 2160, "hdr")) if model in _HAPPYWAN_4K_MODELS else ()),
    )
)


def _media_entries(media_type: str, count: int) -> list[dict[str, str]]:
    return [{"type": media_type, "url": f"https://x/{media_type}/{index}.bin"} for index in range(count)]


def _queued_video(model: str, request_data: dict, provider: str = "dashscope"):
    return DashScopeVideoConfig().transform_video_create_response(
        model=model,
        raw_response=_mock_response({"output": {"task_status": "PENDING", "task_id": "t1"}}),
        logging_obj=None,
        custom_llm_provider=provider,
        request_data=request_data,
    )


def _delivered_video(usage: dict, model: str | None = None):
    payload: dict = {
        "output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
        "usage": usage,
    }
    if model is not None:
        payload["model"] = model
    return DashScopeVideoConfig().transform_video_status_retrieve_response(
        raw_response=_mock_response(payload), logging_obj=None, custom_llm_provider="dashscope"
    )


def _video_cost(video_obj, model: str, provider: str = "dashscope") -> float:
    info = get_model_info(model=model, custom_llm_provider=provider)
    return video_generation_cost(
        model=model,
        duration_seconds=video_obj.usage["duration_seconds"],
        model_info=info,
        video_resolution=video_obj.usage["video_resolution"],
    )


def _video_status_cost(video_obj, model: str, provider: str = "dashscope") -> float:
    return litellm.completion_cost(
        completion_response=video_obj,
        model=model,
        custom_llm_provider=provider,
        call_type=CallTypes.video_retrieve.value,
    )


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeHappyWan:
    def test_the_smart_duration_default_requires_an_explicit_duration(self):
        """HappyWan defaults to duration -1, which DashScope resolves after the
        create call that litellm bills, so an omitted duration would record $0."""
        with pytest.raises(UnsupportedParamsError, match="explicit duration") as raised:
            _create({"resolution": "720P"}, model="happywan")

        assert raised.value.status_code == 400

        data, _, _ = _create({"resolution": "720P", "duration": 5}, model="happywan")

        assert data["parameters"] == {"resolution": "720P", "duration": 5}

    def test_smart_duration_requested_explicitly_is_rejected(self):
        with pytest.raises(UnsupportedParamsError, match="explicit duration"):
            _create({"duration": -1, "resolution": "720P"}, model="happywan-prime")

    def test_a_malformed_duration_dropped_under_drop_params_still_hits_the_smart_default(self):
        with pytest.raises(UnsupportedParamsError, match="explicit duration"):
            DashScopeVideoConfig().transform_video_create_request(
                model="happywan",
                prompt="a cat on a roof",
                api_base=API_BASE,
                video_create_optional_request_params={"duration": "5", "resolution": "720P"},
                litellm_params=GenericLiteLLMParams(drop_params=True),
                headers={},
            )

    def test_4k_hdr_is_accepted_where_the_model_is_priced_for_it(self):
        data, _, _ = _create({"duration": 5, "resolution": "4K", "dynamic_range": "hdr"}, model="happywan-prime")

        assert data["parameters"] == {"duration": 5, "resolution": "4K", "dynamic_range": "hdr"}

    @pytest.mark.parametrize(
        "model,params,expected_tiers",
        [
            ("happywan", {"resolution": "4K"}, "480P, 720P, 1080P"),
            ("happywan-prime", {"resolution": "1080P", "dynamic_range": "hdr"}, "480P, 720P, 1080P, 4K, 4K HDR"),
        ],
    )
    def test_a_tier_the_model_is_not_offered_at_raises_unless_dropped(self, model, params, expected_tiers):
        with pytest.raises(UnsupportedParamsError, match=expected_tiers) as raised:
            _create({**params, "duration": 5}, model=model)

        assert raised.value.status_code == 400

        dropped, _, _ = DashScopeVideoConfig().transform_video_create_request(
            model=model,
            prompt="a cat on a roof",
            api_base=API_BASE,
            video_create_optional_request_params={**params, "duration": 5},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )
        assert dropped["parameters"] == {"duration": 5}

    @pytest.mark.parametrize(
        "model,expected_resolution",
        [("happywan", "1080P"), ("happywan-prime", "4K")],
    )
    def test_a_size_above_the_models_top_tier_bills_at_its_top_tier(self, model, expected_resolution):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"size": "3840x2160"}, model=model, drop_params=False
        )

        assert mapped == {"ratio": "16:9", "resolution": expected_resolution}

    def test_queued_4k_hdr_video_reports_its_tier_for_billing(self):
        video_obj = DashScopeVideoConfig().transform_video_create_response(
            model="happywan-prime",
            raw_response=_mock_response({"output": {"task_status": "PENDING", "task_id": "t1"}}),
            logging_obj=None,
            custom_llm_provider="dashscope",
            request_data={"parameters": {"duration": 5, "resolution": "4K", "dynamic_range": "hdr"}},
        )

        assert video_obj.usage == {"duration_seconds": 5.0, "video_resolution": "4k_hdr"}

    @pytest.mark.parametrize(
        "dynamic_range,expected_resolution",
        [("hdr", "4k_hdr"), ("sdr", "4k"), (None, "4k")],
    )
    def test_delivered_4k_reports_hdr_only_when_dashscope_says_so(self, dynamic_range, expected_resolution):
        usage = {"duration": 4.0, "SR": 2160, "ratio": "16:9"}
        if dynamic_range is not None:
            usage["dynamic_range"] = dynamic_range
        payload = {
            "output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
            "usage": usage,
        }

        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(payload), logging_obj=None, custom_llm_provider="dashscope"
        )

        assert video_obj.usage == {"duration_seconds": 4.0, "video_resolution": expected_resolution}

    def test_4k_hdr_usage_bills_at_the_4k_hdr_rate(self):
        from litellm import get_model_info
        from litellm.cost.video.pricing import video_generation_cost

        payload = {
            "output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
            "usage": {"duration": 4.0, "SR": 2160, "dynamic_range": "hdr"},
        }
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(payload), logging_obj=None, custom_llm_provider="dashscope"
        )
        info = get_model_info(model="happywan-prime", custom_llm_provider="dashscope")

        cost = video_generation_cost(
            model="happywan-prime",
            duration_seconds=video_obj.usage["duration_seconds"],
            model_info=info,
            video_resolution=video_obj.usage["video_resolution"],
        )

        assert cost == pytest.approx(4 * info["output_cost_per_second_4k_hdr"])
        assert info["output_cost_per_second_4k_hdr"] > info["output_cost_per_second_4k"]


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeHappyWanSizes:
    @pytest.mark.parametrize("model,tier,ratio,pixels", _HAPPYWAN_FRAME_CASES)
    def test_every_documented_size_maps_to_its_tier_and_a_matching_ratio(self, model, tier, ratio, pixels):
        mapped = DashScopeVideoConfig().map_openai_params({"size": pixels}, model, drop_params=False)

        assert _HAPPYWAN_FRAMES[tier][ratio] == pixels
        assert mapped["resolution"] == tier.upper()
        assert mapped["ratio"] in {name for name, listed in _HAPPYWAN_FRAMES[tier].items() if listed == pixels}

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("ratio", ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9"))
    def test_a_ratio_shaped_size_maps_to_only_that_ratio(self, model, ratio):
        mapped = DashScopeVideoConfig().map_openai_params({"size": ratio}, model, drop_params=False)

        assert mapped == {"ratio": ratio}

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("ratio,expected", [("32:9", "21:9"), ("17:9", "16:9"), ("5:4", "4:3")])
    def test_a_ratio_shaped_size_dashscope_has_no_name_for_snaps_to_the_nearest(self, model, ratio, expected):
        mapped = DashScopeVideoConfig().map_openai_params({"size": ratio}, model, drop_params=False)

        assert mapped == {"ratio": expected}

    @pytest.mark.parametrize(
        "model,size,expected",
        [
            ("happywan", "2560x1080", {"ratio": "21:9", "resolution": "1080P"}),
            ("happywan", "1024x1024", {"ratio": "1:1", "resolution": "1080P"}),
            ("happywan", "500x500", {"ratio": "1:1", "resolution": "480P"}),
            ("happywan", "700x400", {"ratio": "16:9", "resolution": "480P"}),
            ("happywan", "4000x2250", {"ratio": "16:9", "resolution": "1080P"}),
            ("happywan-prime", "1024x1024", {"ratio": "1:1", "resolution": "1080P"}),
            ("happywan-prime", "2560x1080", {"ratio": "21:9", "resolution": "1080P"}),
            ("happywan-prime", "4000x2250", {"ratio": "16:9", "resolution": "4K"}),
            ("happywan-prime", "500x500", {"ratio": "1:1", "resolution": "480P"}),
            ("happywan-prime", "700x400", {"ratio": "16:9", "resolution": "480P"}),
            ("happywan-prime-us", "4000x2250", {"ratio": "16:9", "resolution": "4K"}),
            ("happywan-prime-us", "2560x1080", {"ratio": "21:9", "resolution": "1080P"}),
        ],
    )
    def test_a_size_that_is_not_a_documented_frame_snaps_to_its_tier_and_nearest_ratio(self, model, size, expected):
        mapped = DashScopeVideoConfig().map_openai_params({"size": size}, model, drop_params=False)

        assert mapped == expected

    @pytest.mark.parametrize(
        "size,expected_ratio",
        [
            ("3840x2160", "16:9"),
            ("3336x2502", "4:3"),
            ("2880x2880", "1:1"),
            ("2502x3336", "3:4"),
            ("2160x3840", "9:16"),
            ("4410x1890", "21:9"),
            ("4096x2160", "16:9"),
        ],
    )
    def test_4k_sizes_on_happywan_clamp_to_its_top_tier_and_nearest_ratio(self, size, expected_ratio):
        mapped = DashScopeVideoConfig().map_openai_params({"size": size}, model="happywan", drop_params=False)

        assert mapped == {"ratio": expected_ratio, "resolution": "1080P"}

    @pytest.mark.parametrize("size", ["big", "a:b", "1280", "0x720", "16:0", "", 1280])
    def test_a_malformed_size_raises_unless_dropped(self, size):
        with pytest.raises(UnsupportedParamsError, match="size must be WIDTHxHEIGHT or a WIDTH:HEIGHT ratio") as raised:
            DashScopeVideoConfig().map_openai_params({"size": size}, "happywan", drop_params=False)

        assert raised.value.status_code == 400

        dropped = DashScopeVideoConfig().map_openai_params({"size": size}, "happywan", drop_params=True)
        assert dropped == {}

    @pytest.mark.parametrize(
        "config",
        [QwenCloudVideoConfig(), QwenAIPlatformVideoConfig()],
    )
    @pytest.mark.parametrize(
        "model,size,expected",
        [
            ("happywan-prime", "4096x2160", {"ratio": "DCI", "resolution": "4K"}),
            ("happywan-prime-us", "4410x1890", {"ratio": "21:9", "resolution": "4K"}),
            ("happywan", "854x480", {"ratio": "16:9", "resolution": "480P"}),
        ],
    )
    def test_each_brand_alias_config_maps_the_same_frames(self, config, model, size, expected):
        assert config.map_openai_params({"size": size}, model, drop_params=False) == expected


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeHappyWanParameters:
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("duration", [2, 10, 45])
    def test_every_duration_within_the_documented_range_is_accepted(self, model, duration):
        data, _, _ = _create({"duration": duration, "resolution": "1080P"}, model=model)

        assert data["parameters"] == {"duration": duration, "resolution": "1080P"}

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("duration", [0, 1, 46, 100, -2])
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_a_duration_outside_the_documented_range_never_reaches_dashscope(self, model, duration, drop_params):
        with pytest.raises(
            UnsupportedParamsError,
            match=(
                f"duration must be between {_HAPPYWAN_MIN_DURATION} and {_HAPPYWAN_MAX_DURATION} seconds "
                f"for {model}, got {duration}"
            ),
        ) as raised:
            _create({"duration": duration, "resolution": "1080P"}, model=model, drop_params=drop_params)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "params",
        [
            {"reference_task_type": "auto"},
            {"return_last_frame": True},
            {"output_format": "mov"},
        ],
    )
    def test_a_new_documented_parameter_reaches_the_parameters_block(self, model, params):
        mapped = DashScopeVideoConfig().map_openai_params({**params}, model, drop_params=False)
        data, _, _ = _create({**params, "duration": 5}, model=model)

        assert mapped == params
        assert data["parameters"] == {"duration": 5, **params}

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "params,field",
        [
            ({"output_format": "avi"}, "output_format"),
            ({"return_last_frame": "yes"}, "return_last_frame"),
            ({"return_last_frame": 1}, "return_last_frame"),
            ({"reference_task_type": "foo"}, "reference_task_type"),
        ],
    )
    def test_a_malformed_new_parameter_raises_unless_dropped(self, model, params, field):
        with pytest.raises(UnsupportedParamsError, match=f"invalid {field}") as raised:
            _create({**params, "duration": 5}, model=model)

        assert raised.value.status_code == 400

        data, _, _ = _create({**params, "duration": 5}, model=model, drop_params=True)
        assert data["parameters"] == {"duration": 5}

    def test_the_supported_parameter_list_exposes_the_new_happywan_fields(self):
        supported = DashScopeVideoConfig().get_supported_openai_params("happywan")

        assert {"reference_task_type", "return_last_frame", "output_format"} <= set(supported)

    @pytest.mark.parametrize("model,tier,ratio", _HAPPYWAN_RATIO_CASES)
    def test_every_documented_ratio_is_accepted_at_its_tier(self, model, tier, ratio):
        data, _, _ = _create({"duration": 5, "resolution": tier.upper(), "ratio": ratio}, model=model)

        assert data["parameters"] == {"duration": 5, "resolution": tier.upper(), "ratio": ratio}

    @pytest.mark.parametrize("model,tier", _HAPPYWAN_TIER_CASES)
    def test_adaptive_ratio_is_accepted_at_every_tier(self, model, tier):
        data, _, _ = _create({"duration": 5, "resolution": tier.upper(), "ratio": "adaptive"}, model=model)

        assert data["parameters"]["ratio"] == "adaptive"

    @pytest.mark.parametrize(
        "model,resolution,ratio,options",
        [
            ("happywan-prime", "1080P", "DCI", "adaptive, 16:9, 4:3, 1:1, 3:4, 9:16, 21:9"),
            ("happywan-prime", "720P", "UHD", "adaptive, 16:9, 4:3, 1:1, 3:4, 9:16, 21:9"),
            ("happywan-prime-us", "480P", "DCI", "adaptive, 16:9, 4:3, 1:1, 3:4, 9:16, 21:9"),
            ("happywan-prime", "4K", "17:9", "adaptive, 16:9, 4:3, 1:1, 3:4, 9:16, 21:9, UHD, DCI"),
            ("happywan", "1080P", "DCI", "adaptive, 16:9, 4:3, 1:1, 3:4, 9:16, 21:9"),
        ],
    )
    def test_a_ratio_outside_the_requested_tier_is_rejected_with_the_tiers_options(
        self, model, resolution, ratio, options
    ):
        with pytest.raises(
            UnsupportedParamsError,
            match=f"ratio {ratio!r} is not accepted at resolution {resolution}, use one of {options}, set "
            "drop_params=True to ignore it",
        ) as raised:
            _create({"duration": 5, "resolution": resolution, "ratio": ratio}, model=model)

        assert raised.value.status_code == 400

        dropped, _, _ = _create(
            {"duration": 5, "resolution": resolution, "ratio": ratio}, model=model, drop_params=True
        )
        assert dropped["parameters"] == {"duration": 5, "resolution": resolution}

    @pytest.mark.parametrize(
        "model,resolution,ratio", [("happywan-prime", "4K", "UHD"), ("happywan-prime", "4K", "DCI")]
    )
    def test_a_4k_only_ratio_is_kept_at_4k(self, model, resolution, ratio):
        data, _, _ = _create({"duration": 5, "resolution": resolution, "ratio": ratio}, model=model)

        assert data["parameters"] == {"duration": 5, "resolution": resolution, "ratio": ratio}

    def test_happywan_4k_is_rejected_before_its_4k_ratios(self):
        with pytest.raises(UnsupportedParamsError, match="happywan is not offered at resolution '4K'") as raised:
            _create({"duration": 5, "resolution": "4K", "ratio": "DCI"}, model="happywan")

        assert raised.value.status_code == 400

        dropped, _, _ = _create({"duration": 5, "resolution": "4K", "ratio": "DCI"}, model="happywan", drop_params=True)
        assert dropped["parameters"] == {"duration": 5}

    @pytest.mark.parametrize(
        "model,size,expected",
        [
            ("happywan-prime", "4096x2160", {"ratio": "DCI", "resolution": "4K"}),
            ("happywan-prime", "3840x2160", {"ratio": "16:9", "resolution": "4K"}),
            ("happywan-prime-us", "2160x3840", {"ratio": "9:16", "resolution": "4K"}),
            ("happywan", "854x480", {"ratio": "16:9", "resolution": "480P"}),
            ("happywan", "2206x946", {"ratio": "21:9", "resolution": "1080P"}),
            ("happywan", "3840x2160", {"ratio": "16:9", "resolution": "1080P"}),
        ],
    )
    def test_a_mapped_size_passes_the_ratio_and_tier_checks(self, model, size, expected):
        mapped = DashScopeVideoConfig().map_openai_params({"size": size}, model, drop_params=False)
        assert mapped == expected

        data, _, _ = _create({**mapped, "duration": 5}, model=model)

        assert data["parameters"] == {"duration": 5, **expected}


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeHappyWanMedia:
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "media_type,limit",
        [("first_frame", 1), ("last_frame", 1), ("reference_image", 50), ("reference_audio", 10)],
    )
    def test_media_up_to_each_types_limit_is_accepted(self, model, media_type, limit):
        media = _media_entries(media_type, limit)
        data, _, _ = _create({"duration": 5, "media": media}, model=model)

        assert data["input"]["media"] == media

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_media_beyond_a_types_limit_is_rejected_even_under_drop_params(self, model, drop_params):
        media = _media_entries("reference_image", 51)
        with pytest.raises(
            UnsupportedParamsError, match="media array accepts at most 50 entries of type reference_image, got 51"
        ) as raised:
            _create({"duration": 5, "media": media}, model=model, drop_params=drop_params)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "media_type,limit,count,message",
        [
            ("first_frame", 1, 2, "at most 1 entry of type first_frame, got 2"),
            ("last_frame", 1, 2, "at most 1 entry of type last_frame, got 2"),
            ("reference_audio", 10, 11, "at most 10 entries of type reference_audio, got 11"),
        ],
    )
    def test_each_limited_media_type_reports_its_own_limit(self, model, media_type, limit, count, message):
        with pytest.raises(UnsupportedParamsError, match=message) as raised:
            _create({"duration": 5, "media": _media_entries(media_type, count)}, model=model)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_reference_media_types_combine_up_to_their_limits(self, model):
        media = [*_media_entries("reference_image", 50), *_media_entries("reference_audio", 10)]
        data, _, _ = _create({"duration": 5, "media": media, "reference_task_type": "reference"}, model=model)

        assert data["input"]["media"] == media
        assert data["parameters"]["reference_task_type"] == "reference"

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_first_frame_and_last_frame_combine(self, model):
        media = [*_media_entries("first_frame", 1), *_media_entries("last_frame", 1)]
        data, _, _ = _create({"duration": 5, "media": media}, model=model)

        assert data["input"]["media"] == media

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "media",
        [
            [*_media_entries("first_frame", 1), *_media_entries("reference_image", 1)],
            [*_media_entries("last_frame", 1), *_media_entries("reference_image", 1)],
            [*_media_entries("first_frame", 1), *_media_entries("reference_audio", 1)],
            [*_media_entries("last_frame", 1), *_media_entries("reference_audio", 1)],
        ],
    )
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_frames_cannot_be_combined_with_reference_media(self, model, media, drop_params):
        with pytest.raises(UnsupportedParamsError, match="cannot be combined with reference_image") as raised:
            _create({"duration": 5, "media": media}, model=model, drop_params=drop_params)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "media",
        [
            "not-a-list",
            {"type": "first_frame", "url": "https://x/a.png"},
            [],
            [{"type": "first_frame"}],
            [{"url": "https://x/a.png"}],
            [{"type": 1, "url": "https://x/a.png"}],
            [{"type": "first_frame", "url": 2}],
        ],
    )
    def test_a_malformed_media_array_is_rejected(self, model, media):
        with pytest.raises(
            UnsupportedParamsError,
            match="media must be a non-empty array of objects with a string 'type' and a string 'url'",
        ) as raised:
            _create({"duration": 5, "media": media}, model=model)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_an_unknown_media_type_lists_the_supported_types(self, model):
        media = [{"type": "image_url", "url": "https://x/a.png"}]
        with pytest.raises(
            UnsupportedParamsError,
            match="media type 'image_url' is not supported, use one of: first_frame, last_frame, reference_image, "
            "reference_video, reference_audio",
        ):
            _create({"duration": 5, "media": media}, model=model)

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "task_type,media,message",
        [
            ("reference", None, "reference_task_type 'reference' needs reference media in the media array"),
            (
                "reference",
                [*_media_entries("first_frame", 1)],
                "reference_task_type 'reference' needs reference_image, reference_video or reference_audio media",
            ),
            ("extend", None, "reference_task_type 'extend' needs reference media in the media array"),
            (
                "extend",
                [*_media_entries("reference_image", 1)],
                "reference_task_type 'extend' accepts only reference_video media",
            ),
        ],
    )
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_a_reference_task_type_without_its_media_is_rejected(self, model, task_type, media, message, drop_params):
        params: dict = {"duration": 5, "reference_task_type": task_type}
        if media is not None:
            params["media"] = media

        with pytest.raises(UnsupportedParamsError, match=message) as raised:
            _create(params, model=model, drop_params=drop_params)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "media",
        [None, [*_media_entries("first_frame", 1)], [*_media_entries("reference_image", 1)]],
    )
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_edit_is_rejected_whatever_the_media(self, model, media, drop_params):
        params: dict = {"duration": 5, "reference_task_type": "edit"}
        if media is not None:
            params["media"] = media

        with pytest.raises(UnsupportedParamsError, match="reference_task_type 'edit'") as raised:
            _create(params, model=model, drop_params=drop_params)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "task_type,media",
        [
            ("reference", _media_entries("reference_image", 1)),
            ("reference", _media_entries("reference_audio", 1)),
            ("reference", [*_media_entries("reference_image", 50), *_media_entries("reference_audio", 10)]),
            ("auto", _media_entries("reference_image", 1)),
            ("auto", [*_media_entries("first_frame", 1), *_media_entries("last_frame", 1)]),
            ("auto", None),
        ],
    )
    def test_reference_and_auto_task_types_accept_their_allowed_media(self, model, task_type, media):
        params: dict = {"duration": 5, "reference_task_type": task_type}
        if media is not None:
            params["media"] = media

        data, _, _ = _create(params, model=model)

        assert data["parameters"]["reference_task_type"] == task_type
        if media is not None:
            assert data["input"]["media"] == media

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("task_type", [None, "auto", "reference", "extend"])
    @pytest.mark.parametrize("drop_params", [False, True])
    def test_reference_video_is_accepted_for_the_task_types_that_take_it(self, model, task_type, drop_params):
        media = [{"type": "reference_video", "url": "https://x/v.mp4"}]
        params: dict = {"duration": 5, "media": media}
        if task_type is not None:
            params["reference_task_type"] = task_type

        data, _, _ = _create(params, model=model, drop_params=drop_params)

        assert data["input"]["media"] == media
        if task_type is not None:
            assert data["parameters"]["reference_task_type"] == task_type

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_extend_rejects_a_fixed_ratio(self, model):
        media = [{"type": "reference_video", "url": "https://x/v.mp4"}]

        with pytest.raises(UnsupportedParamsError, match="requires ratio 'adaptive'") as raised:
            _create({"duration": 5, "ratio": "16:9", "media": media, "reference_task_type": "extend"}, model=model)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_extend_accepts_an_adaptive_ratio_with_an_explicit_resolution(self, model):
        media = [{"type": "reference_video", "url": "https://x/v.mp4"}]

        data, _, _ = _create(
            {
                "duration": 5,
                "ratio": "adaptive",
                "resolution": "720P",
                "media": media,
                "reference_task_type": "extend",
            },
            model=model,
        )

        assert data["input"]["media"] == media
        assert data["parameters"]["ratio"] == "adaptive"
        assert data["parameters"]["resolution"] == "720P"
        assert data["parameters"]["reference_task_type"] == "extend"

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("task_type", ["auto", "reference"])
    def test_reference_video_can_be_combined_with_other_reference_media(self, model, task_type):
        media = [
            {"type": "reference_video", "url": "https://x/v.mp4"},
            *_media_entries("reference_image", 1),
            *_media_entries("reference_audio", 1),
        ]

        data, _, _ = _create({"duration": 5, "media": media, "reference_task_type": task_type}, model=model)

        assert data["input"]["media"] == media
        assert data["parameters"]["reference_task_type"] == task_type

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_reference_video_cannot_be_combined_with_frames(self, model):
        media = [
            *_media_entries("first_frame", 1),
            {"type": "reference_video", "url": "https://x/v.mp4"},
        ]

        with pytest.raises(UnsupportedParamsError, match="cannot be combined") as raised:
            _create({"duration": 5, "media": media, "reference_task_type": "auto"}, model=model)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize(
        "params,resolves_oss",
        [
            ({"media": [{"type": "reference_video", "url": "oss://bucket/ref.mp4"}]}, True),
            ({"media": [{"type": "reference_image", "url": "oss://bucket/ref.png"}]}, True),
            ({"input_reference": "oss://bucket/first.png"}, True),
            ({"img_url": "oss://bucket/first.png"}, True),
            ({"media": [{"type": "reference_video", "url": "https://x/v.mp4"}]}, False),
        ],
    )
    def test_oss_media_asks_dashscope_to_resolve_oss_resources(self, model, params, resolves_oss):
        """DashScope refuses an oss:// URL unless the request opts into OSS resource resolution."""
        headers: dict[str, str] = {}

        DashScopeVideoConfig().transform_video_create_request(
            model=model,
            prompt="a cat on a roof",
            api_base=API_BASE,
            video_create_optional_request_params={"duration": 5, **params},
            litellm_params=GenericLiteLLMParams(),
            headers=headers,
        )

        if resolves_oss:
            assert headers["X-DashScope-OssResourceResolve"] == "enable"
        else:
            assert "X-DashScope-OssResourceResolve" not in headers

    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_input_reference_becomes_a_first_frame_for_every_happywan_model(self, model):
        data, _, _ = _create({"duration": 5, "input_reference": "https://x/first.png"}, model=model)

        assert data["input"]["media"] == ({"type": "first_frame", "url": "https://x/first.png"},)
        assert "input_reference" not in data["input"]
        assert "input_reference" not in data.get("parameters", {})


class TestDashScopeVideoInputReference:
    @pytest.mark.parametrize(
        "make_reference",
        [
            lambda tmp_path: ("first.png", PNG_BYTES, "image/png"),
            lambda tmp_path: ("first.png", io.BytesIO(PNG_BYTES)),
            lambda tmp_path: _write_png(tmp_path),
            lambda tmp_path: ("first.png", ("inner.png", PNG_BYTES)),
        ],
        ids=["filename-bytes-content-type", "filename-file", "path", "nested-tuple"],
    )
    def test_file_tuple_and_path_references_are_encoded(self, make_reference, tmp_path):
        """Regression: tuples and paths are valid FileTypes but raised before reaching DashScope."""
        data, _, _ = _create({"input_reference": make_reference(tmp_path)})

        url = data["input"]["media"][0]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == PNG_BYTES

    def test_string_inside_a_file_tuple_is_not_read_as_a_path(self, tmp_path):
        path = _write_png(tmp_path)

        with pytest.raises(ValueError, match="input_reference must be"):
            _create({"input_reference": ("first.png", str(path))})

    def test_wan3_file_reference_becomes_first_frame_media_data_uri(self):
        """Wan 3.0 takes references as typed media entries; a file must arrive
        base64-encoded as a data URI rather than as an unusable file object."""
        data, _, _ = _create({"input_reference": io.BytesIO(PNG_BYTES)})

        media = data["input"]["media"]
        assert len(media) == 1
        assert media[0]["type"] == "first_frame"
        assert media[0]["url"].startswith("data:image/png;base64,")
        assert base64.b64decode(media[0]["url"].split(",", 1)[1]) == PNG_BYTES

    def test_wan3_url_reference_is_passed_through_unencoded(self):
        data, _, _ = _create({"input_reference": "https://x/first.png"})

        assert data["input"]["media"] == ({"type": "first_frame", "url": "https://x/first.png"},)

    @pytest.mark.parametrize(
        "model", ["wan2.7-i2v", "wan2.7-i2v-2026-04-25", "happyhorse-1.1-i2v", "happyhorse-1.0-i2v"]
    )
    def test_current_i2v_models_take_the_reference_as_a_first_frame_media_entry(self, model):
        """Wan 2.7 and HappyHorse image-to-video take the typed media array;
        a flat img_url is only understood by the legacy Wan 2.6 models."""
        data, _, _ = _create({"input_reference": "https://x/first.png"}, model=model)

        assert data["input"]["media"] == ({"type": "first_frame", "url": "https://x/first.png"},)
        assert "img_url" not in data["input"]

    @pytest.mark.parametrize("model", ["happyhorse-1.1-r2v", "happyhorse-1.0-r2v", "wan2.7-r2v"])
    def test_reference_to_video_models_take_the_reference_as_a_reference_image(self, model):
        """The r2v models reject first_frame and only accept reference_image."""
        data, _, _ = _create({"input_reference": "https://x/subject.png"}, model=model)

        assert data["input"]["media"] == ({"type": "reference_image", "url": "https://x/subject.png"},)

    @pytest.mark.parametrize(
        "model", ["wan2.6-i2v-flash", "wan2.5-i2v-preview", "wan2.2-i2v-plus", "wanx2.1-i2v-turbo"]
    )
    def test_legacy_models_take_the_reference_on_the_flat_img_url_field(self, model):
        """Wan 2.6 and earlier predate the media array and would reject it."""
        data, _, _ = _create({"input_reference": "https://x/first.png"}, model=model)

        assert data["input"]["img_url"] == "https://x/first.png"
        assert "media" not in data["input"]

    def test_explicit_media_array_wins_over_input_reference(self):
        """Only the full media array can express multi-role references, so a
        caller-supplied one must not be clobbered by input_reference."""
        media = [{"type": "reference_image", "url": "https://x/subject.png"}]
        data, _, _ = _create({"media": media, "input_reference": "https://x/first.png"})

        assert data["input"]["media"] == media

    def test_legacy_explicit_img_url_wins_over_input_reference(self):
        data, _, _ = _create(
            {"img_url": "https://x/explicit.png", "input_reference": "https://x/other.png"},
            model="wan2.6-i2v-flash",
        )

        assert data["input"]["img_url"] == "https://x/explicit.png"


class TestDashScopeVideoMapOpenAIParams:
    def test_seconds_becomes_duration(self):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"seconds": "10"}, model="wan3.0-video", drop_params=False
        )

        assert mapped == {"duration": 10}
        assert "seconds" not in mapped

    def test_size_becomes_both_ratio_and_resolution_tier(self):
        """DashScope takes a ratio plus a named resolution tier, and bills per
        second by that tier, so a pixel size must produce both or the request
        silently falls back to the pricier 1080P default."""
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"size": "1280x720"}, model="wan3.0-video", drop_params=False
        )

        assert mapped == {"ratio": "16:9", "resolution": "720P"}

    @pytest.mark.parametrize(
        "size,expected",
        [
            ("832x480", {"ratio": "16:9", "resolution": "480P"}),
            ("1792x1024", {"ratio": "16:9", "resolution": "1080P"}),
            ("1024x1792", {"ratio": "9:16", "resolution": "1080P"}),
            ("960x720", {"ratio": "4:3", "resolution": "720P"}),
            ("720x960", {"ratio": "3:4", "resolution": "720P"}),
            ("1080x1080", {"ratio": "1:1", "resolution": "1080P"}),
        ],
    )
    def test_size_snaps_to_the_nearest_ratio_dashscope_accepts(self, size, expected):
        """DashScope fails the task after accepting it when the ratio is not one
        it lists, so an exact reduction like 832x480 -> 26:15 is never sent."""
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"size": size}, model="wan3.0-video", drop_params=False
        )

        assert mapped == expected

    @pytest.mark.parametrize(
        "size,expected",
        [
            ("854x480", {"ratio": "16:9", "resolution": "480P"}),
            ("1280x720", {"ratio": "16:9", "resolution": "720P"}),
            ("1920x1080", {"ratio": "16:9", "resolution": "1080P"}),
            ("1080x1920", {"ratio": "9:16", "resolution": "1080P"}),
            ("3840x2160", {"ratio": "16:9", "resolution": "1080P"}),
        ],
    )
    def test_resolution_tier_is_picked_from_the_shortest_side(self, size, expected):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"size": size}, model="wan3.0-video", drop_params=False
        )

        assert mapped == expected

    def test_explicit_resolution_and_ratio_win_over_size(self):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"size": "1280x720", "ratio": "4:3", "resolution": "1080P"},
            model="wan3.0-video",
            drop_params=False,
        )

        assert mapped == {"ratio": "4:3", "resolution": "1080P"}

    def test_request_metadata_is_never_sent_as_a_body_field(self):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"user": "u1", "prompt": "p", "model": "wan3.0-video"},
            model="wan3.0-video",
            drop_params=False,
        )

        assert _create(mapped)[0] == {"model": "wan3.0-video", "input": {"prompt": "a cat on a roof"}}

    @pytest.mark.parametrize(
        "params",
        [
            {"seconds": "10s"},
            {"seconds": "5.7"},
            {"seconds": True},
            {"size": "big"},
            {"size": "a:b"},
            {"size": 1280},
            {"parameters": ["not", "an", "object"]},
        ],
    )
    def test_malformed_seconds_or_size_raise_unless_dropped(self, params):
        """Regression: these were dropped or truncated without a word, so the caller
        got and paid for a default 5 second 1080P video instead of the one asked for."""
        with pytest.raises(UnsupportedParamsError, match="drop_params=True") as raised:
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params=params, model="wan3.0-video", drop_params=False
            )

        assert raised.value.status_code == 400
        assert (
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params=params, model="wan3.0-video", drop_params=True
            )
            == {}
        )

    def test_size_on_a_model_missing_from_the_cost_map_raises_unless_dropped(self):
        """Regression: older models take a WIDTH*HEIGHT size, ignored the ratio and tier
        litellm mapped size onto, and silently rendered at their default size."""
        with pytest.raises(UnsupportedParamsError, match="inside parameters") as raised:
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params={"size": "1280x720"},
                model="a-model-not-in-the-cost-map",
                drop_params=False,
            )

        assert raised.value.status_code == 400
        assert (
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params={"size": "1280x720"}, model="a-model-not-in-the-cost-map", drop_params=True
            )
            == {}
        )

    @pytest.mark.asyncio
    async def test_per_call_drop_params_drops_a_malformed_value(self):
        """Regression: only the global litellm.drop_params reached the mapping, so drop_params
        set on the call or the deployment still answered 400."""
        sent: Final[list[dict]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "PENDING"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            video = await avideo_generation(
                model="dashscope/wan3.0-video",
                prompt="a cat on a roof",
                seconds="10s",
                size="1280x720",
                drop_params=True,
                api_key="sk-test",
                api_base=API_BASE,
                client=handler,
            )

        assert video.status == "queued"
        assert sent[0]["parameters"] == {"ratio": "16:9", "resolution": "720P"}

    @pytest.mark.parametrize("seconds,expected", [("8", 8), ("8.0", 8), (8, 8)])
    def test_whole_seconds_are_accepted_in_any_spelling(self, seconds, expected):
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"seconds": seconds}, model="wan3.0-video", drop_params=False
        )

        assert mapped == {"duration": expected}

    @pytest.mark.parametrize("params", [{"characters": [{"id": "c"}]}, {"image": {"gcsUri": "gs://b/i.png"}}])
    def test_fields_dashscope_cannot_express_raise_unless_dropped(self, params):
        with pytest.raises(UnsupportedParamsError, match="drop_params=True"):
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params=params, model="wan3.0-video", drop_params=False
            )

        assert (
            DashScopeVideoConfig().map_openai_params(
                video_create_optional_params=params, model="wan3.0-video", drop_params=True
            )
            == {}
        )

    def test_parameters_block_reaches_dashscope_as_sent(self):
        """Regression: only a fixed list of parameter names was copied into the body,
        so a field DashScope documents but litellm did not list was silently dropped."""
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params={"parameters": {"prompt_extend": True, "audio": False, "shot_type": "multi"}},
            model="wan3.0-video",
            drop_params=False,
        )

        assert _create(mapped)[0]["parameters"] == {"prompt_extend": True, "audio": False, "shot_type": "multi"}

    @pytest.mark.parametrize("params", [{"seconds": "-1"}, {"parameters": {"duration": -1}}])
    def test_smart_duration_is_rejected_because_it_cannot_be_billed(self, params):
        """duration -1 lets DashScope pick the length after the create call,
        which is the only call litellm bills, so it would record $0 for a
        video DashScope charges for."""
        mapped = DashScopeVideoConfig().map_openai_params(
            video_create_optional_params=params, model="wan3.0-video", drop_params=False
        )

        with pytest.raises(UnsupportedParamsError, match="explicit duration") as raised:
            _create(mapped)

        assert raised.value.status_code == 400


class TestDashScopeVideoCreateResponse:
    def test_task_id_is_encoded_with_provider_and_model(self):
        """The create response only carries task_id, so litellm must wrap it for
        later status/content calls to route back to dashscope."""
        video_obj = DashScopeVideoConfig().transform_video_create_response(
            model="wan3.0-video",
            raw_response=_mock_response(
                {"output": {"task_status": "PENDING", "task_id": "0385dc79-5ff8"}, "request_id": "r1"}
            ),
            logging_obj=None,
            custom_llm_provider="dashscope",
            request_data={"model": "wan3.0-video", "parameters": {"duration": 10, "resolution": "720P"}},
        )

        assert video_obj.status == "queued"
        assert video_obj.model == "wan3.0-video"
        decoded = decode_video_id_with_provider(video_obj.id)
        assert decoded["custom_llm_provider"] == "dashscope"
        assert decoded["model_id"] == "wan3.0-video"
        assert decoded["video_id"] == "0385dc79-5ff8"

    def test_usage_carries_requested_cost_inputs_while_queued(self):
        video_obj = DashScopeVideoConfig().transform_video_create_response(
            model="wan3.0-video",
            raw_response=_mock_response({"output": {"task_status": "PENDING", "task_id": "t1"}}),
            logging_obj=None,
            custom_llm_provider="dashscope",
            request_data={"parameters": {"duration": 4, "resolution": "480P"}},
        )

        assert video_obj.usage == {"duration_seconds": 4.0, "video_resolution": "480p"}

    @pytest.mark.parametrize(
        "parameters,expected_usage",
        [
            (None, {"duration_seconds": 5.0, "video_resolution": "1080p"}),
            ({"resolution": "480P"}, {"duration_seconds": 5.0, "video_resolution": "480p"}),
            ({"duration": 8}, {"duration_seconds": 8.0, "video_resolution": "1080p"}),
        ],
    )
    def test_omitted_duration_and_tier_bill_dashscope_defaults(self, parameters, expected_usage):
        """DashScope fills an omitted duration (5s) and resolution (1080P) and
        bills them; the create call is the billed one, so leaving either out
        recorded the video at $0."""
        video_obj = DashScopeVideoConfig().transform_video_create_response(
            model="wan3.0-video",
            raw_response=_mock_response({"output": {"task_status": "PENDING", "task_id": "t1"}}),
            logging_obj=None,
            custom_llm_provider="dashscope",
            request_data={"model": "wan3.0-video", **({"parameters": parameters} if parameters else {})},
        )

        assert video_obj.usage == expected_usage

    def test_a_model_group_the_id_format_cannot_carry_falls_back_to_the_model(self):
        """The id joins its fields with ';', so a group name holding one would decode
        to a truncated model id that no deployment matches."""
        logging_obj = Mock(litellm_params={"litellm_metadata": {"model_group": "wan3;beijing"}})

        video_obj = DashScopeVideoConfig().transform_video_create_response(
            model="wan3.0-video",
            raw_response=_mock_response({"output": {"task_status": "PENDING", "task_id": "t1"}}),
            logging_obj=logging_obj,
            custom_llm_provider="dashscope",
            request_data={},
        )

        assert decode_video_id_with_provider(video_obj.id)["model_id"] == "wan3.0-video"

    def test_in_body_error_on_a_200_is_raised(self):
        """DashScope reports create failures as a 200 with top-level code and no
        output; without this the caller gets a queued video with an empty id."""
        with pytest.raises(DashScopeVideoError, match="No API-key provided") as raised:
            DashScopeVideoConfig().transform_video_create_response(
                model="wan3.0-video",
                raw_response=_mock_response(
                    {"code": "InvalidApiKey", "message": "No API-key provided.", "request_id": "r1"}
                ),
                logging_obj=None,
                custom_llm_provider="dashscope",
                request_data={},
            )

        # the 200 it arrived on would have the proxy retry a call the provider already rejected
        assert raised.value.status_code == 400


BEIJING_HOST = "https://wan3-beijing.example"
SINGAPORE_HOST = "https://wan3-singapore.example"


def _proxy_poll_model(router: Router, video_id: str) -> str | None:
    decoded: Final = decode_video_id_with_provider(video_id)
    requested: Final = router.resolve_model_name_from_model_id(
        decoded.get("model_id"), decoded.get("custom_llm_provider")
    )
    served: Final = decoded.get("served_model")
    return router.resolve_served_model_name(requested, served) if requested and served else requested


def _two_region_router(
    singapore_model: str,
    routing_groups: list[dict[str, object]] | None = None,
    model_group_alias: dict[str, str] | None = None,
) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "wan3-singapore",
                "litellm_params": {"model": singapore_model, "api_key": "sg-key", "api_base": SINGAPORE_HOST},
            },
            {
                "model_name": "wan3-beijing",
                "litellm_params": {"model": "dashscope/wan3.0-video", "api_key": "cn-key", "api_base": BEIJING_HOST},
            },
        ],
        routing_groups=routing_groups,
        model_group_alias=model_group_alias,
    )


@pytest.mark.parametrize("caller_metadata", [None, {"tags": ["proxy-request"]}])
@pytest.mark.parametrize("singapore_model", ["qwencloud/wan3.0-video", "dashscope/wan3.0-video"])
@respx.mock
def test_created_video_id_resolves_back_to_the_region_that_created_the_task(
    singapore_model: str, caller_metadata: dict[str, object] | None
):
    """Both regions serve the same upstream model name, under a different prefix or under the same
    one, so neither that name nor the prefixed model string tells the two deployments apart. An id
    carrying either resolves to whichever deployment is listed first, and the poll then leaves for
    the other region's host and key with a task id that region never issued."""
    router = _two_region_router(singapore_model)
    respx.post(f"{BEIJING_HOST}/api/v1/services/aigc/video-generation/video-synthesis").mock(
        return_value=httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "PENDING"}})
    )
    task_get = respx.get(f"{BEIJING_HOST}/api/v1/tasks/{TASK_ID}").mock(
        return_value=httpx.Response(200, json=_succeeded_task_payload())
    )

    created = router.video_generation(model="wan3-beijing", prompt="a cat on a roof", metadata=caller_metadata)

    resolved = _proxy_poll_model(router, created.id)
    assert resolved == "wan3-beijing"

    router.video_status(model=resolved, video_id=created.id)

    assert [call.request.headers["authorization"] for call in task_get.calls] == ["Bearer cn-key"]


@pytest.mark.parametrize("requested", ["wan3", "video-alias"])
@respx.mock
def test_a_video_created_through_a_routing_group_is_polled_in_the_region_that_created_it_by_a_key_scoped_to_it(
    requested: str,
):
    """The routing group spans both regions, so an id carrying only the group's name, or an alias pointing at it,
    load-balanced its polls, and about half of them left for the other region's host and key with a task id that
    region never issued. An id carrying only the member that served the task refused the poll to a key scoped to
    the group or the alias."""
    router = _two_region_router(
        "qwencloud/wan3.0-video",
        routing_groups=[
            {"group_name": "wan3", "models": ["wan3-singapore", "wan3-beijing"], "routing_strategy": "simple-shuffle"}
        ],
        model_group_alias={"video-alias": "wan3"},
    )
    for host in (BEIJING_HOST, SINGAPORE_HOST):
        respx.post(f"{host}/api/v1/services/aigc/video-generation/video-synthesis").mock(
            return_value=httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "PENDING"}})
        )
        respx.get(f"{host}/api/v1/tasks/{TASK_ID}").mock(
            return_value=httpx.Response(200, json=_succeeded_task_payload())
        )

    for _ in range(8):
        created = router.video_generation(model=requested, prompt="a cat on a roof")
        decoded = decode_video_id_with_provider(created.id)
        checked = _resolve_model_id_with_router(decoded["model_id"], router)
        assert _can_object_call_model(model=checked, llm_router=router, models=[requested], object_type="key")
        polled = router.video_status(model=_proxy_poll_model(router, created.id), video_id=created.id)
        assert polled.id == created.id

    hosts = [call.request.url.host for call in respx.calls]
    assert hosts[1::2] == hosts[0::2]


@respx.mock
def test_an_id_naming_a_served_model_its_requested_name_does_not_route_to_is_polled_by_the_requested_name():
    """The served model in an id only picks among what the requested name already routes to, so an edited id
    cannot send a key allowed only `wan3-beijing` to the Singapore deployment and its key."""
    router = _two_region_router("qwencloud/wan3.0-video")
    task_get = respx.get(f"{BEIJING_HOST}/api/v1/tasks/{TASK_ID}").mock(
        return_value=httpx.Response(200, json=_succeeded_task_payload())
    )
    edited = encode_video_id_with_provider(TASK_ID, "dashscope", "wan3-beijing", served_model="wan3-singapore")

    polled = router.video_status(model=_proxy_poll_model(router, edited), video_id=edited)

    assert [call.request.headers["authorization"] for call in task_get.calls] == ["Bearer cn-key"]
    assert "served_model" not in decode_video_id_with_provider(polled.id)


@pytest.mark.parametrize(
    "requested,host,api_key",
    [("video-alias", BEIJING_HOST, "cn-key"), ("dashscope/wan2.7-t2v", SINGAPORE_HOST, "wildcard-key")],
)
@respx.mock
def test_a_key_scoped_to_the_requested_alias_or_wildcard_name_can_poll_its_video(
    requested: str, host: str, api_key: str
):
    """The served group is `wan3` behind the alias and `dashscope/*` behind the wildcard, and a key given
    only the requested name was refused the poll and the download of a video it had just paid for."""
    router = Router(
        model_list=[
            {
                "model_name": "wan3",
                "litellm_params": {"model": "dashscope/wan3.0-video", "api_key": "cn-key", "api_base": BEIJING_HOST},
            },
            {
                "model_name": "dashscope/*",
                "litellm_params": {"model": "dashscope/*", "api_key": "wildcard-key", "api_base": SINGAPORE_HOST},
            },
        ],
        model_group_alias={"video-alias": "wan3"},
    )
    respx.post(f"{host}/api/v1/services/aigc/video-generation/video-synthesis").mock(
        return_value=httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "PENDING"}})
    )
    task_get = respx.get(f"{host}/api/v1/tasks/{TASK_ID}").mock(
        return_value=httpx.Response(200, json=_succeeded_task_payload())
    )

    created = router.video_generation(model=requested, prompt="a cat on a roof")

    model_id = decode_video_id_with_provider(created.id)["model_id"]
    checked = _resolve_model_id_with_router(model_id, router)
    assert _can_object_call_model(model=checked, llm_router=router, models=[requested], object_type="key")

    router.video_status(model=_proxy_poll_model(router, created.id), video_id=created.id)

    assert [call.request.headers["authorization"] for call in task_get.calls] == [f"Bearer {api_key}"]


class TestDashScopeVideoStatus:
    SUCCEEDED = {
        "request_id": "78c9b768",
        "output": {
            "task_id": "17ed7e50",
            "task_status": "SUCCEEDED",
            "submit_time": "2026-08-06 10:01:35.452",
            "scheduled_time": "2026-08-06 10:01:35.507",
            "end_time": "2026-08-06 10:13:33.838",
            "orig_prompt": "a golden retriever",
            "video_url": "https://oss.example.com/video.mp4",
        },
        "usage": {
            "video_count": 1,
            "duration": 5.0,
            "input_video_duration": 0.0,
            "output_video_duration": 5.0,
            "fps": 30,
            "SR": 720,
            "ratio": "16:9",
        },
    }

    def test_succeeded_task_mapping(self):
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(self.SUCCEEDED),
            logging_obj=None,
            custom_llm_provider="dashscope",
        )

        assert video_obj.status == "completed"
        assert video_obj.seconds == "5.0"
        assert video_obj.completed_at is not None
        assert video_obj.created_at is not None
        assert video_obj.completed_at > video_obj.created_at
        assert decode_video_id_with_provider(video_obj.id)["video_id"] == "17ed7e50"

    def test_timestamps_are_read_as_utc_plus_8(self):
        """DashScope stamps times in UTC+8 with no offset; reading them as UTC
        would shift every video's created_at by 8 hours."""
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(self.SUCCEEDED), logging_obj=None, custom_llm_provider="dashscope"
        )

        submitted = datetime(2026, 8, 6, 10, 1, 35, 452000, tzinfo=timezone(timedelta(hours=8)))
        assert video_obj.created_at == int(submitted.timestamp())

    def test_delivered_resolution_beats_the_requested_one_for_billing(self):
        """ratio adaptive lets DashScope deliver a different tier than asked
        for; usage.SR is what was produced and therefore what is billed."""
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(self.SUCCEEDED), logging_obj=None, custom_llm_provider="dashscope"
        )

        assert video_obj.usage == {"duration_seconds": 5.0, "video_resolution": "720p"}

    def test_billed_duration_includes_input_video_seconds(self):
        """For reference tasks, DashScope bills usage.duration (output plus input
        video seconds); the input part is reported separately so the poll can bill it."""
        payload = {
            "output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
            "usage": {"duration": 12.0, "input_video_duration": 7.0, "output_video_duration": 5.0, "SR": 1080},
        }
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(payload), logging_obj=None, custom_llm_provider="dashscope"
        )

        assert video_obj.usage == {
            "duration_seconds": 12.0,
            "input_video_duration_seconds": 7.0,
            "video_resolution": "1080p",
        }

    def test_size_is_rebuilt_from_shortest_side_and_ratio(self):
        """DashScope splits geometry across SR and ratio; OpenAI's size field is
        pixels, so reporting the bare ratio would be meaningless."""
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(self.SUCCEEDED), logging_obj=None, custom_llm_provider="dashscope"
        )

        assert video_obj.size == "1280x720"

    @pytest.mark.parametrize(
        "task_status,expected",
        [
            ("PENDING", "queued"),
            ("RUNNING", "in_progress"),
            ("SUCCEEDED", "completed"),
            ("FAILED", "failed"),
            ("CANCELED", "cancelled"),
            ("SUSPENDED", "queued"),
        ],
    )
    def test_status_mapping(self, task_status, expected):
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response({"output": {"task_id": "t1", "task_status": task_status}}),
            logging_obj=None,
            custom_llm_provider="dashscope",
        )

        assert video_obj.status == expected

    def test_running_task_has_no_completion_time(self):
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(
                {"output": {"task_id": "t1", "task_status": "RUNNING", "submit_time": "2026-08-06 10:01:35.452"}}
            ),
            logging_obj=None,
            custom_llm_provider="dashscope",
        )

        assert video_obj.completed_at is None
        assert video_obj.usage is None

    def test_failed_task_maps_error_from_inside_output(self):
        """Unlike creation, task failures nest code and message inside output."""
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(
                {
                    "output": {
                        "task_id": "eff1443c",
                        "task_status": "FAILED",
                        "code": "InvalidParameter",
                        "message": "The two modes are mutually exclusive.",
                    }
                }
            ),
            logging_obj=None,
            custom_llm_provider="dashscope",
        )

        assert video_obj.status == "failed"
        assert video_obj.error == {
            "code": "InvalidParameter",
            "message": "The two modes are mutually exclusive.",
        }

    def test_polled_id_keeps_the_deployment_it_was_polled_with(self):
        """The proxy resolves the deployment from the model encoded in the id;
        dropping it from the returned id sent follow-up polls and downloads to
        the default provider credentials instead of the deployment's."""
        polled_id = encode_video_id_with_provider("17ed7e50", "dashscope", "wan3-prod-deployment")
        logging_obj = Mock(litellm_params={"video_id": polled_id})

        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(self.SUCCEEDED), logging_obj=logging_obj, custom_llm_provider="dashscope"
        )

        decoded = decode_video_id_with_provider(video_obj.id)
        assert decoded["model_id"] == "wan3-prod-deployment"
        assert decoded["video_id"] == "17ed7e50"
        assert video_obj.model == "wan3-prod-deployment"

    def test_unknown_task_is_not_found_rather_than_a_failed_video(self):
        """Regression: UNKNOWN mapped to a terminal failed status, so a poll that reached
        the wrong region, or came after the 24 hour window, told the caller a running and
        billed video had failed and to stop polling."""
        with pytest.raises(DashScopeVideoError, match="24 hours") as raised:
            DashScopeVideoConfig().transform_video_status_retrieve_response(
                raw_response=_mock_response({"output": {"task_id": "t1", "task_status": "UNKNOWN"}}),
                logging_obj=None,
                custom_llm_provider="dashscope",
            )

        assert raised.value.status_code == 400

    def test_in_body_lookup_error_is_raised_instead_of_a_queued_video(self):
        """An unknown or expired task id comes back as a 200 with top-level code
        and no output; mapping it as a task produced a queued video with an
        empty id that callers would poll forever."""
        with pytest.raises(DashScopeVideoError, match="task not found"):
            DashScopeVideoConfig().transform_video_status_retrieve_response(
                raw_response=_mock_response({"code": "InvalidParameter", "message": "task not found"}),
                logging_obj=None,
                custom_llm_provider="dashscope",
            )

    def test_a_body_with_no_output_and_no_message_still_raises(self):
        with pytest.raises(DashScopeVideoError, match="DashScope video request failed"):
            DashScopeVideoConfig().transform_video_status_retrieve_response(
                raw_response=_mock_response({"request_id": "r1"}),
                logging_obj=None,
                custom_llm_provider="dashscope",
            )

    def test_undocumented_task_status_raises_rather_than_defaulting_to_queued(self):
        """Defaulting it left the caller polling a job that would never resolve."""
        with pytest.raises(DashScopeVideoError, match="Unknown DashScope task status: SCHEDULING") as raised:
            DashScopeVideoConfig().transform_video_status_retrieve_response(
                raw_response=_mock_response({"output": {"task_id": "t1", "task_status": "SCHEDULING"}}),
                logging_obj=None,
                custom_llm_provider="dashscope",
            )

        assert raised.value.status_code == 502

    @pytest.mark.parametrize(
        "payload",
        [
            {"output": {"video_url": "https://oss/video.mp4"}},  # no task_id or task_status
            {"output": {"task_id": "t1"}},
        ],
    )
    def test_an_output_block_missing_task_id_or_status_is_rejected(self, payload):
        """They are read straight into the returned video, so a body without them
        is rejected at the boundary instead of producing an empty id."""
        with pytest.raises(DashScopeVideoError, match="Unexpected DashScope video response") as raised:
            _parse_task_response(_mock_response(payload))

        assert raised.value.status_code == 502

    def test_unparseable_body_raises_the_provider_error_not_a_parse_error(self):
        """A gateway returning html used to escape as a JSONDecodeError, which the
        proxy maps to a generic connection error."""
        response = _mock_response({}, status_code=502)
        response.json.side_effect = json.JSONDecodeError("Expecting value", "<html>502 Bad Gateway</html>", 0)

        with pytest.raises(DashScopeVideoError, match="Unexpected DashScope video response") as raised:
            _parse_task_response(response)

        assert raised.value.status_code == 502

    def test_request_decodes_task_id_from_wrapped_video_id(self):
        encoded = encode_video_id_with_provider("17ed7e50", "dashscope", "wan3.0-video")
        url, params = DashScopeVideoConfig().transform_video_status_retrieve_request(
            video_id=encoded, api_base=API_BASE, litellm_params=GenericLiteLLMParams(), headers={}
        )

        assert url == f"{API_BASE}/api/v1/tasks/17ed7e50"
        assert params == {}


class TestDashScopeVideoContent:
    def test_content_request_targets_the_task_endpoint(self):
        encoded = encode_video_id_with_provider("17ed7e50", "dashscope", "wan3.0-video")
        url, params = DashScopeVideoConfig().transform_video_content_request(
            video_id=encoded, api_base=API_BASE, litellm_params=GenericLiteLLMParams(), headers={}
        )

        assert url == f"{API_BASE}/api/v1/tasks/17ed7e50"
        assert params == {}

    def test_url_is_extracted_from_a_succeeded_task(self):
        response = _mock_response(
            {"output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://oss/video.mp4"}}
        )

        assert _video_url_from_task(_parse_task_response(response), response) == "https://oss/video.mp4"

    @pytest.mark.parametrize("task_status", ["PENDING", "RUNNING", "SUSPENDED"])
    def test_pending_task_raises_still_processing(self, task_status):
        """400, which litellm neither retries nor counts toward a deployment cooldown.
        A 404 put the deployment in cooldown, so a client downloading early took the
        model out of rotation for everyone else."""
        response = _mock_response({"output": {"task_id": "t1", "task_status": task_status}})

        with pytest.raises(DashScopeVideoError, match="still processing") as raised:
            _video_url_from_task(_parse_task_response(response), response)

        assert raised.value.status_code == 400

    def test_failed_task_surfaces_the_upstream_message(self):
        response = _mock_response(
            {"output": {"task_id": "t1", "task_status": "FAILED", "message": "content policy violation"}}
        )

        with pytest.raises(DashScopeVideoError, match="content policy violation") as raised:
            _video_url_from_task(_parse_task_response(response), response)

        assert raised.value.status_code == 400

    def test_expired_task_explains_the_24h_window(self):
        """A task id older than 24h comes back UNKNOWN with no error, which is
        otherwise indistinguishable from a bad id."""
        response = _mock_response({"output": {"task_id": "t1", "task_status": "UNKNOWN"}})

        with pytest.raises(DashScopeVideoError, match="24 hours") as raised:
            _video_url_from_task(_parse_task_response(response), response)

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("task_status", ["FAILED", "CANCELED"])
    def test_terminal_task_with_no_error_detail_is_not_retryable(self, task_status):
        """Regression: a failed or cancelled task carrying neither code nor message
        fell through to the 502 branch, so the proxy retried a task that can never
        produce a video."""
        response = _mock_response({"output": {"task_id": "t1", "task_status": task_status}})

        with pytest.raises(DashScopeVideoError, match=task_status) as raised:
            _video_url_from_task(_parse_task_response(response), response)

        assert raised.value.status_code == 400


class TestDashScopeVideoContentDownload:
    """The artifact lives on OSS, not on the DashScope host the task lookup hit, so
    the bytes come from a second request. That request has to leave through the
    client that served the first one, or a caller-injected client and its TLS
    settings are silently dropped for the download."""

    @pytest.mark.asyncio
    async def test_async_download_reuses_the_client_that_served_the_task_lookup(self):
        encoded = encode_video_id_with_provider(TASK_ID, "dashscope", "wan3.0-video")
        sent: Final[list[str]] = []

        async with httpx.AsyncClient(transport=_content_transport(sent)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            content = await avideo_content(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert content == VIDEO_BYTES
        assert sent == [f"{API_BASE}/api/v1/tasks/{TASK_ID}", OSS_URL]

    @pytest.mark.asyncio
    async def test_downloading_a_running_task_is_a_client_error_not_a_server_error(self):
        """Regression: the caller-visible status used to be a synthesized 500, so the
        proxy retried the same poll twice and counted the caller's own early download
        against the model's error rate."""
        encoded = encode_video_id_with_provider(TASK_ID, "dashscope", "wan3.0-video")

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "RUNNING"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="still processing") as raised:
                await avideo_content(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert raised.value.status_code == 400

    @pytest.mark.asyncio
    async def test_polling_an_expired_task_says_why_it_is_gone(self):
        """Regression: the caller got DashScope's bare UNKNOWN body, with nothing saying
        task ids expire after 24 hours or only exist in the region that created them, and
        a 404 put the deployment in cooldown for every other caller."""
        encoded = encode_video_id_with_provider(TASK_ID, "dashscope", "wan3.0-video")

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "UNKNOWN"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="24 hours") as raised:
                await avideo_status(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert raised.value.status_code == 400

    def test_sync_download_reuses_the_client_that_served_the_task_lookup(self):
        encoded = encode_video_id_with_provider(TASK_ID, "dashscope", "wan3.0-video")
        sent: Final[list[str]] = []

        with httpx.Client(transport=_content_transport(sent)) as http_client:
            handler: Final = HTTPHandler()
            handler.client = http_client
            content = video_content(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert content == VIDEO_BYTES
        assert sent == [f"{API_BASE}/api/v1/tasks/{TASK_ID}", OSS_URL]


class TestDashScopeAsyncHeaderScope:
    """A dedicated DashScope endpoint answers a task poll that carries X-DashScope-Async with
    403 'current user api does not support asynchronous calls', and answers a video-synthesis
    call that lacks it with 403 'does not support synchronous calls'."""

    @staticmethod
    def _dedicated_endpoint(request: httpx.Request) -> httpx.Response:
        if str(request.url) == OSS_URL:
            return httpx.Response(200, content=VIDEO_BYTES)
        sends_async_header: Final = "x-dashscope-async" in request.headers
        if request.method == "POST":
            if sends_async_header:
                return httpx.Response(200, json={"output": {"task_id": TASK_ID, "task_status": "PENDING"}})
            return httpx.Response(403, json={"code": "AccessDenied", "message": "does not support synchronous calls"})
        if sends_async_header:
            return httpx.Response(403, json={"code": "AccessDenied", "message": "does not support asynchronous calls"})
        return httpx.Response(200, json=_succeeded_task_payload())

    @pytest.mark.asyncio
    async def test_async_create_poll_and_download_all_succeed_on_one_endpoint(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(self._dedicated_endpoint)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            created = await avideo_generation(
                model="dashscope/wan3.0-video", prompt="p", api_key="test-key", api_base=API_BASE, client=handler
            )
            polled = await avideo_status(video_id=created.id, api_key="test-key", api_base=API_BASE, client=handler)
            content = await avideo_content(video_id=created.id, api_key="test-key", api_base=API_BASE, client=handler)

        assert (created.status, polled.status, content) == ("queued", "completed", VIDEO_BYTES)

    def test_sync_create_poll_and_download_all_succeed_on_one_endpoint(self):
        with httpx.Client(transport=httpx.MockTransport(self._dedicated_endpoint)) as http_client:
            handler: Final = HTTPHandler()
            handler.client = http_client
            created = video_generation(
                model="dashscope/wan3.0-video", prompt="p", api_key="test-key", api_base=API_BASE, client=handler
            )
            polled = video_status(video_id=created.id, api_key="test-key", api_base=API_BASE, client=handler)
            content = video_content(video_id=created.id, api_key="test-key", api_base=API_BASE, client=handler)

        assert (created.status, polled.status, content) == ("queued", "completed", VIDEO_BYTES)


class TestDashScopeVideoEnvironment:
    def test_api_key_from_litellm_params(self):
        headers = DashScopeVideoConfig().validate_environment(
            headers={}, model="wan3.0-video", api_key=None, litellm_params=GenericLiteLLMParams(api_key="sk-params")
        )

        assert headers["Authorization"] == "Bearer sk-params"

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        monkeypatch.setattr("litellm.api_key", None)

        with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
            DashScopeVideoConfig().validate_environment(
                headers={}, model="wan3.0-video", api_key=None, litellm_params=GenericLiteLLMParams()
            )

    def test_compatible_mode_chat_base_is_stripped_back_to_the_host(self):
        """DASHSCOPE_API_BASE is shared with chat and points at
        /compatible-mode/v1; the video API lives under /api/v1."""
        url = DashScopeVideoConfig().get_complete_url(
            model="wan3.0-video",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            litellm_params={},
        )

        assert url == API_BASE

    def test_workspace_scoped_host_is_preserved(self):
        url = DashScopeVideoConfig().get_complete_url(
            model="wan3.0-video", api_base="https://ws-123.cn-beijing.maas.aliyuncs.com/", litellm_params={}
        )

        assert url == "https://ws-123.cn-beijing.maas.aliyuncs.com"

    def test_every_protocol_base_normalizes_to_the_host(self):
        workspace: Final = "https://ws-123.cn-beijing.maas.aliyuncs.com"

        for api_base in (
            f"{workspace}/compatible-mode/v1",
            f"{workspace}/apps/anthropic",
            f"{workspace}/api/v1",
        ):
            url: Final = DashScopeVideoConfig().get_complete_url(
                model="wan3.0-video", api_base=api_base, litellm_params={}
            )

            assert url == workspace

    def test_default_host_is_beijing(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_API_BASE_VIDEO", raising=False)
        monkeypatch.delenv("DASHSCOPE_API_BASE", raising=False)

        assert (
            DashScopeVideoConfig().get_complete_url(model="wan3.0-video", api_base=None, litellm_params={}) == API_BASE
        )

    def test_chat_api_base_env_points_video_at_the_same_region(self, monkeypatch):
        """Regression: a DASHSCOPE_API_BASE set for an international chat key still sent
        video to the Beijing host, where that key is rejected."""
        monkeypatch.delenv("DASHSCOPE_API_BASE_VIDEO", raising=False)
        monkeypatch.setenv("DASHSCOPE_API_BASE", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

        assert (
            DashScopeVideoConfig().get_complete_url(model="wan3.0-video", api_base=None, litellm_params={})
            == "https://dashscope-intl.aliyuncs.com"
        )


class TestDashScopeVideoBrandAliases:
    def test_qwencloud_defaults_to_the_international_host(self, monkeypatch):
        monkeypatch.delenv("QWENCLOUD_API_BASE_VIDEO", raising=False)

        assert (
            QwenCloudVideoConfig().get_complete_url(model="wan3.0-video", api_base=None, litellm_params={})
            == "https://dashscope-intl.aliyuncs.com"
        )

    def test_qwen_ai_platform_defaults_to_the_china_host(self, monkeypatch):
        monkeypatch.delenv("QWEN_AI_PLATFORM_API_BASE_VIDEO", raising=False)

        assert (
            QwenAIPlatformVideoConfig().get_complete_url(model="wan3.0-video", api_base=None, litellm_params={})
            == API_BASE
        )

    def test_brand_alias_falls_back_to_the_shared_dashscope_key(self, monkeypatch):
        monkeypatch.delenv("QWENCLOUD_API_KEY", raising=False)
        monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-shared")
        monkeypatch.setattr("litellm.api_key", None)

        headers = QwenCloudVideoConfig().validate_environment(
            headers={}, model="wan3.0-video", api_key=None, litellm_params=GenericLiteLLMParams()
        )

        assert headers["Authorization"] == "Bearer sk-shared"


class TestDashScopeVideoUnsupportedOperations:
    @pytest.mark.parametrize("operation", ["remix", "list", "delete"])
    def test_operations_dashscope_does_not_expose_raise(self, operation):
        """DashScope publishes no remix, list or delete surface, so these must
        fail loudly instead of silently hitting a made-up endpoint."""
        config = DashScopeVideoConfig()
        calls = {
            "remix": lambda: config.transform_video_remix_request(
                video_id="v", prompt="p", api_base=API_BASE, litellm_params=GenericLiteLLMParams(), headers={}
            ),
            "list": lambda: config.transform_video_list_request(
                api_base=API_BASE, litellm_params=GenericLiteLLMParams(), headers={}
            ),
            "delete": lambda: config.transform_video_delete_request(
                video_id="v", api_base=API_BASE, litellm_params=GenericLiteLLMParams(), headers={}
            ),
        }

        with pytest.raises(NotImplementedError, match="not supported by DashScope"):
            calls[operation]()


@pytest.mark.parametrize(
    "provider,expected",
    [
        ("dashscope", DashScopeVideoConfig),
        ("qwencloud", QwenCloudVideoConfig),
        ("qwen_ai_platform", QwenAIPlatformVideoConfig),
    ],
)
def test_provider_resolves_to_a_video_config(provider, expected):
    """Without this registration litellm answers 'video generation is not
    supported for dashscope' before any transform runs."""
    import litellm
    from litellm.utils import ProviderConfigManager

    config = ProviderConfigManager.get_provider_video_config(
        model="wan3.0-video", provider=litellm.LlmProviders(provider)
    )

    assert type(config) is expected


VIDEO_MODEL_TIERS: Final = (
    ("wan3.0-video", ("480p", "720p", "1080p")),
    ("wan3.0-video-prime", ("480p", "720p", "1080p")),
    ("happyhorse-1.1-t2v", ("480p", "720p", "1080p")),
    ("happyhorse-1.1-i2v", ("480p", "720p", "1080p")),
    ("happyhorse-1.1-r2v", ("480p", "720p", "1080p")),
    ("happyhorse-1.0-t2v", ("720p", "1080p")),
    ("happyhorse-1.0-i2v", ("720p", "1080p")),
    ("happyhorse-1.0-r2v", ("720p", "1080p")),
    ("wan2.7-t2v", ("720p", "1080p")),
    ("wan2.7-i2v", ("720p", "1080p")),
    ("wan2.7-r2v", ("720p", "1080p")),
    ("happywan", ("480p", "720p", "1080p")),
    ("happywan-prime", ("480p", "720p", "1080p", "4k", "4k_hdr")),
    ("happywan-prime-us", ("480p", "720p", "1080p", "4k", "4k_hdr")),
)


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeVideoPricing:
    @pytest.mark.parametrize("provider", ["dashscope", "qwencloud", "qwen_ai_platform"])
    @pytest.mark.parametrize("model,tiers", VIDEO_MODEL_TIERS)
    def test_every_supported_tier_has_its_own_rate(self, provider, model, tiers):
        """A tier without its own rate falls back to the base rate, so a 480P
        video would silently bill at the 1080P price; a missing alias entry
        bills the whole video at zero."""
        from litellm import get_model_info

        info = get_model_info(model=model, custom_llm_provider=provider)

        assert all(info.get(f"output_cost_per_second_{tier}", 0) > 0 for tier in tiers), info

    @pytest.mark.parametrize(
        "usage,expected_cost",
        [
            ({"SR": 480, "duration": 5}, 5 * 0.1),
            ({"SR": 720, "duration": 5}, 5 * 0.2),
            ({"SR": 1080, "duration": 8}, 8 * 0.3),
        ],
    )
    def test_delivered_tier_and_duration_bill_at_that_tier_rate(self, usage, expected_cost):
        from litellm.cost.video.pricing import video_generation_cost

        model_info = {
            "output_cost_per_second": 0.3,
            "output_cost_per_second_480p": 0.1,
            "output_cost_per_second_720p": 0.2,
            "output_cost_per_second_1080p": 0.3,
        }
        payload = {
            "output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
            "usage": usage,
        }
        video_obj = DashScopeVideoConfig().transform_video_status_retrieve_response(
            raw_response=_mock_response(payload), logging_obj=None, custom_llm_provider="dashscope"
        )

        cost = video_generation_cost(
            model="wan3.0-video",
            duration_seconds=video_obj.usage["duration_seconds"],
            model_info=model_info,
            video_resolution=video_obj.usage["video_resolution"],
        )

        assert cost == pytest.approx(expected_cost)

    @pytest.mark.parametrize("provider", ["dashscope", "qwencloud", "qwen_ai_platform"])
    @pytest.mark.parametrize("model,tiers", VIDEO_MODEL_TIERS)
    def test_higher_tiers_never_bill_less_and_1080p_is_the_default(self, provider, model, tiers):
        """DashScope defaults to 1080P, so an unlabelled video must bill at the
        1080P rate rather than the cheapest tier."""
        from litellm import get_model_info

        info = get_model_info(model=model, custom_llm_provider=provider)
        rates = [info[f"output_cost_per_second_{tier}"] for tier in tiers]

        assert rates == sorted(rates)
        assert info["output_cost_per_second"] == info["output_cost_per_second_1080p"]

    @pytest.mark.parametrize("model,_", VIDEO_MODEL_TIERS)
    def test_each_prefix_is_priced_for_the_region_its_default_host_serves(self, model, _):
        """dashscope and qwen_ai_platform default to the Beijing host and
        qwencloud to the international one, so the two Beijing-routed prefixes
        must share a rate card."""
        from litellm import get_model_info

        dashscope = get_model_info(model=model, custom_llm_provider="dashscope")
        qwen_ai_platform = get_model_info(model=model, custom_llm_provider="qwen_ai_platform")

        assert dashscope["output_cost_per_second_1080p"] == qwen_ai_platform["output_cost_per_second_1080p"]


@pytest.mark.usefixtures("local_model_cost_map")
class TestDashScopeHappyWanBilling:
    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_every_prefix_carries_the_same_happywan_constraints(self, provider, model):
        info = get_model_info(model=model, custom_llm_provider=provider)
        entry = info["provider_specific_entry"]
        offered_tiers = {"480p", "720p", "1080p"} | ({"4k"} if model in _HAPPYWAN_4K_MODELS else set())

        assert entry["dashscope_video_default_duration"] == -1
        assert entry["dashscope_video_reference_input"] == "first_frame"
        assert entry["dashscope_video_min_duration"] == _HAPPYWAN_MIN_DURATION
        assert entry["dashscope_video_max_duration"] == _HAPPYWAN_MAX_DURATION
        assert entry["dashscope_video_media_limits"] == _HAPPYWAN_MEDIA_LIMITS
        assert entry["dashscope_video_frames"] == {tier: _HAPPYWAN_FRAMES[tier] for tier in offered_tiers}
        for tier, cost_field in (
            ("480p", "output_cost_per_second_480p"),
            ("720p", "output_cost_per_second_720p"),
            ("1080p", "output_cost_per_second_1080p"),
        ):
            assert info.get(cost_field, 0) > 0, (provider, model, tier)
            assert info.get(cost_field.replace("output_", "input_"), 0) > 0, (provider, model, tier)
        assert info["input_cost_per_second"] == info["input_cost_per_second_1080p"]
        has_4k = info.get("output_cost_per_second_4k") is not None
        has_4k_hdr = info.get("output_cost_per_second_4k_hdr") is not None
        assert has_4k == ("4k" in entry["dashscope_video_frames"])
        assert has_4k_hdr == has_4k
        assert (info.get("input_cost_per_second_4k") is not None) == has_4k
        assert (info.get("input_cost_per_second_4k_hdr") is not None) == has_4k

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model,size,expected_tier", _HAPPYWAN_BILLING_SIZE_CASES)
    def test_a_requested_size_bills_at_the_tier_it_maps_to(self, provider, model, size, expected_tier):
        mapped = DashScopeVideoConfig().map_openai_params({"size": size}, model, drop_params=False)
        data, _, _ = _create({**mapped, "duration": 7}, model=model)
        video_obj = _queued_video(model, data, provider)
        info = get_model_info(model=model, custom_llm_provider=provider)
        expected_cost = 7 * info[f"output_cost_per_second_{expected_tier}"]

        assert video_obj.usage == {"duration_seconds": 7.0, "video_resolution": expected_tier}
        assert expected_cost > 0
        assert _video_cost(video_obj, model, provider) == pytest.approx(expected_cost)

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_4K_MODELS)
    def test_4k_hdr_bills_at_the_hdr_rate(self, provider, model):
        data, _, _ = _create({"duration": 6, "resolution": "4K", "dynamic_range": "hdr"}, model=model)
        video_obj = _queued_video(model, data, provider)
        info = get_model_info(model=model, custom_llm_provider=provider)

        assert video_obj.usage == {"duration_seconds": 6.0, "video_resolution": "4k_hdr"}
        assert _video_cost(video_obj, model, provider) == pytest.approx(6 * info["output_cost_per_second_4k_hdr"])
        assert info["output_cost_per_second_4k_hdr"] > info["output_cost_per_second_4k"]

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_an_omitted_resolution_bills_the_1080p_default(self, provider, model):
        data, _, _ = _create({"duration": 5}, model=model)
        video_obj = _queued_video(model, data, provider)
        info = get_model_info(model=model, custom_llm_provider=provider)

        assert video_obj.usage == {"duration_seconds": 5.0, "video_resolution": "1080p"}
        assert _video_cost(video_obj, model, provider) == pytest.approx(5 * info["output_cost_per_second"])

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    def test_a_tier_happywan_lacks_never_bills_at_that_tier(self, provider):
        data, _, _ = _create({"duration": 5, "resolution": "4K"}, model="happywan", drop_params=True)
        video_obj = _queued_video("happywan", data, provider)
        info = get_model_info(model="happywan", custom_llm_provider=provider)

        assert data["parameters"] == {"duration": 5}
        assert video_obj.usage == {"duration_seconds": 5.0, "video_resolution": "1080p"}
        assert _video_cost(video_obj, "happywan", provider) == pytest.approx(5 * info["output_cost_per_second_1080p"])

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    def test_a_ratio_dropped_under_drop_params_bills_the_requested_tier(self, provider):
        data, _, _ = _create(
            {"duration": 5, "resolution": "720P", "ratio": "DCI"}, model="happywan-prime", drop_params=True
        )
        video_obj = _queued_video("happywan-prime", data, provider)
        info = get_model_info(model="happywan-prime", custom_llm_provider=provider)

        assert data["parameters"] == {"duration": 5, "resolution": "720P"}
        assert video_obj.usage == {"duration_seconds": 5.0, "video_resolution": "720p"}
        assert _video_cost(video_obj, "happywan-prime", provider) == pytest.approx(
            5 * info["output_cost_per_second_720p"]
        )

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model,tier,sr,dynamic_range", _HAPPYWAN_DELIVERED_TIER_CASES)
    def test_a_delivered_task_bills_its_reported_tier_and_duration(self, provider, model, tier, sr, dynamic_range):
        usage = {"duration": 4.0, "SR": sr, "ratio": "16:9"}
        if dynamic_range is not None:
            usage["dynamic_range"] = dynamic_range
        video_obj = _delivered_video(usage)
        info = get_model_info(model=model, custom_llm_provider=provider)

        assert video_obj.usage == {"duration_seconds": 4.0, "video_resolution": tier}
        assert _video_cost(video_obj, model, provider) == pytest.approx(4.0 * info[f"output_cost_per_second_{tier}"])

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_4K_MODELS)
    def test_a_delivered_task_reports_and_bills_its_input_video_seconds(self, provider, model):
        video_obj = _delivered_video(
            {"duration": 12.0, "input_video_duration": 7.0, "output_video_duration": 5.0, "SR": 2160, "ratio": "16:9"}
        )
        info = get_model_info(model=model, custom_llm_provider=provider)

        assert video_obj.usage == {
            "duration_seconds": 12.0,
            "input_video_duration_seconds": 7.0,
            "video_resolution": "4k",
        }
        assert _video_cost(video_obj, model, provider) == pytest.approx(12.0 * info["output_cost_per_second_4k"])
        assert _video_status_cost(video_obj, model, provider) == pytest.approx(7.0 * info["input_cost_per_second_4k"])
        assert info["input_cost_per_second_4k"] < info["output_cost_per_second_4k"]

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model,tier,sr,dynamic_range", _HAPPYWAN_DELIVERED_TIER_CASES)
    def test_a_completed_poll_bills_input_video_seconds_at_the_delivered_tier(
        self, provider, model, tier, sr, dynamic_range
    ):
        usage = {"duration": 8.0, "input_video_duration": 3.0, "output_video_duration": 5.0, "SR": sr, "ratio": "16:9"}
        if dynamic_range is not None:
            usage["dynamic_range"] = dynamic_range
        video_obj = _delivered_video(usage, model=model)
        info = get_model_info(model=model, custom_llm_provider=provider)

        assert _video_status_cost(video_obj, model, provider) == pytest.approx(
            3.0 * info[f"input_cost_per_second_{tier}"]
        )

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_a_completed_poll_without_input_video_bills_nothing(self, provider, model):
        """Output seconds are billed at create time, so the status poll only ever bills input video seconds."""
        video_obj = _delivered_video({"duration": 5.0, "SR": 1080, "ratio": "16:9"}, model=model)

        assert "input_video_duration_seconds" not in video_obj.usage
        assert _video_status_cost(video_obj, model, provider) == 0.0

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    def test_a_delivered_task_overrides_the_create_time_estimate(self, provider):
        data, _, _ = _create({"duration": 5, "resolution": "1080P"}, model="happywan-prime")
        queued = _queued_video("happywan-prime", data, provider)
        delivered = _delivered_video({"duration": 5.0, "SR": 720, "ratio": "16:9"})
        info = get_model_info(model="happywan-prime", custom_llm_provider=provider)

        assert queued.usage == {"duration_seconds": 5.0, "video_resolution": "1080p"}
        assert delivered.usage == {"duration_seconds": 5.0, "video_resolution": "720p"}
        assert _video_cost(delivered, "happywan-prime", provider) == pytest.approx(
            5.0 * info["output_cost_per_second_720p"]
        )
        assert _video_cost(delivered, "happywan-prime", provider) < _video_cost(queued, "happywan-prime", provider)

    @pytest.mark.parametrize("provider", _HAPPYWAN_PROVIDERS)
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    def test_reference_media_adds_no_surcharge_over_the_requested_video(self, provider, model):
        plain, _, _ = _create({"duration": 5, "resolution": "1080P"}, model=model)
        references, _, _ = _create(
            {
                "duration": 5,
                "resolution": "1080P",
                "media": [*_media_entries("reference_image", 50), *_media_entries("reference_audio", 10)],
                "reference_task_type": "reference",
            },
            model=model,
        )
        plain_video = _queued_video(model, plain, provider)
        supplied_video = _queued_video(model, references, provider)

        assert supplied_video.usage == plain_video.usage == {"duration_seconds": 5.0, "video_resolution": "1080p"}
        assert _video_cost(supplied_video, model, provider) == pytest.approx(_video_cost(plain_video, model, provider))

    @pytest.mark.parametrize("model,tier,ratio,pixels", _HAPPYWAN_FRAME_CASES)
    def test_a_delivered_task_reports_the_documented_size_for_its_tier_and_ratio(self, model, tier, ratio, pixels):
        sr = {"480p": 480, "720p": 720, "1080p": 1080, "4k": 2160}[tier]
        video_obj = _delivered_video({"duration": 4.0, "SR": sr, "ratio": ratio}, model=model)

        assert video_obj.size == pixels

    @pytest.mark.parametrize(
        "usage,model,expected_size",
        [
            ({"SR": 1080, "ratio": "1259:540"}, "happywan", "2518x1080"),
            ({"SR": 720, "ratio": "5:4"}, "happywan", "900x720"),
            ({"SR": 2160, "ratio": "17:9"}, "happywan-prime", "4096x2160"),
            ({"SR": 2160, "ratio": "UHD"}, "happywan-prime-us", "3840x2160"),
        ],
    )
    def test_a_delivered_ratio_resolves_to_documented_pixels_or_scales_from_the_shortest_side(
        self, usage, model, expected_size
    ):
        video_obj = _delivered_video({"duration": 4.0, **usage}, model=model)

        assert video_obj.size == expected_size

    def test_a_delivered_task_without_a_ratio_reports_no_size(self):
        video_obj = _delivered_video({"duration": 4.0, "SR": 1080})

        assert video_obj.size is None


class TestDashScopeVideoEndToEndRequest:
    """
    Drive the real litellm entrypoint rather than calling the transform directly.

    ``video_generation()`` runs map_openai_params first and passes only the
    *mapped* params to transform_video_create_request, so anything the mapper
    drops never reaches the request builder. Asserting on the JSON the handler
    actually serialized also catches body fragments that aren't JSON-encodable.
    """

    @staticmethod
    async def _capture(**kwargs):
        sent: Final[list[httpx.Request]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"output": {"task_status": "PENDING", "task_id": "t1"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            request_kwargs: Final = {"api_key": "sk-test", "api_base": API_BASE, "client": handler, **kwargs}
            try:
                video = await avideo_generation(**request_kwargs)
            except UnsupportedParamsError as error:
                return sent, None, error
        return sent, video, None

    @staticmethod
    async def _wire_request(**kwargs) -> dict:
        sent, video, error = await TestDashScopeVideoEndToEndRequest._capture(**kwargs)
        if error is not None:
            raise error

        (request,) = sent
        return {
            "serialized": json.loads(request.content),
            "headers": dict(request.headers),
            "url": str(request.url),
            "video": video,
        }

    @pytest.mark.asyncio
    async def test_input_reference_survives_param_mapping_into_the_body(self):
        """Regression: map_openai_params used to drop input_reference, so an
        image-to-video call silently degraded to text-to-video."""
        captured = await self._wire_request(
            model="dashscope/wan3.0-video",
            prompt="make it move",
            input_reference="https://x/first.png",
            seconds="10",
        )

        assert captured["serialized"]["input"]["media"] == [{"type": "first_frame", "url": "https://x/first.png"}]
        assert captured["serialized"]["parameters"]["duration"] == 10
        assert "input_reference" not in captured["serialized"]["input"]
        assert "input_reference" not in captured["serialized"].get("parameters", {})

    @pytest.mark.asyncio
    async def test_happyhorse_r2v_input_reference_reaches_the_body_as_a_reference_image(self):
        captured = await self._wire_request(
            model="dashscope/happyhorse-1.1-r2v",
            prompt="make it move",
            input_reference="https://x/subject.png",
        )

        assert captured["serialized"]["input"]["media"] == [{"type": "reference_image", "url": "https://x/subject.png"}]

    @pytest.mark.asyncio
    async def test_file_input_reference_is_json_encodable(self):
        """Regression: the first_frame entry was built as a MappingProxyType,
        which json.dumps refuses, so every i2v request raised before sending."""
        captured = await self._wire_request(
            model="dashscope/wan3.0-video",
            prompt="make it move",
            input_reference=io.BytesIO(PNG_BYTES),
        )

        media = captured["serialized"]["input"]["media"]
        assert media[0]["type"] == "first_frame"
        assert media[0]["url"].startswith("data:image/png;base64,")

    @pytest.mark.asyncio
    async def test_auth_and_async_headers_reach_the_wire(self):
        """DashScope rejects the call outright without X-DashScope-Async."""
        captured = await self._wire_request(model="dashscope/wan3.0-video", prompt="p")

        headers = {k.lower(): v for k, v in captured["headers"].items()}
        assert headers["x-dashscope-async"] == "enable"
        assert headers["authorization"] == "Bearer sk-test"

    @pytest.mark.asyncio
    async def test_size_reaches_the_body_as_ratio_plus_resolution(self):
        captured = await self._wire_request(
            model="dashscope/happyhorse-1.1-t2v", prompt="a train", seconds="5", size="1920x1080"
        )

        assert captured["serialized"]["parameters"] == {
            "resolution": "1080P",
            "ratio": "16:9",
            "duration": 5,
        }

    @pytest.mark.asyncio
    async def test_multi_role_media_array_reaches_the_body_intact(self):
        media = [
            {"type": "reference_image", "url": "https://x/subject.png"},
            {"type": "reference_audio", "url": "https://x/a.mp3"},
        ]
        captured = await self._wire_request(
            model="dashscope/wan3.0-video", prompt="视频1", media=media, duration=15, resolution="1080P"
        )

        assert captured["serialized"]["input"]["media"] == media
        assert captured["serialized"]["parameters"]["duration"] == 15

    @pytest.mark.asyncio
    async def test_extra_body_fields_reach_dashscope_but_litellm_call_options_do_not(self):
        """Regression: extra_body fields were silently dropped from the body. Unlisted
        kwargs still stay behind, since litellm's own call options arrive the same way."""
        captured = await self._wire_request(
            model="dashscope/wan3.0-video",
            prompt="p",
            seconds="5",
            extra_body={"shot_type": "multi", "negative_prompt": "blurry"},
            drop_params=True,
        )

        assert captured["serialized"]["parameters"] == {"duration": 5, "shot_type": "multi"}
        assert captured["serialized"]["input"] == {"prompt": "p", "negative_prompt": "blurry"}

    @pytest.mark.asyncio
    async def test_a_size_in_a_tier_the_model_lacks_never_reaches_dashscope(self):
        with pytest.raises(UnsupportedParamsError, match="480P"):
            await self._wire_request(model="dashscope/wan2.7-t2v", prompt="p", size="854x480")

    @pytest.mark.asyncio
    async def test_happywan_reference_request_reaches_the_wire_with_its_size_and_options(self):
        media = [
            {"type": "reference_image", "url": "https://x/subject.png"},
            {"type": "reference_audio", "url": "https://x/voice.mp3"},
        ]
        captured = await self._wire_request(
            model="dashscope/happywan-prime",
            prompt="a cat on a roof",
            seconds="6",
            size="4096x2160",
            media=media,
            reference_task_type="reference",
            output_format="mov",
            return_last_frame=True,
        )

        assert captured["serialized"] == {
            "model": "happywan-prime",
            "input": {"prompt": "a cat on a roof", "media": media},
            "parameters": {
                "resolution": "4K",
                "ratio": "DCI",
                "duration": 6,
                "reference_task_type": "reference",
                "output_format": "mov",
                "return_last_frame": True,
            },
        }
        assert captured["video"].usage == {"duration_seconds": 6.0, "video_resolution": "4k"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model,size,expected_resolution,expected_ratio",
        [
            ("dashscope/happywan", "854x480", "480P", "16:9"),
            ("dashscope/happywan", "3840x2160", "1080P", "16:9"),
            ("dashscope/happywan-prime", "752x560", "480P", "4:3"),
            ("dashscope/happywan-prime", "1280x720", "720P", "16:9"),
            ("dashscope/happywan-prime", "4096x2160", "4K", "DCI"),
            ("dashscope/happywan-prime-us", "2206x946", "1080P", "21:9"),
            ("dashscope/happywan-prime-us", "2160x3840", "4K", "9:16"),
        ],
    )
    async def test_happywan_size_reaches_the_body_as_its_documented_tier_and_ratio(
        self, model, size, expected_resolution, expected_ratio
    ):
        captured = await self._wire_request(model=model, prompt="a train", seconds="5", size=size)

        assert captured["serialized"]["parameters"] == {
            "resolution": expected_resolution,
            "ratio": expected_ratio,
            "duration": 5,
        }
        assert captured["video"].usage == {
            "duration_seconds": 5.0,
            "video_resolution": expected_resolution.lower(),
        }

    @pytest.mark.asyncio
    async def test_happywan_workspace_host_is_preserved_in_the_request_url(self):
        host = "https://ws-123456.cn-beijing.maas.aliyuncs.com"
        captured = await self._wire_request(
            model="dashscope/happywan-prime-us", prompt="p", seconds="8", size="1920x1080", api_base=host
        )

        assert captured["url"] == host + SYNTHESIS_URL.removeprefix(API_BASE)
        assert captured["serialized"]["parameters"] == {"resolution": "1080P", "ratio": "16:9", "duration": 8}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix", _HAPPYWAN_PROVIDERS)
    async def test_happywan_reference_request_reaches_the_wire_for_every_prefix(self, prefix):
        media = [
            {"type": "reference_image", "url": "https://x/subject.png"},
            {"type": "reference_audio", "url": "https://x/voice.mp3"},
        ]
        captured = await self._wire_request(
            model=f"{prefix}/happywan",
            prompt="a cat on a roof",
            seconds="5",
            size="854x480",
            media=media,
            reference_task_type="reference",
        )

        assert captured["serialized"] == {
            "model": "happywan",
            "input": {"prompt": "a cat on a roof", "media": media},
            "parameters": {
                "resolution": "480P",
                "ratio": "16:9",
                "duration": 5,
                "reference_task_type": "reference",
            },
        }
        assert captured["video"].usage == {"duration_seconds": 5.0, "video_resolution": "480p"}

    @pytest.mark.asyncio
    async def test_happywan_file_input_reference_reaches_the_body_as_a_first_frame_data_uri(self):
        captured = await self._wire_request(
            model="dashscope/happywan-prime",
            prompt="make it move",
            seconds="5",
            input_reference=io.BytesIO(PNG_BYTES),
        )

        media = captured["serialized"]["input"]["media"]
        assert media[0]["type"] == "first_frame"
        assert media[0]["url"].startswith("data:image/png;base64,")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", _HAPPYWAN_MODELS)
    @pytest.mark.parametrize("task_type", [None, "auto", "reference", "extend"])
    async def test_happywan_reference_video_reaches_dashscope(self, model, task_type):
        media = [{"type": "reference_video", "url": "https://x/v.mp4"}]
        kwargs: dict = {"model": f"dashscope/{model}", "prompt": "p", "seconds": "5", "media": media}
        if task_type is not None:
            kwargs["reference_task_type"] = task_type

        captured = await self._wire_request(**kwargs)

        assert captured["serialized"]["input"]["media"] == media
        headers = {k.lower(): v for k, v in captured["headers"].items()}
        assert "x-dashscope-ossresourceresolve" not in headers

    @pytest.mark.asyncio
    async def test_happywan_oss_reference_video_sets_the_oss_resolve_header(self):
        """A temp-uploaded reference video is only readable by DashScope when the request asks for OSS resolution."""
        media = [{"type": "reference_video", "url": "oss://bucket/ref.mp4"}]

        captured = await self._wire_request(
            model="dashscope/happywan-prime",
            prompt="p",
            seconds="5",
            media=media,
            reference_task_type="extend",
        )

        assert captured["serialized"]["input"]["media"] == media
        headers = {k.lower(): v for k, v in captured["headers"].items()}
        assert headers["x-dashscope-ossresourceresolve"] == "enable"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "extra,match",
        [
            (
                {
                    "media": [
                        {"type": "first_frame", "url": "https://x/a.png"},
                        {"type": "reference_image", "url": "https://x/b.png"},
                    ]
                },
                "cannot be combined",
            ),
            ({"media": _media_entries("reference_image", 51)}, "at most 50 entries of type reference_image"),
            ({"media": _media_entries("reference_audio", 11)}, "at most 10 entries of type reference_audio"),
            ({"media": _media_entries("first_frame", 2)}, "at most 1 entry of type first_frame"),
            ({"media": _media_entries("last_frame", 2)}, "at most 1 entry of type last_frame"),
            ({"media": [{"type": "image_url", "url": "https://x/a.png"}]}, "media type 'image_url' is not supported"),
            ({"seconds": "46"}, "must be between 2 and 45 seconds"),
            ({"seconds": "1"}, "must be between 2 and 45 seconds"),
            (
                {"seconds": "5", "ratio": "DCI", "resolution": "1080P"},
                "ratio 'DCI' is not accepted at resolution 1080P",
            ),
            ({"seconds": "5", "reference_task_type": "edit"}, "reference_task_type 'edit'"),
            ({"seconds": "5", "reference_task_type": "reference"}, "needs reference media"),
        ],
    )
    async def test_invalid_happywan_requests_never_reach_dashscope(self, extra, match):
        kwargs: dict = {"model": "dashscope/happywan-prime", "prompt": "p", "seconds": "5", **extra}

        sent, video, error = await self._capture(**kwargs)

        assert sent == []
        assert video is None
        assert isinstance(error, UnsupportedParamsError)
        assert error.status_code == 400
        assert match in str(error)


@pytest.mark.parametrize("drop_params", [False, True])
def test_existing_scalar_parameters_remain_accepted(drop_params: bool) -> None:
    params: Final = {"seed": 7, "duration": 6, "aspect_ratio": "9:16", "generate_audio": False}
    assert DashScopeVideoConfig().map_openai_params(params, "wan3.0-video", drop_params) == params


@pytest.mark.parametrize("field", ["frame_images", "input_references"])
def test_first_class_video_fields_are_rejected_or_dropped(field: str) -> None:
    config: Final = DashScopeVideoConfig()
    with pytest.raises(UnsupportedParamsError, match=field):
        config.map_openai_params({field: 1}, "video-model", False)
    assert config.map_openai_params({field: 1}, "video-model", True) == config.map_openai_params(
        {}, "video-model", True
    )
