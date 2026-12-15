"""
Tests for MiniMax-H3 video generation transformation.
"""

import base64
import io
import json
import time
import traceback
from collections.abc import Mapping
from typing import Final, cast
from unittest.mock import Mock

import httpx
import pytest

import litellm
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.minimax.videos.transformation import (
    MINIMAX_VIDEO_DEFAULT_RESOLUTION,
    MinimaxVideoConfig,
    MinimaxVideoError,
    _MiniMaxTask,
    _TaskError,
    _video_url_from_task,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams
from litellm.types.videos.utils import (
    decode_video_id_with_provider,
    encode_video_id_with_provider,
)
from litellm.videos.main import avideo_content, avideo_generation, avideo_status

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

API_BASE = "https://api.minimax.io"


def _json_response(payload: dict) -> httpx.Response:
    return httpx.Response(200, json=payload, request=httpx.Request("GET", API_BASE))


def _query_response(task: dict) -> httpx.Response:
    return _json_response({"task": task})


class TestMinimaxVideoCreateRequest:
    def test_text_to_video_defaults(self):
        """A prompt-only request must build the content array and apply
        MiniMax's required resolution/duration/ratio when the caller omits them."""
        data, files, url = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="A cinematic shot of a lighthouse at dusk",
            api_base=API_BASE,
            video_create_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert url == f"{API_BASE}/v2/video_generation"
        assert files == ()
        assert data["model"] == "MiniMax-H3"
        assert data["content"] == [{"type": "text", "text": "A cinematic shot of a lighthouse at dusk"}]
        assert data["resolution"] == "768P"
        assert data["duration"] == 5
        assert data["ratio"] == "16:9"

    def test_explicit_params_beat_defaults(self):
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3-Max",
            prompt="prompt",
            api_base=API_BASE,
            video_create_optional_request_params={"resolution": "480P", "duration": 9, "ratio": "9:16"},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["model"] == "MiniMax-H3-Max"
        assert data["resolution"] == "480P"
        assert data["duration"] == 9
        assert data["ratio"] == "9:16"

    def test_map_openai_params_converts_seconds_and_size(self):
        """OpenAI ``seconds``/``size`` must become MiniMax ``duration``/``ratio``
        (1280x720 reduces to 16:9), not be forwarded verbatim."""
        mapped = MinimaxVideoConfig().map_openai_params(
            video_create_optional_params={"seconds": "5", "size": "1280x720", "resolution": "2K"},
            model="MiniMax-H3",
            drop_params=False,
        )

        assert mapped["duration"] == 5
        assert mapped["ratio"] == "16:9"
        assert mapped["resolution"] == "2K"
        assert "seconds" not in mapped
        assert "size" not in mapped

    def test_map_openai_params_drops_fields_minimax_never_takes(self):
        mapped = MinimaxVideoConfig().map_openai_params(
            video_create_optional_params={"user": "u1", "prompt": "p"},
            model="MiniMax-H3",
            drop_params=False,
        )

        assert mapped == {}

    @pytest.mark.parametrize(
        "param,value",
        [
            ("characters", [{"id": "c"}]),
            ("image", {"gcsUri": "gs://b/i.png"}),
            ("seed", 7),
            ("negative_prompt", "blurry"),
            ("n", 2),
            ("quality", "high"),
        ],
    )
    def test_unsupported_param_is_rejected_unless_drop_params(self, param, value):
        """Silently dropping a param the caller asked for hides that it had no
        effect; only drop_params opts into that."""
        config = MinimaxVideoConfig()

        with pytest.raises(UnsupportedParamsError, match="drop_params") as raised:
            config.map_openai_params(video_create_optional_params={param: value}, model="MiniMax-H3", drop_params=False)
        assert raised.value.status_code == 400

        assert (
            config.map_openai_params(video_create_optional_params={param: value}, model="MiniMax-H3", drop_params=True)
            == {}
        )

    @pytest.mark.parametrize("size", ["0x0", "1280x0", "0x720", "0:9", "16:0", "wide", "1280*720", "1280x720x3", ""])
    def test_invalid_size_is_a_bad_request(self, size):
        """A zero side would divide by zero in the ratio reduction; anything
        unparseable used to vanish and silently fall back to 16:9."""
        with pytest.raises(BadRequestError, match="size") as raised:
            MinimaxVideoConfig().map_openai_params(
                video_create_optional_params={"size": size}, model="MiniMax-H3", drop_params=False
            )

        assert raised.value.status_code == 400

    def test_ratio_size_passes_through_reduced(self):
        mapped = MinimaxVideoConfig().map_openai_params(
            video_create_optional_params={"size": "32:18"}, model="MiniMax-H3", drop_params=False
        )

        assert mapped["ratio"] == "16:9"

    @pytest.mark.parametrize("seconds", ["0", "-5", "abc", "5.5", "", True, 0, -3, 5.0])
    def test_invalid_seconds_is_a_bad_request(self, seconds):
        """An unparseable duration used to fall back to the 5 s default, so
        the caller got and paid for a video of a length they never asked for."""
        with pytest.raises(BadRequestError, match="seconds") as raised:
            MinimaxVideoConfig().map_openai_params(
                video_create_optional_params={"seconds": seconds}, model="MiniMax-H3", drop_params=False
            )

        assert raised.value.status_code == 400

    @pytest.mark.parametrize("duration", ["ten", 0, -1, True])
    def test_invalid_duration_override_is_a_bad_request(self, duration):
        """duration can also arrive through extra_body or parameters, past the
        seconds mapping; it is what gets billed, so it is checked again."""
        with pytest.raises(BadRequestError, match="seconds"):
            MinimaxVideoConfig().transform_video_create_request(
                model="MiniMax-H3",
                prompt="p",
                api_base=API_BASE,
                video_create_optional_request_params={"duration": duration},
                litellm_params=GenericLiteLLMParams(),
                headers={},
            )

    def test_map_openai_params_explicit_ratio_wins_over_size(self):
        mapped = MinimaxVideoConfig().map_openai_params(
            video_create_optional_params={"size": "1280x720", "ratio": "4:3"},
            model="MiniMax-H3",
            drop_params=False,
        )

        assert mapped["ratio"] == "4:3"

    def test_map_openai_params_merges_parameters_block(self):
        mapped = MinimaxVideoConfig().map_openai_params(
            video_create_optional_params={"parameters": {"callback_url": "https://cb.example/hook", "ratio": "1:1"}},
            model="MiniMax-H3",
            drop_params=False,
        )

        assert mapped == {"callback_url": "https://cb.example/hook", "ratio": "1:1"}

    def test_non_object_parameters_is_a_bad_request(self):
        with pytest.raises(BadRequestError, match="parameters") as raised:
            MinimaxVideoConfig().map_openai_params(
                video_create_optional_params={"parameters": "callback_url=x"},
                model="MiniMax-H3",
                drop_params=False,
            )

        assert raised.value.status_code == 400

    def test_image_reference_file_becomes_first_frame_data_uri(self):
        """A file input_reference must arrive as a first_frame content item
        carrying a base64 data URI, and text-only ratio defaults must not apply."""
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="Pull focus to the people in the background",
            api_base=API_BASE,
            video_create_optional_request_params={"input_reference": io.BytesIO(PNG_BYTES)},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        image_item = data["content"][1]
        assert image_item["type"] == "image_url"
        assert image_item["role"] == "first_frame"
        assert image_item["image_url"]["url"].startswith("data:image/png;base64,")
        encoded = image_item["image_url"]["url"].split(",", 1)[1]
        assert base64.b64decode(encoded) == PNG_BYTES
        assert "ratio" not in data

    @pytest.mark.parametrize(
        ("file_tuple", "expected_type"),
        [
            (("frame.png", PNG_BYTES), "image/png"),
            (("frame.png", io.BytesIO(PNG_BYTES), "image/png"), "image/png"),
            (("frame.webp", PNG_BYTES, "image/webp", {}), "image/webp"),
        ],
    )
    def test_file_tuple_reference_sends_the_file_bytes(self, file_tuple, expected_type):
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="Pull focus to the people in the background",
            api_base=API_BASE,
            video_create_optional_request_params={"input_reference": file_tuple},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        url = data["content"][1]["image_url"]["url"]
        assert url.startswith(f"data:{expected_type};base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == PNG_BYTES

    def test_first_frame_reference_is_kept_alongside_explicit_media(self):
        media = [
            {"type": "audio_url", "audio_url": {"url": "https://cdn.example.com/ref.mp3"}, "role": "reference_audio"},
        ]
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="Character speaking",
            api_base=API_BASE,
            video_create_optional_request_params={
                "content": media,
                "input_reference": "https://cdn.example.com/frame.png",
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["content"] == [
            {"type": "text", "text": "Character speaking"},
            *media,
            {"type": "image_url", "image_url": {"url": "https://cdn.example.com/frame.png"}, "role": "first_frame"},
        ]

    def test_image_reference_url_passthrough(self):
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="Add more steam to the ramen bowl",
            api_base=API_BASE,
            video_create_optional_request_params={"input_reference": "https://cdn.example.com/frame.png"},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["content"][1] == {
            "type": "image_url",
            "image_url": {"url": "https://cdn.example.com/frame.png"},
            "role": "first_frame",
        }

    def test_explicit_media_content_follows_the_prompt(self):
        """Multimodal-reference (r2va) callers supply the media items; they pass
        through after the prompt and suppress the text-only ratio default."""
        media = [
            {"type": "image_url", "image_url": {"url": "https://cdn.example.com/ref.png"}, "role": "reference_image"},
            {"type": "audio_url", "audio_url": {"url": "https://cdn.example.com/ref.mp3"}, "role": "reference_audio"},
        ]
        data, _, _ = MinimaxVideoConfig().transform_video_create_request(
            model="MiniMax-H3",
            prompt="Character speaking",
            api_base=API_BASE,
            video_create_optional_request_params={"content": media},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["content"] == [{"type": "text", "text": "Character speaking"}, *media]
        assert "ratio" not in data

    @pytest.mark.parametrize(
        "content",
        [
            [{"type": "text", "text": "unscanned text"}, {"type": "image_url"}],
            [{"type": "image_url", "image_url": {"url": "https://x/a.png"}, "text": "unscanned text"}],
            [{"type": "image_url", "image_url": {"url": "https://x/a.png", "text": "unscanned text"}}],
            [{"type": "text", "text": "unscanned text"}, "not an item"],
            "unscanned text",
        ],
    )
    def test_malformed_content_cannot_smuggle_unscanned_text(self, content):
        """A text item hidden behind a malformed sibling, or text on a media
        item, must be rejected rather than let through by a lenient parse."""
        with pytest.raises(UnsupportedParamsError) as raised:
            MinimaxVideoConfig().transform_video_create_request(
                model="MiniMax-H3",
                prompt="a calm lake",
                api_base=API_BASE,
                video_create_optional_request_params={"content": content},
                litellm_params=GenericLiteLLMParams(),
                headers={},
            )

        assert raised.value.status_code == 400


    def test_text_inside_content_is_rejected_so_guardrails_cannot_be_bypassed(self):
        """Guardrails scan prompt; a text item smuggled into content would reach
        MiniMax unscanned while a harmless prompt passed the check."""
        with pytest.raises(UnsupportedParamsError, match="as prompt") as raised:
            MinimaxVideoConfig().transform_video_create_request(
                model="MiniMax-H3",
                prompt="a calm lake",
                api_base=API_BASE,
                video_create_optional_request_params={"content": [{"type": "text", "text": "unscanned text"}]},
                litellm_params=GenericLiteLLMParams(),
                headers={},
            )

        assert raised.value.status_code == 400

    @pytest.mark.parametrize(
        "configured_api_base",
        (
            "https://api.minimax.cn/v1/",
            "https://api.minimax.cn/v1",
            "https://api.minimax.cn/anthropic",
            "https://api.minimax.cn/anthropic/",
            "https://api.minimax.cn",
            "https://api.minimax.cn/",
            "https://api.minimax.cn/v2",
        ),
    )
    def test_any_published_surface_base_reaches_video(self, configured_api_base):
        """A MiniMax key works across that host's API surfaces, so an existing
        chat credential must reach video whichever base it was configured with:
        MiniMax publishes .../v1 (OpenAI-compatible) and .../anthropic
        (Anthropic Messages) alongside the /v2 video API, and users also
        configure the bare host."""
        config = MinimaxVideoConfig()
        api_base = config.get_complete_url(model="MiniMax-H3", api_base=configured_api_base, litellm_params={})

        _, _, url = config.transform_video_create_request(
            model="MiniMax-H3",
            prompt="p",
            api_base=api_base,
            video_create_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert url == "https://api.minimax.cn/v2/video_generation"

    @pytest.mark.parametrize(
        ("configured_api_base", "expected"),
        (
            ("https://anthropic.example.com/v1", "https://anthropic.example.com"),
            ("https://api.minimax.cn/v1/proxy", "https://api.minimax.cn/v1/proxy"),
            ("https://gateway.internal/anthropic/shim", "https://gateway.internal/anthropic/shim"),
        ),
    )
    def test_surface_suffix_is_only_stripped_from_the_end(self, configured_api_base, expected):
        """Only a trailing surface segment marks the protocol. One appearing
        anywhere else is part of the address: cutting it out of the middle sends
        the request to a different path than the operator configured."""
        config = MinimaxVideoConfig()

        assert config.get_complete_url(model="MiniMax-H3", api_base=configured_api_base, litellm_params={}) == expected

    def test_get_complete_url_defaults_to_international_host(self):
        assert MinimaxVideoConfig().get_complete_url(model="MiniMax-H3", api_base=None, litellm_params={}) == (
            "https://api.minimax.io"
        )


class TestMinimaxVideoCreateResponse:
    def test_task_id_is_encoded_with_provider_and_model(self):
        """The create response only carries task_id; litellm must wrap it so
        later status/content/remix calls can route back to minimax."""
        video_obj = MinimaxVideoConfig().transform_video_create_response(
            model="MiniMax-H3",
            raw_response=_json_response({"task_id": "424010985738629"}),
            logging_obj=None,
            custom_llm_provider="minimax",
            request_data={"model": "MiniMax-H3", "content": [], "resolution": "2K", "duration": 5, "ratio": "16:9"},
        )

        assert video_obj.status == "queued"
        assert video_obj.model == "MiniMax-H3"
        assert video_obj.seconds == "5"
        decoded = decode_video_id_with_provider(video_obj.id)
        assert decoded["custom_llm_provider"] == "minimax"
        assert decoded["model_id"] == "MiniMax-H3"
        assert decoded["video_id"] == "424010985738629"

    def test_usage_carries_cost_inputs(self):
        video_obj = MinimaxVideoConfig().transform_video_create_response(
            model="MiniMax-H3",
            raw_response=_json_response({"task_id": "t1"}),
            logging_obj=None,
            custom_llm_provider="minimax",
            request_data={"resolution": "768P", "duration": 4},
        )

        assert video_obj.usage["duration_seconds"] == 4.0
        assert video_obj.usage["video_resolution"] == "768p"
        assert "input_image_count" not in video_obj.usage

    def test_create_response_carries_its_creation_time(self):
        before: Final = int(time.time())
        video_obj = MinimaxVideoConfig().transform_video_create_response(
            model="MiniMax-H3",
            raw_response=_json_response({"task_id": "t1"}),
            logging_obj=None,
            custom_llm_provider="minimax",
            request_data={"duration": 4},
        )

        assert before <= video_obj.created_at <= int(time.time())


class TestMinimaxVideoStatusUsage:
    def test_finished_task_reports_no_token_counts(self):
        """Regression: MiniMax's token counts rode into every status poll's usage,
        so each free poll added ~130k tokens to the deployment's TPM and logged a
        $0 billable-request warning."""
        video_obj = MinimaxVideoConfig().transform_video_status_retrieve_response(
            raw_response=_query_response(
                {
                    "id": "t1",
                    "model": "MiniMax-H3",
                    "status": "succeeded",
                    "content": {"url": "https://cdn.example.com/output.mp4"},
                    "duration": 4,
                    "usage": {
                        "total_seconds": 4,
                        "output_seconds": 4,
                        "total_tokens": 130196,
                        "prompt_tokens": 12,
                        "completion_tokens": 130184,
                    },
                }
            ),
            logging_obj=None,
            custom_llm_provider="minimax",
        )

        assert video_obj.usage["output_seconds"] == 4
        assert not any(key.endswith("tokens") for key in video_obj.usage)


class TestMinimaxVideoStatus:
    def test_succeeded_task_mapping(self):
        video_obj = MinimaxVideoConfig().transform_video_status_retrieve_response(
            raw_response=_query_response(
                {
                    "id": "424010985738629",
                    "model": "MiniMax-H3",
                    "status": "succeeded",
                    "created_at": 1785125529,
                    "updated_at": 1785125946,
                    "content": {"url": "https://cdn.example.com/output.mp4"},
                    "resolution": "2K",
                    "duration": 5,
                    "usage": {"total_seconds": 5, "input_seconds": 0, "output_seconds": 5, "input_image_count": 1},
                    "ratio": "16:9",
                    "task_type": "generation",
                    "modality": "video",
                }
            ),
            logging_obj=None,
            custom_llm_provider="minimax",
        )

        assert video_obj.status == "completed"
        assert video_obj.created_at == 1785125529
        assert video_obj.completed_at == 1785125946
        assert video_obj.seconds == "5"
        assert video_obj.model == "MiniMax-H3"
        assert video_obj.usage["output_seconds"] == 5
        decoded = decode_video_id_with_provider(video_obj.id)
        assert decoded["custom_llm_provider"] == "minimax"
        assert decoded["model_id"] == "MiniMax-H3"

    def test_running_task_maps_to_in_progress_without_completion(self):
        video_obj = MinimaxVideoConfig().transform_video_status_retrieve_response(
            raw_response=_query_response({"id": "t1", "model": "MiniMax-H3", "status": "running", "created_at": 1}),
            logging_obj=None,
            custom_llm_provider="minimax",
        )

        assert video_obj.status == "in_progress"
        assert video_obj.completed_at is None
        assert video_obj.usage is None

    def test_failed_task_maps_error(self):
        video_obj = MinimaxVideoConfig().transform_video_status_retrieve_response(
            raw_response=_query_response(
                {
                    "id": "t1",
                    "status": "failed",
                    "error": {"code": "1026", "message": "video description contains sensitive content"},
                    "created_at": 1,
                }
            ),
            logging_obj=None,
            custom_llm_provider="minimax",
        )

        assert video_obj.status == "failed"
        assert video_obj.error == {"code": "1026", "message": "video description contains sensitive content"}

    def test_request_decodes_task_id_from_wrapped_video_id(self):
        encoded_video_id = encode_video_id_with_provider("424010985738629", "minimax", "MiniMax-H3")
        url, data = MinimaxVideoConfig().transform_video_status_retrieve_request(
            video_id=encoded_video_id,
            api_base=API_BASE,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert url == f"{API_BASE}/v2/query/video_generation/424010985738629"
        assert data == {}

    def test_content_request_hits_query_endpoint(self):
        encoded_video_id = encode_video_id_with_provider("424010985738629", "minimax", "MiniMax-H3")
        url, data = MinimaxVideoConfig().transform_video_content_request(
            video_id=encoded_video_id,
            api_base=API_BASE,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert url == f"{API_BASE}/v2/query/video_generation/424010985738629"

    def test_video_url_from_task_pending_and_failed_are_client_errors(self):
        """A not-ready or failed task is the caller's state, so it must be a
        4xx; a bare ValueError surfaced as a 500 that the router retried."""
        with pytest.raises(MinimaxVideoError, match="still processing") as pending:
            _video_url_from_task(_MiniMaxTask(id="t1", status="running"))
        with pytest.raises(MinimaxVideoError, match="sensitive content") as failed:
            _video_url_from_task(_MiniMaxTask(id="t1", status="failed", error=_TaskError(message="sensitive content")))

        assert pending.value.status_code == 400
        assert failed.value.status_code == 400

    def test_not_ready_message_survives_the_handler_error_path(self):
        """The video handlers rebuild provider errors from response.text, so
        the message must ride on the response or it reaches the caller empty."""
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        with pytest.raises(MinimaxVideoError) as pending:
            _video_url_from_task(_MiniMaxTask(id="t1", status="queued"))
        with pytest.raises(MinimaxVideoError) as rebuilt:
            BaseLLMHTTPHandler()._handle_error(e=pending.value, provider_config=MinimaxVideoConfig())

        assert rebuilt.value.status_code == 400
        assert "still processing" in rebuilt.value.message

    def test_unknown_status_fails_loud_instead_of_reporting_queued(self):
        """Defaulting an unmapped status to queued would have callers poll a
        task that will never progress."""
        with pytest.raises(MinimaxVideoError, match="expired") as raised:
            MinimaxVideoConfig().transform_video_status_retrieve_response(
                raw_response=_query_response({"id": "t1", "status": "expired"}),
                logging_obj=None,
                custom_llm_provider="minimax",
            )

        assert raised.value.status_code == 502

    @pytest.mark.parametrize(
        "payload",
        [{}, {"task_id": ""}, {"task_id": None}, {"base_resp": {"status_code": 1004, "status_msg": "auth failed"}}],
    )
    def test_create_without_a_task_id_fails_closed(self, payload):
        """Without a task id there is nothing to poll or download, so a
        queued object with an empty id must not be returned (or billed)."""
        with pytest.raises(MinimaxVideoError) as raised:
            MinimaxVideoConfig().transform_video_create_response(
                model="MiniMax-H3",
                raw_response=_json_response(payload),
                logging_obj=None,
                custom_llm_provider="minimax",
                request_data={"resolution": "768P", "duration": 5},
            )

        assert raised.value.status_code == 502

    @pytest.mark.parametrize("payload", [{}, {"task": None}, {"task": {"status": "running"}}, {"task": {"id": ""}}])
    def test_status_without_a_task_fails_closed(self, payload):
        with pytest.raises(MinimaxVideoError) as raised:
            MinimaxVideoConfig().transform_video_status_retrieve_response(
                raw_response=_query_response(payload["task"]) if "task" in payload else _json_response(payload),
                logging_obj=None,
                custom_llm_provider="minimax",
            )

        assert raised.value.status_code == 502

    def test_delete_without_a_task_id_fails_closed(self):
        with pytest.raises(MinimaxVideoError):
            MinimaxVideoConfig().transform_video_delete_response(
                raw_response=_json_response({"status": "cancelled"}),
                logging_obj=None,
            )


class TestMinimaxVideoContentDownload:
    """The download URL comes out of MiniMax's response, so it is fetched
    through safe_get like any other URL litellm did not choose itself."""

    @pytest.mark.parametrize("url", ["http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8080/x.mp4"])
    def test_sync_download_refuses_internal_addresses(self, url):
        from litellm.litellm_core_utils.url_utils import SSRFError

        with pytest.raises(SSRFError):
            MinimaxVideoConfig().transform_video_content_response(
                raw_response=_query_response({"id": "t1", "status": "succeeded", "content": {"url": url}}),
                logging_obj=None,
            )

    @pytest.mark.asyncio
    async def test_async_download_refuses_internal_addresses(self):
        from litellm.litellm_core_utils.url_utils import SSRFError

        with pytest.raises(SSRFError):
            await MinimaxVideoConfig().async_transform_video_content_response(
                raw_response=_query_response(
                    {"id": "t1", "status": "succeeded", "content": {"url": "http://169.254.169.254/x.mp4"}}
                ),
                logging_obj=None,
            )

    def test_sync_download_returns_the_bytes_from_the_task_url(self, monkeypatch):
        from litellm.llms.minimax.videos import transformation

        client = Mock()
        client.get.return_value = Mock(content=b"mp4-bytes", raise_for_status=Mock())
        monkeypatch.setattr(litellm, "user_url_validation", False)
        monkeypatch.setattr(transformation, "_get_httpx_client", lambda *args, **kwargs: client)

        content = MinimaxVideoConfig().transform_video_content_response(
            raw_response=_query_response(
                {"id": "t1", "status": "succeeded", "content": {"url": "https://cdn.example.com/v.mp4"}}
            ),
            logging_obj=None,
        )

        assert content == b"mp4-bytes"
        assert client.get.call_args.args[0] == "https://cdn.example.com/v.mp4"

    @pytest.mark.asyncio
    async def test_async_download_returns_the_bytes_from_the_task_url(self, monkeypatch):
        from litellm.llms.minimax.videos import transformation

        response = Mock(content=b"mp4-bytes", raise_for_status=Mock())

        async def get(url, **kwargs):
            return response

        client = Mock()
        client.get = get
        monkeypatch.setattr(litellm, "user_url_validation", False)
        monkeypatch.setattr(transformation, "get_async_httpx_client", lambda **kwargs: client)

        content = await MinimaxVideoConfig().async_transform_video_content_response(
            raw_response=_query_response(
                {"id": "t1", "status": "succeeded", "content": {"url": "https://cdn.example.com/v.mp4"}}
            ),
            logging_obj=None,
        )

        assert content == b"mp4-bytes"

    def test_download_of_a_finished_task_without_a_url_is_a_client_error(self):
        with pytest.raises(MinimaxVideoError, match="no downloadable content") as raised:
            MinimaxVideoConfig().transform_video_content_response(
                raw_response=_query_response({"id": "t1", "status": "succeeded"}),
                logging_obj=None,
            )

        assert raised.value.status_code == 400

    @pytest.mark.asyncio
    async def test_downloading_a_running_task_is_a_client_error_not_a_server_error(self):
        """Regression: the caller-visible status used to be a synthesized 500, so the
        proxy retried the same poll twice and counted the caller's own early download
        against the model's error rate. A 404 is no better, since the router cools a
        deployment down on 404."""
        encoded = encode_video_id_with_provider("424010985738629", "minimax", "MiniMax-H3")

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"task": {"id": "424010985738629", "status": "running"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="still processing") as raised:
                await avideo_content(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert raised.value.status_code == 400

    @pytest.mark.asyncio
    async def test_unknown_task_id_is_a_client_error_not_a_retried_server_error(self):
        """MiniMax answers an id it does not know with HTTP 500, which the router
        retried and counted against the deployment."""
        encoded = encode_video_id_with_provider("123456789", "minimax", "MiniMax-H3")

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500,
                json={
                    "type": "error",
                    "error": {"type": "server_error", "message": "record not found (1000)", "http_code": "500"},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="record not found") as raised:
                await avideo_status(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert raised.value.status_code == 400

    @pytest.mark.asyncio
    async def test_status_returns_the_polled_id_when_minimax_omits_the_model(self):
        encoded = encode_video_id_with_provider("123456789", "minimax", "MiniMax-H3")

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"task": {"id": "123456789", "status": "failed", "error": {"code": "1026", "message": "x"}}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            video_obj = await avideo_status(video_id=encoded, api_key="sk-test", api_base=API_BASE, client=handler)

        assert video_obj.id == encoded

    @pytest.mark.asyncio
    async def test_a_variant_minimax_cannot_serve_is_a_client_error_instead_of_the_full_video(self):
        encoded = encode_video_id_with_provider("123456789", "minimax", "MiniMax-H3")
        sent: Final[list[httpx.Request]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"task": {"id": "123456789", "status": "succeeded"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="thumbnail") as raised:
                await avideo_content(
                    video_id=encoded, variant="thumbnail", api_key="sk-test", api_base=API_BASE, client=handler
                )

        assert raised.value.status_code == 400
        assert sent == []


class TestMinimaxVideoList:
    def test_request_maps_limit_and_extra_query(self):
        url, params = MinimaxVideoConfig().transform_video_list_request(
            api_base=API_BASE,
            litellm_params=GenericLiteLLMParams(),
            headers={},
            limit=4,
            extra_query={"filter.status": "succeeded", "page_num": 2},
        )

        assert url == f"{API_BASE}/v2/query/video_generation"
        assert params == {"page_size": "4", "filter.status": "succeeded", "page_num": 2}

    def test_after_cursor_is_rejected_instead_of_repeating_the_first_page(self):
        with pytest.raises(UnsupportedParamsError, match="page_num") as raised:
            MinimaxVideoConfig().transform_video_list_request(
                api_base=API_BASE,
                litellm_params=GenericLiteLLMParams(),
                headers={},
                after="video_abc",
            )

        assert raised.value.status_code == 400

    def test_ascending_order_is_rejected(self):
        with pytest.raises(UnsupportedParamsError, match="newest first") as raised:
            MinimaxVideoConfig().transform_video_list_request(
                api_base=API_BASE,
                litellm_params=GenericLiteLLMParams(),
                headers={},
                order="asc",
            )

        assert raised.value.status_code == 400

    def test_descending_order_is_what_minimax_already_returns(self):
        _, params = MinimaxVideoConfig().transform_video_list_request(
            api_base=API_BASE,
            litellm_params=GenericLiteLLMParams(),
            headers={},
            order="desc",
        )

        assert params == {}

    def test_response_adopts_openai_list_shape_with_encoded_ids(self):
        response = MinimaxVideoConfig().transform_video_list_response(
            raw_response=_json_response(
                {
                    "items": [
                        {"id": "424635601932571", "model": "MiniMax-H3", "status": "succeeded", "duration": 5},
                        {"id": "424635601932588", "model": "MiniMax-H3", "status": "running"},
                    ],
                    "total": 476,
                }
            ),
            logging_obj=None,
            custom_llm_provider="minimax",
        )

        assert response["object"] == "list"
        assert response["total"] == 476
        assert response["has_more"] is False, "MiniMax has no cursor, so an OpenAI client paging by after loops"
        assert [item["status"] for item in response["data"]] == ["completed", "in_progress"]
        first_decoded = decode_video_id_with_provider(response["first_id"])
        last_decoded = decode_video_id_with_provider(response["last_id"])
        assert first_decoded["video_id"] == "424635601932571"
        assert last_decoded["video_id"] == "424635601932588"
        assert first_decoded["custom_llm_provider"] == "minimax"

    def test_a_listed_task_without_a_model_carries_the_routed_group(self):
        """The caller polls the ids a list hands back, and the proxy resolves a poll by the model in the id, so a
        task MiniMax leaves `model` off would come back as an id that no longer resolves."""
        response = MinimaxVideoConfig().transform_video_list_response(
            raw_response=_json_response(
                {
                    "items": [
                        {"id": "424635601932571", "model": "MiniMax-H3", "status": "succeeded"},
                        {"id": "424635601932588", "status": "running"},
                    ],
                    "total": 2,
                }
            ),
            logging_obj=Mock(litellm_params={"litellm_metadata": {"model_group": "minimax-video"}}),
            custom_llm_provider="minimax",
        )

        with_model = decode_video_id_with_provider(response["data"][0]["id"])
        without_model = decode_video_id_with_provider(response["data"][1]["id"])
        assert with_model["model_id"] == "MiniMax-H3"
        assert without_model["model_id"] == "minimax-video"
        assert without_model["video_id"] == "424635601932588"


class TestMinimaxVideoRemix:
    @pytest.mark.asyncio
    async def test_remix_is_a_client_error_instead_of_a_retryable_500(self, monkeypatch: pytest.MonkeyPatch):
        """MiniMax regeneration only upscales to 2K and ignores any prompt, so
        remix is refused with a 400 the router does not retry."""
        monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
        encoded_video_id: Final = encode_video_id_with_provider("424010985738629", "minimax", "MiniMax-H3")

        with pytest.raises(litellm.BadRequestError, match="remix is not supported by MiniMax") as raised:
            await litellm.avideo_remix(
                video_id=encoded_video_id,
                prompt="a different ending",
                custom_llm_provider="minimax",
            )

        assert raised.value.status_code == 400

    def test_remix_response_is_rejected(self):
        with pytest.raises(UnsupportedParamsError, match="remix is not supported by MiniMax") as raised:
            MinimaxVideoConfig().transform_video_remix_response(
                raw_response=_json_response({}),
                logging_obj=None,
            )

        assert raised.value.status_code == 400


class TestMinimaxVideoDelete:
    def test_delete_request_and_cancelled_response(self):
        encoded_video_id = encode_video_id_with_provider("424010985738629", "minimax", "MiniMax-H3")
        url, data = MinimaxVideoConfig().transform_video_delete_request(
            video_id=encoded_video_id,
            api_base=API_BASE,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert url == f"{API_BASE}/v2/video_generation/424010985738629"
        assert data == {}

        video_obj = MinimaxVideoConfig().transform_video_delete_response(
            raw_response=_json_response({"task_id": "424010985738629", "action": "cancelled", "status": "cancelled"}),
            logging_obj=None,
        )
        assert video_obj.status == "cancelled"
        assert video_obj.id == "424010985738629"


class TestMinimaxVideoEnvironment:
    def test_explicit_api_key_wins_over_litellm_params(self):
        headers = MinimaxVideoConfig().validate_environment(
            headers={},
            model="MiniMax-H3",
            api_key="explicit-key",
            litellm_params=GenericLiteLLMParams(api_key="deployment-key"),
        )

        assert headers["Authorization"] == "Bearer explicit-key"
        assert headers["Content-Type"] == "application/json"

    def test_litellm_params_key_used_when_no_explicit_key(self):
        headers = MinimaxVideoConfig().validate_environment(
            headers={},
            model="MiniMax-H3",
            litellm_params=GenericLiteLLMParams(api_key="deployment-key"),
        )

        assert headers["Authorization"] == "Bearer deployment-key"

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
        monkeypatch.setattr("litellm.api_key", None)

        with pytest.raises(ValueError, match="MINIMAX_API_KEY"):
            MinimaxVideoConfig().validate_environment(
                headers={},
                model="MiniMax-H3",
                litellm_params=GenericLiteLLMParams(),
            )

    def test_env_var_api_key_used(self, monkeypatch):
        monkeypatch.setenv("MINIMAX_API_KEY", "env-key")
        monkeypatch.setattr("litellm.api_key", None)

        headers = MinimaxVideoConfig().validate_environment(
            headers={},
            model="MiniMax-H3",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers["Authorization"] == "Bearer env-key"

    def test_minimax_env_key_wins_over_the_global_litellm_key(self, monkeypatch):
        monkeypatch.setenv("MINIMAX_API_KEY", "env-key")
        monkeypatch.setattr("litellm.api_key", "global-key")

        headers = MinimaxVideoConfig().validate_environment(
            headers={},
            model="MiniMax-H3",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers["Authorization"] == "Bearer env-key"

    def test_global_litellm_key_is_the_last_fallback(self, monkeypatch):
        monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
        monkeypatch.setattr("litellm.api_key", "global-key")

        headers = MinimaxVideoConfig().validate_environment(
            headers={},
            model="MiniMax-H3",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers["Authorization"] == "Bearer global-key"


class TestMinimaxVideoEndToEndRequest:
    """
    Drive the real avideo_generation() entrypoint rather than the transform.

    map_openai_params runs first and only its output reaches
    transform_video_create_request, so a param the mapper drops never makes
    it into the body even though the transform alone handles it.
    """

    @staticmethod
    async def _wire_body(**kwargs) -> dict:
        sent: Final[list[httpx.Request]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"task_id": "t1"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            await avideo_generation(api_key="sk-test", api_base=API_BASE, client=handler, **kwargs)

        (request,) = sent
        return json.loads(request.content)

    @pytest.mark.asyncio
    async def test_input_reference_survives_param_mapping_into_the_body(self):
        """Regression: map_openai_params dropped input_reference, so an
        image-to-video call silently degraded to text-to-video."""
        body = await self._wire_body(
            model="minimax/MiniMax-H3",
            prompt="make it move",
            input_reference="https://cdn.example/first.png",
        )

        assert body["content"] == [
            {"type": "text", "text": "make it move"},
            {"type": "image_url", "image_url": {"url": "https://cdn.example/first.png"}, "role": "first_frame"},
        ]
        assert "input_reference" not in body
        assert "ratio" not in body

    @pytest.mark.asyncio
    async def test_file_input_reference_reaches_the_body_as_a_data_uri(self):
        body = await self._wire_body(
            model="minimax/MiniMax-H3",
            prompt="make it move",
            input_reference=io.BytesIO(PNG_BYTES),
        )

        image_item = body["content"][1]
        assert image_item["role"] == "first_frame"
        assert image_item["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"

    @pytest.mark.asyncio
    async def test_deployment_drop_settings_are_honored_and_never_sent(self):
        body = await self._wire_body(
            model="minimax/MiniMax-H3",
            prompt="p",
            ratio="1:1",
            aigc_watermark=True,
            drop_params=False,
            additional_drop_params=["aigc_watermark"],
        )

        assert body["ratio"] == "1:1"
        assert "aigc_watermark" not in body
        assert "drop_params" not in body
        assert "additional_drop_params" not in body

    @pytest.mark.asyncio
    async def test_a_dropped_field_is_not_sent_when_it_arrives_inside_parameters(self):
        body = await self._wire_body(
            model="minimax/MiniMax-H3",
            prompt="p",
            parameters={"aigc_watermark": True, "ratio": "1:1"},
            additional_drop_params=["aigc_watermark"],
        )

        assert body["ratio"] == "1:1"
        assert "aigc_watermark" not in body

    @pytest.mark.asyncio
    async def test_a_dropped_field_is_not_sent_when_it_arrives_in_extra_body(self):
        body = await self._wire_body(
            model="minimax/MiniMax-H3",
            prompt="p",
            extra_body={"aigc_watermark": True, "resolution": "2K", "ratio": "1:1"},
            additional_drop_params=["aigc_watermark", "resolution"],
        )

        assert body["ratio"] == "1:1"
        assert "aigc_watermark" not in body
        assert body["resolution"] == MINIMAX_VIDEO_DEFAULT_RESOLUTION

    @pytest.mark.asyncio
    async def test_a_param_minimax_cannot_honor_is_rejected_before_the_billed_call(self):
        """Regression: seed reached the mapper, never the body, and the video was
        still created and billed as if the caller had not asked for it."""
        sent: Final[list[httpx.Request]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"task_id": "t1"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="seed") as raised:
                await avideo_generation(
                    model="minimax/MiniMax-H3", prompt="p", seed=7, api_key="sk-test", api_base=API_BASE, client=handler
                )

        assert raised.value.status_code == 400
        assert sent == []


@pytest.mark.usefixtures("local_model_cost_map")
class TestMinimaxVideoPricing:
    @pytest.mark.parametrize(
        "model,resolutions",
        [("MiniMax-H3", ("768p", "2k")), ("MiniMax-H3-Max", ("480p", "768p"))],
    )
    def test_every_supported_tier_bills_its_own_rate(self, model, resolutions):
        """A tier with no rate of its own falls back to the base rate, so a 2K
        video would silently bill at the 768P price."""
        from litellm import get_model_info
        from litellm.cost.video.pricing import video_generation_cost

        info = get_model_info(model=model, custom_llm_provider="minimax")

        for resolution in resolutions:
            tier_rate = info[f"output_cost_per_second_{resolution}"]
            assert tier_rate > 0
            cost = video_generation_cost(
                model=model, duration_seconds=5.0, custom_llm_provider="minimax", video_resolution=resolution
            )
            assert cost == pytest.approx(tier_rate * 5.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resolution_kwargs",
        [{"resolution": "480P"}, {"parameters": {"resolution": "480P"}}, {"extra_body": {"resolution": "480p"}}],
    )
    async def test_a_resolution_without_a_price_is_rejected_before_the_billed_call(self, resolution_kwargs):
        sent: Final[list[httpx.Request]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"task_id": "t1"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            handler: Final = AsyncHTTPHandler()
            await handler.close()
            handler.client = http_client
            with pytest.raises(litellm.BadRequestError, match="480") as raised:
                await avideo_generation(
                    model="minimax/MiniMax-H3",
                    prompt="p",
                    api_key="sk-test",
                    api_base=API_BASE,
                    client=handler,
                    **resolution_kwargs,
                )

        assert raised.value.status_code == 400
        assert sent == []

    @pytest.mark.asyncio
    async def test_drop_params_sends_the_default_resolution_instead_of_one_without_a_price(self):
        body = await TestMinimaxVideoEndToEndRequest._wire_body(
            model="minimax/MiniMax-H3", prompt="p", resolution="480P", drop_params=True
        )

        assert body["resolution"] == MINIMAX_VIDEO_DEFAULT_RESOLUTION

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resolution_kwargs",
        [{"resolution": "480P"}, {"parameters": {"resolution": "480P"}}, {"extra_body": {"resolution": "480p"}}],
    )
    async def test_a_deployment_dropping_resolution_sends_the_default_instead_of_rejecting_one_without_a_price(
        self, resolution_kwargs
    ):
        body = await TestMinimaxVideoEndToEndRequest._wire_body(
            model="minimax/MiniMax-H3", prompt="p", additional_drop_params=["resolution"], **resolution_kwargs
        )

        assert body["resolution"] == MINIMAX_VIDEO_DEFAULT_RESOLUTION

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model,resolution", [("MiniMax-H3", "2K"), ("MiniMax-H3-Max", "480P")])
    async def test_a_priced_resolution_is_sent_as_asked(self, model, resolution):
        body = await TestMinimaxVideoEndToEndRequest._wire_body(
            model=f"minimax/{model}", prompt="p", resolution=resolution
        )

        assert body["resolution"] == resolution

    def test_higher_resolution_never_bills_less(self):
        from litellm import get_model_info

        h3 = get_model_info(model="MiniMax-H3", custom_llm_provider="minimax")
        h3_max = get_model_info(model="MiniMax-H3-Max", custom_llm_provider="minimax")

        assert h3["output_cost_per_second_2k"] > h3["output_cost_per_second_768p"]
        assert h3_max["output_cost_per_second_768p"] > h3_max["output_cost_per_second_480p"]


@pytest.mark.usefixtures("local_model_cost_map")
class TestMinimaxVideoInputBilling:
    @staticmethod
    def _create_cost(model: str, image_count: int, router_model_id: str | None = None) -> float:
        import litellm

        content = [{"type": "text", "text": "p"}] + [
            {"type": "image_url", "image_url": {"url": f"https://x/{i}.png"}, "role": "reference_image"}
            for i in range(image_count)
        ]
        video_obj = MinimaxVideoConfig().transform_video_create_response(
            model=model,
            raw_response=_json_response({"task_id": "t1"}),
            logging_obj=None,
            custom_llm_provider="minimax",
            request_data={"model": model, "content": content, "duration": 5, "resolution": "768P"},
        )
        return litellm.completion_cost(
            completion_response=video_obj,
            model=f"minimax/{model}",
            call_type="create_video",
            custom_llm_provider="minimax",
            custom_pricing=router_model_id is not None,
            router_model_id=router_model_id,
        )

    @pytest.mark.parametrize("model", ["MiniMax-H3", "MiniMax-H3-Max"])
    def test_custom_deployment_pricing_bills_images_like_the_cost_map(self, model, monkeypatch):
        """Regression: a deployment with its own prices billed only output seconds,
        dropping the per-image charge even when it set input_cost_per_image."""
        from litellm import get_model_info

        info = get_model_info(model=model, custom_llm_provider="minimax")
        deployment_id = f"deployment-{model}"
        monkeypatch.setitem(
            litellm.model_cost,
            deployment_id,
            {
                "litellm_provider": "minimax",
                "mode": "video_generation",
                "output_cost_per_second": info["output_cost_per_second_768p"],
                "input_cost_per_image": info["input_cost_per_image"],
            },
        )
        image_count = info["provider_specific_entry"]["minimax_free_input_images"] + 2

        custom_cost = self._create_cost(model, image_count, router_model_id=deployment_id)

        assert custom_cost == pytest.approx(self._create_cost(model, image_count))
        assert custom_cost > self._create_cost(model, 0, router_model_id=deployment_id)

    @pytest.mark.parametrize("model", ["MiniMax-H3", "MiniMax-H3-Max"])
    def test_a_deployment_pricing_only_seconds_bills_images_at_the_cost_map_rate(self, model, monkeypatch):
        from litellm import get_model_info

        info = get_model_info(model=model, custom_llm_provider="minimax")
        deployment_id = f"seconds-only-{model}"
        seconds_rate = info["output_cost_per_second_768p"] * 2
        monkeypatch.setitem(
            litellm.model_cost,
            deployment_id,
            {"litellm_provider": "minimax", "mode": "video_generation", "output_cost_per_second": seconds_rate},
        )
        extra_images = 2
        image_count = info["provider_specific_entry"]["minimax_free_input_images"] + extra_images

        custom_cost = self._create_cost(model, image_count, router_model_id=deployment_id)

        assert custom_cost == pytest.approx(seconds_rate * 5 + extra_images * info["input_cost_per_image"])

    @pytest.mark.parametrize("model", ["MiniMax-H3", "MiniMax-H3-Max"])
    def test_images_beyond_the_free_allowance_are_billed_per_image(self, model):
        """MiniMax charges for input images past a per-model free allowance;
        billing only output seconds under-recorded those requests."""
        from litellm import get_model_info

        info = get_model_info(model=model, custom_llm_provider="minimax")
        free_images = info["provider_specific_entry"]["minimax_free_input_images"]
        image_rate = info["input_cost_per_image"]
        output_only = self._create_cost(model, image_count=0)

        assert self._create_cost(model, image_count=free_images) == pytest.approx(output_only)
        assert self._create_cost(model, image_count=free_images + 3) == pytest.approx(output_only + 3 * image_rate)
        assert output_only == pytest.approx(info["output_cost_per_second_768p"] * 5)

    @pytest.mark.parametrize(
        "content",
        [
            [{"type": "video_url", "video_url": {"url": "https://x/ref.mp4"}, "role": "reference_video"}],
        ],
    )
    def test_reference_video_is_rejected_because_its_length_cannot_be_billed(self, content):
        """MiniMax bills reference-video seconds, which are only reported after
        the create call that litellm bills."""
        with pytest.raises(UnsupportedParamsError, match="Reference video") as raised:
            MinimaxVideoConfig().transform_video_create_request(
                model="MiniMax-H3",
                prompt="p",
                api_base=API_BASE,
                video_create_optional_request_params={"content": content},
                litellm_params=GenericLiteLLMParams(),
                headers={},
            )

        assert raised.value.status_code == 400


@pytest.mark.parametrize("role", ["first_frame", "last_frame", "reference_image"])
def test_openrouter_video_images_become_provider_content(role: str) -> None:
    params: Final = cast(VideoCreateOptionalRequestParams, {
        "duration": 8, "aspect_ratio": "9:16", "resolution": "768P",
        **(
            {"input_references": [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}]}
            if role == "reference_image"
            else {"frame_images": [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}, "frame_type": role}]}
        ),
    })
    config: Final = MinimaxVideoConfig()
    mapped: Final = config.map_openai_params(params, "MiniMax-H3", False)
    body, _, _ = config.transform_video_create_request(
        model="MiniMax-H3", prompt="a cat", api_base=API_BASE,
        video_create_optional_request_params=mapped, litellm_params=GenericLiteLLMParams(), headers={},
    )
    assert body["content"] == [
        {"type": "text", "text": "a cat"},
        {"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}, "role": role},
    ]
    assert (body["duration"], body["ratio"]) == (8, "9:16")
    assert not ({"frame_images", "input_references", "aspect_ratio"} & body.keys())


@pytest.mark.parametrize("other", [
    {"content": [{"type": "image_url", "image_url": {"url": "https://example.com/raw.png"}, "role": "reference_image"}]},
    {"input_references": [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}]},
    {"input_reference": "https://example.com/old.png"},
    {"frame_images": [
        {"type": "image_url", "image_url": {"url": "https://example.com/first.png"}, "frame_type": "first_frame"},
        {"type": "image_url", "image_url": {"url": "https://example.com/duplicate.png"}, "frame_type": "first_frame"},
    ]},
])
def test_openrouter_image_conflicts_raise_or_keep_first_frame(other: object) -> None:
    params: Final = cast(VideoCreateOptionalRequestParams, {
        "frame_images": [{"type": "image_url", "image_url": {"url": "https://example.com/first.png"}, "frame_type": "first_frame"}],
        **cast(Mapping[str, object], other),
    })
    config: Final = MinimaxVideoConfig()
    with pytest.raises(UnsupportedParamsError, match="drop_params"):
        config.map_openai_params(params, "MiniMax-H3", False)
    assert config.map_openai_params(params, "MiniMax-H3", True) == {
        "content": [{"type": "image_url", "image_url": {"url": "https://example.com/first.png"}, "role": "first_frame"}],
    }


@pytest.mark.parametrize("params", [{"seed": 0}, {"generate_audio": False}])
def test_openrouter_unsupported_audio_and_seed_raise_or_drop(params: VideoCreateOptionalRequestParams) -> None:
    config: Final = MinimaxVideoConfig()
    with pytest.raises(UnsupportedParamsError, match="does not support"):
        config.map_openai_params(params, "MiniMax-H3", False)
    assert config.map_openai_params(params, "MiniMax-H3", True) == {}


def test_openrouter_duration_conflict_raises_or_prefers_duration() -> None:
    config: Final = MinimaxVideoConfig()
    with pytest.raises(UnsupportedParamsError, match="duration and seconds"):
        config.map_openai_params({"duration": 8, "seconds": "5"}, "MiniMax-H3", False)
    assert config.map_openai_params({"duration": 8, "seconds": "5"}, "MiniMax-H3", True) == {"duration": 8}
    assert config.map_openai_params({"duration": 8, "seconds": "8"}, "MiniMax-H3", False) == {"duration": 8}


@pytest.mark.parametrize("images", [[], [{"type": "image_url", "image_url": {}}]])
def test_openrouter_empty_and_invalid_frames(images: object) -> None:
    params: Final = cast(VideoCreateOptionalRequestParams, {"frame_images": images})
    config: Final = MinimaxVideoConfig()
    if images:
        with pytest.raises(UnsupportedParamsError, match="Invalid video image"):
            config.map_openai_params(params, "MiniMax-H3", False)
        assert config.map_openai_params(params, "MiniMax-H3", True) == {}
    else:
        assert config.map_openai_params(params, "MiniMax-H3", False) == {"content": []}

@pytest.mark.parametrize("references", [[], [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}]])
def test_plural_and_singular_reference_conflict_raises_or_prefers_plural(references: object) -> None:
    config: Final = MinimaxVideoConfig()
    params: Final = cast(VideoCreateOptionalRequestParams, {
        "input_references": references, "input_reference": "https://example.com/first.png",
    })
    with pytest.raises(UnsupportedParamsError, match="input_references cannot be combined"):
        config.map_openai_params(params, "MiniMax-H3", False)
    assert config.map_openai_params(params, "MiniMax-H3", True) == {
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}, "role": "reference_image"}
        ] if references else [],
    }


def test_dropping_seconds_does_not_parse_the_discarded_value() -> None:
    assert MinimaxVideoConfig().map_openai_params({"duration": 8, "seconds": "abc"}, "MiniMax-H3", True) == {"duration": 8}


@pytest.mark.parametrize("drop_params", [False, True])
def test_aspect_ratio_preserves_native_ratio_precedence_over_size(drop_params: bool) -> None:
    config: Final = MinimaxVideoConfig()
    assert config.map_openai_params(
        {"size": "1280x720", "aspect_ratio": "9:16"}, "MiniMax-H3", drop_params,
    ) == {"ratio": "9:16"}
    assert config.map_openai_params(
        cast(VideoCreateOptionalRequestParams, {"size": "1280x720", "ratio": "9:16"}), "MiniMax-H3", drop_params,
    ) == {"ratio": "9:16"}


_CANARY: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize(
    "body",
    [f'{{"task_id": "{_CANARY}'.encode(), f'{{"task_id": ["{_CANARY}"]}}'.encode()],
    ids=["truncated_json", "task_id_not_a_string"],
)
def test_create_response_keeps_an_unparseable_reply_out_of_the_error(body: bytes) -> None:
    reply: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", f"{API_BASE}/v1/video_generation"),
    )

    with pytest.raises(MinimaxVideoError) as exc_info:
        MinimaxVideoConfig().transform_video_create_response(
            model="MiniMax-H3",
            raw_response=reply,
            logging_obj=None,
            custom_llm_provider="minimax",
            request_data={},
        )

    assert exc_info.value.status_code == 502
    assert "200 response could not be parsed" in str(exc_info.value)
    assert _CANARY not in str(exc_info.value)
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
