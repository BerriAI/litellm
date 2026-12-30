import json
import uuid
from typing import Final

from integration._support.client import Gateway, object_value
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_API_KEY: Final = "synthetic-decisions-key"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_GROUP_INFO_RESPONSE: Final = TypeAdapter(dict[str, list[dict[str, JsonValue]]])
_TINY_PNG_DATA_URL: Final = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
)
_TINY_AUDIO_DATA_URL: Final = "data:audio/wav;base64,UklGRiQAAABXQVZF"
_TINY_VIDEO_DATA_URL: Final = "data:video/mp4;base64,AAAAIGZ0eXBpc29t"


def _reply(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    questions: Final = object_value(body["questions"])
    answer_map: Final[dict[str, JsonValue]] = {name: {"type": "noul", "noul": 0.85} for name in questions}
    payload: Final[dict[str, JsonValue]] = {
        "model": str(body.get("model", "clef-omni")),
        "answers": answer_map,
        "usage": {"input_tokens": 18, "output_tokens": 2},
    }
    return Reply(body=json.dumps(payload).encode())


def _group_by_name(gateway: Gateway, name: str) -> dict[str, JsonValue]:
    response: Final = gateway.request("GET", f"/model_group/info?model_group={name}")
    assert response.status_code == 200, response.text
    rows: Final = _GROUP_INFO_RESPONSE.validate_json(response.text)["data"]
    matched: Final = [row for row in rows if row.get("model_group") == name]
    assert len(matched) == 1, f"expected one /model_group/info row for {name}, got {rows}"
    return matched[0]


def test_model_group_info_exposes_audio_and_video_input_flags(gateway: Gateway) -> None:
    unlisted: Final = f"openrouter/example/omni-{uuid.uuid4().hex[:10]}"
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        clef: Final = scenario.model(
            model="cloudflare/clef-omni",
            api_base=wire.url,
            api_key=_API_KEY,
        )
        flagged: Final = scenario.model(
            model=unlisted,
            api_base=wire.url,
            api_key=_API_KEY,
            model_info={"mode": "evaluation", "supports_audio_input": True, "supports_video_input": True},
        )
        text_only: Final = scenario.model(
            model="typesafe/jev-latest",
            api_base=wire.url,
            api_key=_API_KEY,
        )

        clef_info: Final = _group_by_name(gateway, clef)
        assert clef_info["providers"] == ["cloudflare"], clef_info
        assert clef_info.get("supports_audio_input") is True, clef_info
        assert clef_info.get("supports_video_input") is True, clef_info

        flagged_info: Final = _group_by_name(gateway, flagged)
        assert flagged_info.get("supports_audio_input") is True, flagged_info
        assert flagged_info.get("supports_video_input") is True, flagged_info

        text_info: Final = _group_by_name(gateway, text_only)
        assert text_info.get("supports_audio_input") is False, text_info
        assert text_info.get("supports_video_input") is False, text_info


def test_playground_media_payload_shapes_reach_upstream_and_enforce_limits(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        clef: Final = scenario.model(
            model="cloudflare/clef-omni",
            api_base=wire.url,
            api_key=_API_KEY,
        )

        decisions_response: Final = gateway.request(
            "POST",
            "/v1/decisions",
            {
                "model": clef,
                "input": [
                    {
                        "role": "user",
                        "type": "message",
                        "content": [
                            {"type": "input_text", "text": "Inspect the attached image."},
                            {"type": "input_image", "image_url": _TINY_PNG_DATA_URL},
                        ],
                    }
                ],
                "questions": [
                    {"type": "predicate", "name": "has_defect", "instructions": "Does the image show a defect?"}
                ],
                "num_retries": 0,
            },
        )
        assert decisions_response.status_code == 200, decisions_response.text
        (decisions_wire,) = wire.drain()
        decisions_sent: Final = _JSON_OBJECT.validate_json(decisions_wire.body)
        assert decisions_sent.get("images") == [_TINY_PNG_DATA_URL], decisions_sent

        systemone_response: Final = gateway.request(
            "POST",
            "/v1/systemone",
            {
                "model": clef,
                "state": "Inspect all attachments.",
                "images": [_TINY_PNG_DATA_URL],
                "audio": [_TINY_AUDIO_DATA_URL],
                "videos": [_TINY_VIDEO_DATA_URL],
                "questions": {
                    "has_defect": {"type": "noul", "instructions": "Does the clip show a defect?"},
                },
                "num_retries": 0,
            },
        )
        assert systemone_response.status_code == 200, systemone_response.text
        (systemone_wire,) = wire.drain()
        systemone_sent: Final = _JSON_OBJECT.validate_json(systemone_wire.body)
        assert systemone_sent.get("images") == [_TINY_PNG_DATA_URL], systemone_sent
        assert systemone_sent.get("audio") == [_TINY_AUDIO_DATA_URL], systemone_sent
        assert systemone_sent.get("videos") == [_TINY_VIDEO_DATA_URL], systemone_sent

        five_images: Final[list[JsonValue]] = [_TINY_PNG_DATA_URL] * 5
        too_many_images_body: Final[dict[str, JsonValue]] = {
            "model": clef,
            "state": "Too many images.",
            "images": five_images,
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
            "num_retries": 0,
        }
        too_many_images: Final = gateway.request("POST", "/v1/systemone", too_many_images_body)
        assert too_many_images.status_code == 400, too_many_images.text
        assert "at most 4 images" in too_many_images.text, too_many_images.text

        five_audio: Final[list[JsonValue]] = [_TINY_AUDIO_DATA_URL] * 5
        too_many_audio_body: Final[dict[str, JsonValue]] = {
            "model": clef,
            "state": "Too many audio clips.",
            "audio": five_audio,
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
            "num_retries": 0,
        }
        too_many_audio: Final = gateway.request("POST", "/v1/systemone", too_many_audio_body)
        assert too_many_audio.status_code == 400, too_many_audio.text

        three_videos: Final[list[JsonValue]] = [_TINY_VIDEO_DATA_URL] * 3
        too_many_videos_body: Final[dict[str, JsonValue]] = {
            "model": clef,
            "state": "Too many video clips.",
            "videos": three_videos,
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
            "num_retries": 0,
        }
        too_many_videos: Final = gateway.request("POST", "/v1/systemone", too_many_videos_body)
        assert too_many_videos.status_code == 400, too_many_videos.text
