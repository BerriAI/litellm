import io
from typing import Final

import pytest

from litellm.exceptions import UnsupportedParamsError

from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.utils import encode_character_id_with_provider


def test_video_content_request_encodes_video_id_path_segment():
    config = OpenAIVideoConfig()

    url, params = config.transform_video_content_request(
        video_id="../../responses?x=1#frag",
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert (
        url
        == "https://api.openai.com/v1/videos/..%2F..%2Fresponses%3Fx%3D1%23frag/content"
    )
    assert params == {}


def test_video_content_request_encodes_variant_query_param():
    """``variant`` is user-controlled and was previously interpolated raw
    into the query string.  A value like ``thumbnail&extra=1`` would
    inject additional query parameters into the upstream request."""
    config = OpenAIVideoConfig()

    url, _ = config.transform_video_content_request(
        video_id="vid_123",
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
        variant="thumbnail&extra=1",
    )

    # ``&`` and ``=`` must be percent-encoded so they cannot terminate
    # the ``variant`` value or open a new query parameter.
    assert "?variant=thumbnail%26extra%3D1" in url
    # Sanity: the legitimate "thumbnail" value still round-trips cleanly.
    url2, _ = config.transform_video_content_request(
        video_id="vid_123",
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
        variant="thumbnail",
    )
    assert url2.endswith("?variant=thumbnail")


def test_wrapped_character_id_is_decoded_then_encoded_as_path_segment():
    config = OpenAIVideoConfig()
    character_id = encode_character_id_with_provider(
        "../../characters?x=1#frag",
        provider="openai",
        model_id="sora",
    )

    url, params = config.transform_video_get_character_request(
        character_id=character_id,
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert (
        url
        == "https://api.openai.com/v1/videos/characters/..%2F..%2Fcharacters%3Fx%3D1%23frag"
    )
    assert params == {}


def test_video_edit_request_forwards_uploaded_file_as_multipart():
    """An uploaded source video must leave as a multipart ``video`` file part,
    not be dropped in favor of a JSON id reference."""
    config = OpenAIVideoConfig()
    source = io.BytesIO(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isomBODY")
    source.name = "clip.mp4"

    url, data, files = config.transform_video_edit_request(
        prompt="make it nighttime",
        video_id="",
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
        video_file=source,
    )

    assert url == "https://api.openai.com/v1/videos/edits"
    assert data == {"prompt": "make it nighttime"}
    assert files is not None
    field_names = [field for field, _ in files]
    assert field_names == ["video"]
    _, (filename, content, content_type) = files[0]
    assert filename == "clip.mp4"
    assert content is source
    assert content_type == "video/mp4"


def test_video_edit_request_without_file_sends_json_id_reference():
    """The id-reference path must stay JSON (files is None) so existing
    remix/edit-by-id callers keep working."""
    config = OpenAIVideoConfig()

    url, data, files = config.transform_video_edit_request(
        prompt="brighter",
        video_id="video_abc123",
        api_base="https://api.openai.com/v1/videos",
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert url == "https://api.openai.com/v1/videos/edits"
    assert data == {"prompt": "brighter", "video": {"id": "video_abc123"}}
    assert files is None


@pytest.mark.parametrize("drop_params", [False, True])
def test_scalar_provider_parameters_are_preserved(drop_params: bool) -> None:
    params: Final = {"seed": 0, "duration": 6, "aspect_ratio": "1:1", "generate_audio": False}
    assert OpenAIVideoConfig().map_openai_params(params, "sora-2", drop_params) == params


@pytest.mark.parametrize("field", ["frame_images", "input_references"])
def test_first_class_video_fields_are_rejected_or_dropped(field: str) -> None:
    config: Final = OpenAIVideoConfig()
    with pytest.raises(UnsupportedParamsError, match=field):
        config.map_openai_params({field: 1}, "video-model", False)
    assert config.map_openai_params({field: 1}, "video-model", True) == config.map_openai_params({}, "video-model", True)


@pytest.mark.parametrize(
    "input_reference",
    ["https://example.com/cat.png", {"image_url": "https://example.com/cat.png"}],
    ids=["url_string", "image_url_object"],
)
def test_video_create_request_forwards_a_url_input_reference_as_a_field_not_a_file_upload(
    input_reference: object,
) -> None:
    data, files, _ = OpenAIVideoConfig().transform_video_create_request(
        model="sora-2",
        prompt="a cat",
        api_base="https://api.openai.com/v1/videos",
        video_create_optional_request_params={"input_reference": input_reference},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert data == {"model": "sora-2", "prompt": "a cat", "input_reference": input_reference}
    assert list(files) == [], "a URL reference must not be uploaded as image bytes"


def test_video_create_request_uploads_input_reference_bytes_as_a_file() -> None:
    image: Final = b"\x89PNG\r\n\x1a\n"

    data, files, _ = OpenAIVideoConfig().transform_video_create_request(
        model="sora-2",
        prompt="a cat",
        api_base="https://api.openai.com/v1/videos",
        video_create_optional_request_params={"input_reference": image},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert data == {"model": "sora-2", "prompt": "a cat"}
    assert list(files) == [("input_reference", ("input_reference.png", image, "image/png"))]
