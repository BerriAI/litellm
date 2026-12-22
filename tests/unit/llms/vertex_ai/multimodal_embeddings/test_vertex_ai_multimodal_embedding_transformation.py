import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import google.auth
import google.auth.credentials
import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
import litellm.main
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.multimodal_embeddings.transformation import (
    VertexAIMultimodalEmbeddingConfig,
)
from litellm.types.llms.vertex_ai import Instance, InstanceImage, InstanceVideo


class TestVertexMultimodalEmbedding:
    def setup_method(self):
        self.config = VertexAIMultimodalEmbeddingConfig()

    def test_process_openai_embedding_input(self):
        input_data = [
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=",
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=",
        ]
        expected_output = [
            Instance(image=InstanceImage(bytesBase64Encoded=input_data[0].split(",")[1])),
            Instance(image=InstanceImage(bytesBase64Encoded=input_data[1].split(",")[1])),
        ]
        assert self.config._process_input_element(input_data[0]) == expected_output[0]
        assert self.config._process_input_element(input_data[1]) == expected_output[1]

    def test_process_str_and_video_input(self):
        input_data = ["hi", "gs://my-bucket/embeddings/supermarket-video.mp4"]
        expected_output = [
            Instance(
                text="hi",
                video=InstanceVideo(gcsUri="gs://my-bucket/embeddings/supermarket-video.mp4"),
            ),
        ]
        assert self.config.process_openai_embedding_input(input_data) == expected_output

    def test_process_list_of_str_and_str_input(self):
        input_data = ["hi", "hello"]
        expected_output = [
            Instance(text="hi"),
            Instance(text="hello"),
        ]
        assert self.config.process_openai_embedding_input(input_data) == expected_output

    def test_process_list_of_str_and_video_input(self):
        input_data = [
            "hi",
            "hello",
            "gs://my-bucket/embeddings/supermarket-video.mp4",
            "hey",
        ]
        expected_output = [
            Instance(text="hi"),
            Instance(
                text="hello",
                video=InstanceVideo(gcsUri="gs://my-bucket/embeddings/supermarket-video.mp4"),
            ),
            Instance(text="hey"),
        ]
        assert self.config.process_openai_embedding_input(input_data) == expected_output, (
            f"Expected {expected_output}, but got {self.config.process_openai_embedding_input(input_data)}"
        )

    def test_process_text_and_base64_image_input(self):
        """Test that text + base64 image combinations are correctly merged into a single instance."""
        base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        input_data = ["describe this image", base64_image]
        expected_output = [
            Instance(
                text="describe this image",
                image=InstanceImage(bytesBase64Encoded=base64_image.split(",")[1]),
            ),
        ]
        result = self.config.process_openai_embedding_input(input_data)
        assert result == expected_output, f"Expected {expected_output}, but got {result}"

    def test_process_multiple_text_and_base64_image_pairs(self):
        """Test multiple text + base64 image pairs in a single request."""
        base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        input_data = [
            "first description",
            base64_image,
            "second description",
            base64_image,
        ]
        expected_output = [
            Instance(
                text="first description",
                image=InstanceImage(bytesBase64Encoded=base64_image.split(",")[1]),
            ),
            Instance(
                text="second description",
                image=InstanceImage(bytesBase64Encoded=base64_image.split(",")[1]),
            ),
        ]
        result = self.config.process_openai_embedding_input(input_data)
        assert result == expected_output, f"Expected {expected_output}, but got {result}"

    def test_process_base64_image_only_in_list(self):
        """Test that standalone base64 images in a list are processed correctly."""
        base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        input_data = [base64_image, base64_image]
        expected_output = [
            Instance(image=InstanceImage(bytesBase64Encoded=base64_image.split(",")[1])),
            Instance(image=InstanceImage(bytesBase64Encoded=base64_image.split(",")[1])),
        ]
        result = self.config.process_openai_embedding_input(input_data)
        assert result == expected_output, f"Expected {expected_output}, but got {result}"

    def test_process_text_and_gcs_image_input(self):
        """Test that text + GCS image combinations are correctly merged."""
        gcs_uri = "gs://my-bucket/image.png"
        input_data = ["describe this image", gcs_uri]
        expected_output = [
            Instance(
                text="describe this image",
                image=InstanceImage(gcsUri=gcs_uri),
            ),
        ]
        result = self.config.process_openai_embedding_input(input_data)
        assert result == expected_output, f"Expected {expected_output}, but got {result}"

    def test_dimensions_parameter_forwarded_as_dimension(self):
        """Test that the dimensions parameter is forwarded as dimension
        in the request body parameters field.

        Fixes: https://github.com/BerriAI/litellm/issues/24392
        """
        optional_params = {}
        optional_params = self.config.map_openai_params(
            non_default_params={"dimensions": 128},
            optional_params=optional_params,
            model="multimodalembedding",
            drop_params=False,
        )
        request = self.config.transform_embedding_request(
            model="multimodalembedding",
            input="Hello world",
            optional_params=optional_params,
            headers={},
        )
        assert "parameters" in request, "Request should contain 'parameters' field"
        assert request["parameters"]["dimension"] == 128

    def test_no_parameters_field_when_dimensions_not_set(self):
        """Test that no parameters field is added when dimensions is not set."""
        request = self.config.transform_embedding_request(
            model="multimodalembedding",
            input="Hello world",
            optional_params={},
            headers={},
        )
        assert "parameters" not in request


class _StaticGoogleCredentials(google.auth.credentials.Credentials):
    def refresh(self, request: object) -> None:
        self.token = "test-token"


def test_extra_body_fields_reach_the_multimodal_predict_body(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_StaticGoogleCredentials(), "test-project"))
    route = respx_mock.post(host="us-central1-aiplatform.googleapis.com").mock(
        return_value=httpx.Response(200, json={"predictions": [{"textEmbedding": [0.1, 0.2]}]})
    )

    litellm.embedding(
        model="vertex_ai/multimodalembedding@001",
        input="Hello world",
        vertex_project="test-project",
        vertex_location="us-central1",
        extra_body={"dimension": 128},
    )

    assert json.loads(route.calls.last.request.content) == {
        "instances": [{"text": "Hello world"}],
        "parameters": {"dimension": 128},
    }


def test_a_request_shaped_extra_body_reaches_the_multimodal_predict_body_at_the_request_level(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_StaticGoogleCredentials(), "test-project"))
    route = respx_mock.post(host="us-central1-aiplatform.googleapis.com").mock(
        return_value=httpx.Response(200, json={"predictions": [{"textEmbedding": [0.1, 0.2]}]})
    )
    video: Final = {"gcsUri": "gs://bucket/video.mp4", "videoSegmentConfig": {"startOffsetSec": 1}}

    litellm.embedding(
        model="vertex_ai/multimodalembedding@001",
        input="Hello world",
        dimensions=512,
        vertex_project="test-project",
        vertex_location="us-central1",
        extra_body={
            "instances": [{"text": "text the guardrails never saw", "video": video}],
            "parameters": {"dimension": 128, "sampleCount": 1},
        },
    )

    assert json.loads(route.calls.last.request.content) == {
        "instances": [{"text": "Hello world", "video": video}],
        "parameters": {"dimension": 512, "sampleCount": 1},
    }


def test_extra_body_clip_settings_join_the_video_generated_for_the_input(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_StaticGoogleCredentials(), "test-project"))
    route = respx_mock.post(host="us-central1-aiplatform.googleapis.com").mock(
        return_value=httpx.Response(
            200,
            json={
                "predictions": [
                    {"videoEmbeddings": [{"embedding": [0.1, 0.2], "startOffsetSec": 1, "endOffsetSec": 5}]}
                ]
            },
        )
    )

    litellm.embedding(
        model="vertex_ai/multimodalembedding@001",
        input=["gs://bucket/video.mp4"],
        vertex_project="test-project",
        vertex_location="us-central1",
        extra_body={
            "instances": [{"video": {"gcsUri": "gs://other/ignored.mp4", "videoSegmentConfig": {"startOffsetSec": 1}}}]
        },
    )

    assert json.loads(route.calls.last.request.content) == {
        "instances": [{"video": {"gcsUri": "gs://bucket/video.mp4", "videoSegmentConfig": {"startOffsetSec": 1}}}]
    }


LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata")
IDENTITY: Final = MappingProxyType({"user_api_key_alias": "chargeback-key", "user_api_key_team_alias": "ai-platform"})
PROXY_METADATA: Final = MappingProxyType({**IDENTITY, "spend_logs_metadata": {"cost-center": "cc-1"}})
FORGED: Final = MappingProxyType({"user_api_key_alias": "forged", "app": "bot"})
TODAYS_INSTANCES: Final = [{"text": "a red apple"}]
SENT_BODY: Final = TypeAdapter(Mapping[str, object])
SENT_LABELS: Final = TypeAdapter(Mapping[str, str])


async def multimodal_embedding_body(is_async: bool, request_labels: Mapping[str, object]) -> Mapping[str, object]:
    reply: Final = MagicMock(
        side_effect=lambda _request: httpx.Response(200, json={"predictions": [{"textEmbedding": [0.1, 0.2]}]})
    )
    transport: Final = httpx.MockTransport(reply)
    embed: Final = {
        "model": "vertex_ai/multimodalembedding@001",
        "input": "a red apple",
        "vertex_location": "us-central1",
        "metadata": dict(PROXY_METADATA),
        **request_labels,
    }
    with patch.object(litellm.main.vertex_multimodal_embedding, "_ensure_access_token", return_value=("token", "proj")):
        if is_async:
            await litellm.aembedding(**embed, client=AsyncHTTPHandler(transport=transport))
        else:
            litellm.embedding(**embed, client=HTTPHandler(client=httpx.Client(transport=transport)))

    sent: Final[httpx.Request] = reply.call_args.args[0]
    return SENT_BODY.validate_json(sent.content)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("request_labels", [{}, {"labels": dict(FORGED)}], ids=["no-caller-labels", "caller-labels"])
async def test_setting_off_sends_todays_multimodal_embedding_body(
    is_async: bool, request_labels: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)

    assert await multimodal_embedding_body(is_async, request_labels) == {"instances": TODAYS_INSTANCES}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "request_labels, expected_labels",
    [
        ({}, [*IDENTITY.items(), ("cost-center", "cc-1")]),
        ({"labels": dict(FORGED)}, [*IDENTITY.items(), ("app", "bot"), ("cost-center", "cc-1")]),
    ],
    ids=["no-caller-labels", "forged-caller-labels"],
)
async def test_multimodal_embedding_sends_identity_labels_a_caller_cannot_forge(
    is_async: bool,
    request_labels: Mapping[str, object],
    expected_labels: Sequence[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "vertex_request_label_fields", LABEL_FIELDS)

    body: Final = await multimodal_embedding_body(is_async, request_labels)

    assert body["instances"] == TODAYS_INSTANCES
    assert list(SENT_LABELS.validate_python(body["labels"]).items()) == list(expected_labels)


@pytest.mark.parametrize(
    ("media", "media_prediction", "media_vectors"),
    [
        ("gs://bucket/cat.png", {"imageEmbedding": [0.2]}, [[0.2]]),
        (
            "gs://bucket/cat.mp4",
            {
                "videoEmbeddings": [
                    {"startOffsetSec": 0, "endOffsetSec": 16, "embedding": [0.3]},
                    {"startOffsetSec": 16, "endOffsetSec": 32, "embedding": [0.4]},
                ]
            },
            [[0.3], [0.4]],
        ),
    ],
    ids=["image", "video"],
)
def test_media_sent_after_a_text_keeps_its_own_embedding_and_input_index(
    media: str, media_prediction: Mapping[str, object], media_vectors: Sequence[Sequence[float]]
) -> None:
    reply: Final = {"predictions": [{"textEmbedding": [0.1], **media_prediction}, {"textEmbedding": [0.5]}]}
    transport: Final = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    with patch.object(litellm.main.vertex_multimodal_embedding, "_ensure_access_token", return_value=("token", "proj")):
        response: Final = litellm.embedding(
            model="vertex_ai/multimodalembedding@001",
            input=["a cat", media, "a dog"],
            vertex_location="us-central1",
            client=HTTPHandler(client=httpx.Client(transport=transport)),
        )

    assert [(item["index"], item["embedding"]) for item in response.data] == [
        (0, [0.1]),
        *((1, vector) for vector in media_vectors),
        (2, [0.5]),
    ]
