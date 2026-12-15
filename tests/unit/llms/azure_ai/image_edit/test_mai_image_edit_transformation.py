import io
import re
import traceback
from collections.abc import Mapping
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock
from urllib.parse import parse_qs

import httpx
import pytest

import litellm
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.azure_ai.image_edit import (
    AzureFoundryMAIImageEditConfig,
    get_azure_ai_image_edit_config,
)
from litellm.llms.azure_ai.image_generation.mai_transformation import (
    AzureFoundryMAIImageGenerationConfig,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openai.common_utils import OpenAIError


class TestAzureMAIImageEdit:
    def test_get_mai_image_edit_url(self):
        url = AzureFoundryMAIImageGenerationConfig.get_mai_image_edit_url(
            api_base="https://my-resource.services.ai.azure.com",
            api_version="preview",
        )
        assert url == "https://my-resource.services.ai.azure.com/mai/v1/images/edits?api-version=preview"

    def test_get_mai_image_edit_url_rewrites_generation_url(self):
        url = AzureFoundryMAIImageGenerationConfig.get_mai_image_edit_url(
            api_base=("https://my-resource.services.ai.azure.com/mai/v1/images/generations?api-version=preview"),
            api_version="preview",
        )
        assert url == "https://my-resource.services.ai.azure.com/mai/v1/images/edits?api-version=preview"

    def test_get_mai_image_edit_url_appends_edits_to_mai_root(self):
        url = AzureFoundryMAIImageGenerationConfig.get_mai_image_edit_url(
            api_base="https://my-resource.services.ai.azure.com/mai/v1",
            api_version="preview",
        )
        assert url == "https://my-resource.services.ai.azure.com/mai/v1/images/edits?api-version=preview"

    def test_get_azure_ai_image_edit_config_returns_mai(self):
        config = get_azure_ai_image_edit_config("MAI-Image-2.5")
        assert isinstance(config, AzureFoundryMAIImageEditConfig)

    def test_validate_environment_uses_api_key_header(self):
        config = AzureFoundryMAIImageEditConfig()
        headers: dict = {}
        config.validate_environment(headers, "MAI-Image-2.5", api_key="test-key")
        assert headers["api-key"] == "test-key"
        assert "Api-Key" not in headers

    def test_get_complete_url(self):
        config = AzureFoundryMAIImageEditConfig()
        url = config.get_complete_url(
            model="MAI-Image-2.5",
            api_base="https://my-resource.services.ai.azure.com",
            litellm_params={"api_version": "preview"},
        )
        assert "/mai/v1/images/edits" in url
        assert "api-version=preview" in url

    def test_get_optional_params_image_edit_size_raises_400(self, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        with pytest.raises(litellm.UnsupportedParamsError, match="size") as exc_info:
            ImageEditRequestUtils.get_optional_params_image_edit(
                model="MAI-Image-2.5",
                image_edit_provider_config=AzureFoundryMAIImageEditConfig(),
                image_edit_optional_params={"size": "1024x1024", "n": 1},
            )
        assert exc_info.value.status_code == 400

    def test_get_optional_params_image_edit_size_dropped_with_drop_params(self, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        optional_params = ImageEditRequestUtils.get_optional_params_image_edit(
            model="MAI-Image-2.5",
            image_edit_provider_config=AzureFoundryMAIImageEditConfig(),
            image_edit_optional_params={"size": "1024x1024", "n": 1},
            drop_params=True,
        )
        assert optional_params == {}

    def test_get_optional_params_image_edit_without_size_forwards_nothing_extra(self, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        optional_params = ImageEditRequestUtils.get_optional_params_image_edit(
            model="MAI-Image-2.5",
            image_edit_provider_config=AzureFoundryMAIImageEditConfig(),
            image_edit_optional_params={},
        )
        assert optional_params == {}

    def test_image_edit_size_surfaces_as_400(self, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.image_edit(
                model="azure_ai/MAI-Image-2.5",
                image=io.BytesIO(b"fake-image-bytes"),
                prompt="Turn this into a studio product shot",
                size="1024x1024",
                api_key="test-key",
                api_base="https://my-resource.services.ai.azure.com",
            )
        assert exc_info.value.status_code == 400

    def test_image_edit_with_image_references_posts_a_form_not_json(self):
        """regression: the MAI edit route reads form fields, so image references must not switch it to a JSON body."""
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json={"created": 1712697600, "data": [{"b64_json": "aW1n"}]})

        litellm.image_edit(
            model="azure_ai/MAI-Image-2.5",
            image=None,
            images=[{"image_url": "https://images.example/tree.png"}],
            prompt="Turn this into a studio product shot",
            api_key="test-key",
            api_base="https://my-resource.services.ai.azure.com",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler))),
        )

        assert len(captured) == 1
        assert captured[0].headers["content-type"].startswith("application/x-www-form-urlencoded")
        assert parse_qs(captured[0].content.decode()) == {
            "model": ["MAI-Image-2.5"],
            "images[][image_url]": ["https://images.example/tree.png"],
            "prompt": ["Turn this into a studio product shot"],
        }

    @pytest.mark.parametrize(
        ("count_params", "drop_params"),
        [({}, False), ({"n": 1}, False), ({"n": "1"}, False), ({"n": 2}, True)],
    )
    def test_image_edit_never_sends_a_count_field(
        self, count_params: Mapping[str, int | str], drop_params: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """regression (#55896): the MAI edit route rejects any `n` form field, and already returns one image without it."""
        monkeypatch.setattr(litellm, "drop_params", False)
        upstream: Final = MagicMock(
            return_value=httpx.Response(200, json={"created": 1712697600, "data": [{"b64_json": "aW1n"}]})
        )

        response: Final = litellm.image_edit(
            model="azure_ai/MAI-Image-2.5",
            image=io.BytesIO(b"fake-image-bytes"),
            prompt="Turn this into a studio product shot",
            api_key="test-key",
            api_base="https://my-resource.services.ai.azure.com",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
            drop_params=drop_params,
            **count_params,
        )

        assert len(response.data) == 1
        upstream.assert_called_once()
        request: Final[httpx.Request] = upstream.call_args.args[0]
        assert request.headers["content-type"].startswith("multipart/form-data")
        form_field_names: Final = re.findall(rb'Content-Disposition: form-data; name="([^"]+)"', request.content)
        assert sorted(form_field_names) == [b"image", b"model", b"prompt"]

    @pytest.mark.parametrize("n", [0, 2, "2"])
    def test_image_edit_count_other_than_one_surfaces_as_400(
        self, n: int | str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        upstream: Final = MagicMock(
            return_value=httpx.Response(200, json={"created": 1712697600, "data": [{"b64_json": "aW1n"}]})
        )

        with pytest.raises(litellm.BadRequestError, match="n=") as exc_info:
            litellm.image_edit(
                model="azure_ai/MAI-Image-2.5",
                image=io.BytesIO(b"fake-image-bytes"),
                prompt="Turn this into a studio product shot",
                n=n,
                api_key="test-key",
                api_base="https://my-resource.services.ai.azure.com",
                client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
            )

        assert exc_info.value.status_code == 400
        upstream.assert_not_called()

    def test_normalize_mai_image_usage_maps_edit_response_fields(self):
        usage = AzureFoundryMAIImageGenerationConfig.normalize_mai_image_usage(
            {
                "num_output_tokens": 1024,
                "output_image_tokens": 1024,
            }
        )
        assert usage["output_tokens"] == 1024
        assert usage["input_tokens"] == 0
        assert usage["total_tokens"] == 1024
        assert usage["input_tokens_details"]["text_tokens"] == 0
        assert usage["input_tokens_details"]["image_tokens"] == 0

    def test_transform_image_edit_response_parses_mai_usage(self):
        config = AzureFoundryMAIImageEditConfig()
        raw_response = MagicMock(spec=httpx.Response)
        raw_response.status_code = 200
        raw_response.text = ""
        raw_response.json.return_value = {
            "created": 1780897477,
            "data": [{"b64_json": "abc123"}],
            "usage": {
                "num_output_tokens": 1024,
                "output_image_tokens": 1024,
            },
        }

        logging_obj = MagicMock()
        image_response = config.transform_image_edit_response(
            model="MAI-Image-2.5",
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

        assert image_response.data[0].b64_json == "abc123"
        assert image_response.usage.output_tokens == 1024
        assert image_response.usage.total_tokens == 1024


def test_mai_validate_environment_with_entra_token(monkeypatch, no_ambient_azure_credentials):
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)

    headers = AzureFoundryMAIImageEditConfig().validate_environment(
        headers={},
        model="MAI-Image-2.5",
        litellm_params={"azure_ad_token": "entra-token"},
    )

    assert headers == {"Authorization": "Bearer entra-token"}


def test_edit_reply_that_fails_to_parse_keeps_the_reply_text_out_of_the_error() -> None:
    reply: Final = httpx.Response(
        200,
        content=b'{"data": [{"b64_json": "CANARY-REPLY-TEXT',
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="azure_ai/MAI-Image-2.5",
        messages=[],
        stream=False,
        call_type="image_edit",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="unparseable-reply",
        function_id="unparseable-reply",
    )

    with pytest.raises(OpenAIError) as exc_info:
        AzureFoundryMAIImageEditConfig().transform_image_edit_response(
            model="MAI-Image-2.5", raw_response=reply, logging_obj=logging_obj
        )

    assert exc_info.value.status_code == 200
    assert "CANARY-REPLY-TEXT" not in str(exc_info.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(exc_info.value))
