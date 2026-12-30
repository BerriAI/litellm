"""Offline tests for the SambaNova embedding transformation.

The request and response shapes are exercised directly, with no network calls and no
credentials, so these run in the unit suite without a SambaNova key.
"""

from unittest.mock import MagicMock

import httpx
import pytest

from litellm.llms.sambanova.common_utils import SambaNovaError
from litellm.llms.sambanova.embedding.transformation import SambaNovaEmbeddingConfig
from litellm.types.utils import EmbeddingResponse

_ENDPOINT = "https://api.sambanova.ai/v1/embeddings"


def _config() -> SambaNovaEmbeddingConfig:
    return SambaNovaEmbeddingConfig()


def _raw_response(payload: object, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request("POST", _ENDPOINT),
    )


def test_get_complete_url_requires_an_api_base() -> None:
    with pytest.raises(ValueError):
        _config().get_complete_url(
            api_base=None,
            api_key=None,
            model="sambanova/E5-Mistral-7B-Instruct",
            optional_params={},
            litellm_params={},
        )


def test_get_complete_url_appends_the_embeddings_route() -> None:
    url = _config().get_complete_url(
        api_base="https://api.sambanova.ai/v1",
        api_key=None,
        model="sambanova/E5-Mistral-7B-Instruct",
        optional_params={},
        litellm_params={},
    )

    assert url == _ENDPOINT


def test_get_complete_url_keeps_a_base_that_already_carries_the_route() -> None:
    url = _config().get_complete_url(
        api_base=_ENDPOINT + "/",
        api_key=None,
        model="sambanova/E5-Mistral-7B-Instruct",
        optional_params={},
        litellm_params={},
    )

    assert url == _ENDPOINT


def test_validate_environment_uses_the_sambanova_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAMBANOVA_API_KEY", "env-key")

    headers = _config().validate_environment(
        headers={},
        model="sambanova/E5-Mistral-7B-Instruct",
        messages=[],
        optional_params={},
        litellm_params={},
    )

    assert headers["Authorization"] == "Bearer env-key"
    assert headers["Content-Type"] == "application/json"


def test_validate_environment_keeps_an_explicit_authorization_header() -> None:
    headers = _config().validate_environment(
        headers={"Authorization": "Bearer explicit"},
        model="sambanova/E5-Mistral-7B-Instruct",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="unused-key",
    )

    assert headers["Authorization"] == "Bearer explicit"


def test_map_openai_params_drops_params_the_provider_does_not_declare() -> None:
    optional_params: dict[str, object] = {}

    mapped = _config().map_openai_params(
        non_default_params={"dimensions": 3, "encoding_format": "float"},
        optional_params=optional_params,
        model="sambanova/E5-Mistral-7B-Instruct",
        drop_params=False,
    )

    assert mapped == {}


def test_transform_embedding_request_sends_the_model_and_input() -> None:
    body = _config().transform_embedding_request(
        model="sambanova/E5-Mistral-7B-Instruct",
        input=["good morning from litellm"],
        optional_params={},
        headers={},
    )

    assert body == {
        "input": ["good morning from litellm"],
        "model": "sambanova/E5-Mistral-7B-Instruct",
    }


def test_transform_embedding_response_reads_data_and_usage() -> None:
    payload = {
        "object": "list",
        "model": "E5-Mistral-7B-Instruct",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    }

    response = _config().transform_embedding_response(
        model="sambanova/E5-Mistral-7B-Instruct",
        raw_response=_raw_response(payload),
        model_response=EmbeddingResponse(),
        logging_obj=MagicMock(),
        api_key=None,
        request_data={},
        optional_params={},
        litellm_params={},
    )

    assert response.model == "E5-Mistral-7B-Instruct"
    assert response.object == "list"
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert response.usage.prompt_tokens == 4
    assert response.usage.total_tokens == 4


def test_transform_embedding_response_raises_on_a_non_json_body() -> None:
    raw_response = httpx.Response(
        status_code=500,
        text="upstream unavailable",
        request=httpx.Request("POST", _ENDPOINT),
    )

    with pytest.raises(SambaNovaError):
        _config().transform_embedding_response(
            model="sambanova/E5-Mistral-7B-Instruct",
            raw_response=raw_response,
            model_response=EmbeddingResponse(),
            logging_obj=MagicMock(),
            api_key=None,
            request_data={},
            optional_params={},
            litellm_params={},
        )
