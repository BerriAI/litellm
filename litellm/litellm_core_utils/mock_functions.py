import httpx
import openai

import litellm

from ..types.utils import (
    Embedding,
    EmbeddingResponse,
    ImageObject,
    ImageResponse,
    Usage,
)


def mock_embedding(model: str, mock_response: list[float] | None):
    if mock_response is None:
        mock_response = [0.0] * 1536
    elif mock_response == "error":
        raise Exception("Mock error")
    return EmbeddingResponse(
        model=model,
        data=[Embedding(embedding=mock_response, index=0, object="embedding")],
        usage=Usage(prompt_tokens=10, completion_tokens=0),
    )


def mock_image_generation(model: str, mock_response: str):
    return ImageResponse(
        data=[ImageObject(url=mock_response)],
    )


def handle_mock_potential_exceptions(
    mock_response: str | Exception,
    model: str,
    custom_llm_provider: str | None = None,
) -> None:
    if isinstance(mock_response, Exception):
        if isinstance(mock_response, openai.APIError):
            raise mock_response
        raise litellm.MockException(
            status_code=getattr(mock_response, "status_code", 500),
            message=getattr(mock_response, "text", str(mock_response)),
            llm_provider=getattr(mock_response, "llm_provider", custom_llm_provider or "openai"),
            model=model,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),
        )
    elif isinstance(mock_response, str) and mock_response == "litellm.RateLimitError":
        raise litellm.RateLimitError(
            message="this is a mock rate limit error",
            llm_provider=getattr(mock_response, "llm_provider", custom_llm_provider or "openai"),
            model=model,
        )
    elif isinstance(mock_response, str) and mock_response == "litellm.ContextWindowExceededError":
        raise litellm.ContextWindowExceededError(
            message="this is a mock context window exceeded error",
            llm_provider=getattr(mock_response, "llm_provider", custom_llm_provider or "openai"),
            model=model,
        )
    elif isinstance(mock_response, str) and mock_response == "litellm.InternalServerError":
        raise litellm.InternalServerError(
            message="this is a mock internal server error",
            llm_provider=getattr(mock_response, "llm_provider", custom_llm_provider or "openai"),
            model=model,
        )
    elif isinstance(mock_response, str) and mock_response.startswith("Exception: content_filter_policy"):
        raise litellm.MockException(
            status_code=400,
            message=mock_response,
            llm_provider="azure",
            model=model,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),
        )
