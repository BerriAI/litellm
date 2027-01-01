import json
from collections.abc import Iterator, Sequence
from typing import Final

import httpx
import pytest

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.azure.base import (
    _default_entra_token_provider,
)

def _clean_response_for_both_guardrails(request: httpx.Request) -> dict[str, object]:
    documents: Final = json.loads(request.content).get("documents") or ()
    return {
        "userPromptAnalysis": {"attackDetected": False},
        "documentsAnalysis": [{"attackDetected": False} for _ in documents],
        "categoriesAnalysis": [],
        "blocklistsMatch": [],
    }


@pytest.fixture(autouse=True)
def clear_default_entra_provider_cache() -> Iterator[None]:
    """A credential resolved elsewhere in the session would otherwise be reused here, masking
    the dependency and failure paths these tests assert."""
    _default_entra_token_provider.cache_clear()
    yield
    _default_entra_token_provider.cache_clear()


@pytest.fixture
def api_base() -> str:
    return "https://contoso.cognitiveservices.azure.com"


@pytest.fixture
def capturing_handler() -> tuple[AsyncHTTPHandler, Sequence[httpx.Request]]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: callee-filled request log, handed back read-only

    def _record(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_clean_response_for_both_guardrails(request))

    handler: Final = AsyncHTTPHandler()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(_record))
    return handler, sent
