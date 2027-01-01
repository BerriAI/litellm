import asyncio
import json
import threading
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import pytest
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

import litellm
from litellm.cost.search import calculator
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, get_model_cost_map_source_info
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.exa_ai.search.types import ExaAISearchRequest

pytestmark: Final = pytest.mark.timeout(60)

_REPORTED_COST: Final = 0.005
_ENVELOPE: Final[dict[str, JsonValue]] = {
    "requestId": "exa-request-sdk",
    "resolvedSearchType": "neural",
    "searchTime": 211.0,
    "costDollars": {"total": _REPORTED_COST, "search": {"neural": _REPORTED_COST}},
}
_RESULT: Final[dict[str, JsonValue]] = {
    "id": "https://result.invalid/sdk",
    "title": "SDK result",
    "url": "https://result.invalid/sdk",
    "publishedDate": "2026-02-01T00:00:00.000Z",
    "score": 0.73,
    "author": None,
    "highlights": ["First line.", "Second line."],
    "highlightScores": [0.61, 0.42],
    "diagnostic": "provider-only result detail",
    "subpages": [
        {"title": "Child", "url": "https://result.invalid/child", "diagnostic": "provider-only subpage detail"}
    ],
    "entities": [
        {"type": "company", "id": "company-1", "version": 1, "properties": {"name": "Example"}},
        {"type": "provider-only", "id": "opaque", "version": 1, "properties": {}},
    ],
}
_EXPECTED: Final[dict[str, JsonValue]] = {
    "object": "search",
    "results": [
        {
            "id": "https://result.invalid/sdk",
            "title": "SDK result",
            "url": "https://result.invalid/sdk",
            "snippet": "First line.\n\nSecond line.",
            "date": "2026-02-01T00:00:00.000Z",
            "last_updated": None,
            "highlights": ["First line.", "Second line."],
            "highlight_scores": [0.61, 0.42],
            "score": 0.73,
            "author": None,
            "subpages": [{"title": "Child", "url": "https://result.invalid/child"}],
            "entities": [{"type": "company", "id": "company-1", "version": 1, "properties": {"name": "Example"}}],
        }
    ],
    "provider_metadata": _ENVELOPE,
}


def _respond(request: Request) -> Reply:
    assert (request.method, request.target) == ("POST", "/exa/search"), request.target
    return Reply(body=json.dumps({**_ENVELOPE, "results": [_RESULT]}).encode())


_LITE_REQUEST: Final[ExaAISearchRequest] = {
    "query": "question",
    "type": "lite",
    "numResults": 1,
    "contents": {"highlights": True, "text": {"linkStyle": "citation"}, "snapshotAsOf": "2026-01-01"},
    "decisions": {"questions": {"verified": {"type": "noul", "instructions": "Is the answer verified?"}}},
}
_LITE_METADATA: Final[dict[str, JsonValue]] = {
    "decisions": {"answers": {"verified": {"type": "noul", "noul": 0.9}}},
}
_DEEP_REQUEST: Final[ExaAISearchRequest] = {
    "query": "question",
    "type": "deep",
    "additionalQueries": ["related question"],
    "numResults": 1,
    "userLocation": {"latitude": 40.7, "longitude": -74.0},
    "contents": {"highlights": {"dynamic": True, "verbosity": "low"}},
    "outputSchema": {"type": "object", "properties": {"answer": {"type": "string"}}},
    "systemPrompt": "Use evidence",
    "startCrawlDate": "2026-01-01T00:00:00Z",
}
_DEEP_METADATA: Final[dict[str, JsonValue]] = {
    "output": {"content": {"answer": "verified"}, "grounding": []},
    "warnings": [{"code": "IGNORED_FIELD", "path": "/startCrawlDate", "message": "Crawl date filter is ignored"}],
    "notices": [{"code": "RESTRICTIONS_RELAXED", "path": "/query", "message": "Search restrictions were relaxed"}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "provider_request, additional_metadata",
    [(_LITE_REQUEST, _LITE_METADATA), (_DEEP_REQUEST, _DEEP_METADATA)],
    ids=("lite-decisions", "deep-structured-output"),
)
@pytest.mark.parametrize("price_override", [None, 0.0, 0.123])
@pytest.mark.parametrize("global_callback", [False, True])
async def test_exa_search_request_response_and_logged_cost_cross_real_http(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    provider_request: ExaAISearchRequest,
    additional_metadata: Mapping[str, JsonValue],
    price_override: float | None,
    global_callback: bool,
) -> None:
    class Recorder(CustomLogger):
        def __init__(self) -> None:
            self.finished: Final = threading.Event()
            self.records: tuple[tuple[Mapping[str, object], object], ...] = ()

        def log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            self.records = (*self.records, (kwargs, response_obj))
            self.finished.set()

        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            self.log_success_event(kwargs, response_obj, start_time, end_time)

    recorder: Final = Recorder()
    if global_callback:
        monkeypatch.setattr(litellm, "callbacks", [recorder])
    metadata: Final = {**_ENVELOPE, **additional_metadata}
    expected: Final = {**_EXPECTED, "provider_metadata": metadata}

    def respond(request: Request) -> Reply:
        assert (request.method, request.target) == ("POST", "/exa/search"), request.target
        assert request.headers["x-api-key"] == "test-key"
        assert request.headers["exa-beta"] == "dynamic-highlights-2026-08-28"
        assert json.loads(request.body) == provider_request
        return Reply(
            body=json.dumps(
                {**metadata, "internal": {"diagnostic": "provider-only response detail"}, "results": [_RESULT]}
            ).encode()
        )

    with wire_server(respond) as server:
        params: Final = {
            "search_provider": "exa_ai",
            "api_base": f"{server.url}/exa",
            "max_results": 1,
            "api_key": "test-key",
            "extra_headers": {"Exa-Beta": "dynamic-highlights-2026-08-28"},
            **({"input_cost_per_query": price_override} if price_override is not None else {}),
            **(
                {}
                if global_callback
                else {"success_callback": [recorder.async_log_success_event if asynchronous else recorder]}
            ),
            **provider_request,
        }
        response: Final = await litellm.asearch(**params) if asynchronous else litellm.search(**params)
        assert len(server.drain()) == 1
        assert isinstance(response, SearchResponse)
        assert response.model_dump(mode="json") == expected
        assert await asyncio.to_thread(recorder.finished.wait, 30)
        assert len(recorder.records) == 1
        details, logged = recorder.records[0]
        assert isinstance(logged, SearchResponse)
        assert logged.model_dump(mode="json") == expected
        assert isinstance(details["standard_logging_object"], Mapping)
        expected_cost: Final = _REPORTED_COST if price_override is None else price_override
        assert response.hidden_params["response_cost"] == expected_cost
        assert details["response_cost"] == expected_cost
        assert details["standard_logging_object"]["response_cost"] == expected_cost
        assert details["stream"] is False


@pytest.mark.parametrize(
    "source, price, expected",
    [
        ("official", 0.321, _REPORTED_COST),
        ("official_fallback", 0.321, _REPORTED_COST),
        ("operator", 0.321, 0.321),
        ("mirror", None, _REPORTED_COST),
    ],
)
def test_remote_catalog_prices_cover_unmodified_exa_search_modes(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    price: float | None,
    expected: float,
) -> None:
    catalog: Final = GetModelCostMap.load_local_model_cost_map()
    generic: Final = catalog["exa_ai/search"]
    assert isinstance(generic, dict)
    document: Final = json.dumps(
        {**catalog, "exa_ai/search": {**generic, **({"input_cost_per_query": price} if price is not None else {})}}
    ).encode()

    def respond(request: Request) -> Reply:
        return Reply(body=document) if request.target == "/map.json" else _respond(request)

    with wire_server(respond) as wire, monkeypatch.context() as patch:
        url: Final = f"{wire.url}/map.json"
        patch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
        if source == "official":
            patch.setattr(calculator, "DEFAULT_MODEL_COST_MAP_URL", url)
        elif source == "official_fallback":
            patch.setattr(calculator, "FALLBACK_MODEL_COST_MAP_URL", url)
        try:
            patch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=url, max_attempts=1))
            assert get_model_cost_map_source_info()["source"] == "remote"
            for mode in ("auto", "lite", "deep"):
                response: Final = litellm.search(
                    query="catalog", search_provider="exa_ai", api_key="test-key", api_base=f"{wire.url}/exa", type=mode
                )
                assert response.hidden_params["response_cost"] == pytest.approx(expected), mode
        finally:
            patch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
            litellm.get_model_cost_map(url=url)


@pytest.mark.parametrize(
    ("provider", "mode_param", "mode"),
    [("tavily", "search_depth", "advanced"), ("linkup", "depth", "deep"), ("seltz", "tier", "base")],
)
def test_remote_generic_price_preserves_other_providers_mode_prices(
    monkeypatch: pytest.MonkeyPatch, provider: str, mode_param: str, mode: str
) -> None:
    catalog: Final = GetModelCostMap.load_local_model_cost_map()
    model: Final = f"{provider}/search"
    generic: Final = catalog[model]
    mode_row: Final = catalog[f"{model}-{mode}"]
    assert isinstance(generic, dict) and isinstance(mode_row, dict)
    document: Final = json.dumps({**catalog, model: {**generic, "input_cost_per_query": 0.321}}).encode()
    with wire_server(lambda _: Reply(body=document)) as wire, monkeypatch.context() as patch:
        url: Final = f"{wire.url}/map.json"
        patch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
        try:
            patch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=url, max_attempts=1))
            assert get_model_cost_map_source_info()["source"] == "remote"
            assert calculator.search_provider_cost_per_query(model, provider, optional_params={mode_param: mode}) == (
                mode_row["input_cost_per_query"],
                0.0,
            )
        finally:
            patch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
            litellm.get_model_cost_map(url=url)
