"""
Tests for BillableRequestMetricsMiddleware and route classification.

These verify the metering gate (records only on 2xx to a billable endpoint),
correct category/route classification, model-id extraction, and that the
middleware is a transparent pass-through when no recorder is injected.
"""

import asyncio
import re
import threading
from datetime import datetime, timezone
from itertools import chain
from typing import Final, List, Optional, Tuple

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute, Match, Route
from starlette.testclient import TestClient

from litellm.constants import OPENSEARCH_PASS_THROUGH_ROUTE_PREFIX
from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.db.gateway_request_tracking import GatewayRequestAccumulator
from litellm.proxy.middleware.billable_request_metrics_middleware import (
    BillableCategory,
    BillableRequestMetricsMiddleware,
    _extract_model_id,
    classify_billable_request,
    mark_model_group_relay,
)
from litellm.proxy.middleware.in_flight_requests_middleware import (
    InFlightRequestsMiddleware,
)
from litellm.rust_bridge._rust import billable_route_passthrough_prefixes
from litellm.types.proxy.gateway_requests import GatewayRequestCounts, GatewayRequestKey


class FakeRecorder:
    def __init__(self) -> None:
        self.calls: List[dict] = []

    def record(self, *, category: BillableCategory, route: str, status_code: int, model_id: Optional[str]) -> None:
        self.calls.append({"category": category, "route": route, "status_code": status_code, "model_id": model_id})


def _make_app(recorder: Optional[FakeRecorder], status_code: int = 200, model_id: Optional[str] = None) -> Starlette:
    async def handler(request: Request) -> Response:
        headers = {"x-litellm-model-id": model_id} if model_id else {}
        return JSONResponse({}, status_code=status_code, headers=headers)

    paths = [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/embeddings",
        "/v1/completions",
        "/mcp",
        "/github/mcp",
        "/toolset/my-tools/mcp",
        "/v1/mcp/tools",
        "/v1/mcp/server",
        "/a2a/agent-1/message/send",
        "/v1/a2a/discover",
        "/health",
        "/ui",
    ]
    app = Starlette(routes=[Route(p, handler, methods=["GET", "POST"]) for p in paths])
    app.add_middleware(BillableRequestMetricsMiddleware, recorder=recorder)
    return app


# ── Structure ───────────────────────────────────────────────────────────────


def test_is_pure_asgi_not_base_http_middleware():
    assert not issubclass(BillableRequestMetricsMiddleware, BaseHTTPMiddleware)


# ── classify_billable_request ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/v1/chat/completions", (BillableCategory.LLM, "/chat/completions")),
        ("/chat/completions", (BillableCategory.LLM, "/chat/completions")),
        ("/openai/deployments/gpt-4o/chat/completions", (BillableCategory.LLM, "/chat/completions")),
        ("/engines/gpt-4o/chat/completions", (BillableCategory.LLM, "/chat/completions")),
        ("/v1/completions", (BillableCategory.LLM, "/completions")),
        ("/completions", (BillableCategory.LLM, "/completions")),
        ("/v1/embeddings", (BillableCategory.LLM, "/embeddings")),
        ("/v1/responses", (BillableCategory.LLM, "/responses")),
        ("/v1/rerank", (BillableCategory.LLM, "/rerank")),
        ("/v1/audio/transcriptions", (BillableCategory.LLM, "/audio/transcriptions")),
        # Routes from the metering-bypass finding: authenticated inference
        # endpoints that must bill and previously classified as None.
        ("/v1/images/edits", (BillableCategory.LLM, "/images/edits")),
        ("/images/edits", (BillableCategory.LLM, "/images/edits")),
        ("/openai/deployments/dall-e/images/edits", (BillableCategory.LLM, "/images/edits")),
        ("/v1/images/variations", (BillableCategory.LLM, "/images/variations")),
        ("/v1/messages", (BillableCategory.LLM, "/v1/messages")),
        ("/interactions", (BillableCategory.LLM, "/interactions")),
        ("/v1beta/interactions", (BillableCategory.LLM, "/v1beta/interactions")),
        ("/v1/interactions", (BillableCategory.LLM, "/v1/interactions")),
        ("/v1/videos", (BillableCategory.LLM, "/videos")),
        ("/v1/videos/video_123/remix", (BillableCategory.LLM, "/remix")),
        ("/v1/ocr", (BillableCategory.LLM, "/ocr")),
        ("/v1beta/models/gemini-2.5-pro:generateContent", (BillableCategory.LLM, ":generateContent")),
        ("/v1beta/models/gemini-2.5-pro:streamGenerateContent", (BillableCategory.LLM, ":streamGenerateContent")),
        # SpendLogs-producing routes surfaced by the route-inventory audit
        ("/v1/search", (BillableCategory.LLM, "/search")),
        ("/v1/vector_stores/vs_1/search", (BillableCategory.LLM, "/search")),
        ("/opensearch/docs/_search", (BillableCategory.LLM, "/opensearch")),
        ("/v1/rag/query", (BillableCategory.LLM, "/rag/query")),
        ("/rag/ingest", (BillableCategory.LLM, "/rag/ingest")),
        # Provider passthrough carries real inference and writes SpendLogs
        ("/bedrock/model/anthropic.claude-v2/invoke", (BillableCategory.LLM, "/bedrock")),
        ("/vertex-ai/publishers/google/models/gemini:predict", (BillableCategory.LLM, "/vertex-ai")),
        ("/cohere/v2/chat", (BillableCategory.LLM, "/cohere")),
        # Passthrough inference bills under its provider prefix
        ("/anthropic/v1/messages", (BillableCategory.LLM, "/anthropic")),
        ("/gemini/v1beta/models/gemini-embedding-001:batchEmbedContents", (BillableCategory.LLM, "/gemini")),
        ("/azure/openai/deployments/files/chat/completions", (BillableCategory.LLM, "/chat/completions")),
        # a dot segment is resolved before forwarding, so this reaches /v1/messages
        ("/anthropic/v1/files/../messages", (BillableCategory.LLM, "/anthropic")),
        ("/bedrock/model/team/batch/claude/converse", (BillableCategory.LLM, "/bedrock")),
        # a model, deployment, or endpoint the caller names is never read as a resource
        ("/bedrock/model/files/converse", (BillableCategory.LLM, "/bedrock")),
        ("/watsonx/ml/v1/deployments/files/text/generation", (BillableCategory.LLM, "/watsonx")),
        ("/nvidia_nim/files/v1/infer", (BillableCategory.LLM, "/nvidia_nim")),
        ("/bedrock/model-invocation-job/model/claude/converse", (BillableCategory.LLM, "/bedrock")),
        (
            "/vertex_ai/v1/projects/p/locations/us-central1/endpoints/datasets:rawPredict",
            (BillableCategory.LLM, "/vertex_ai"),
        ),
        # the pass-through decodes an escape again before forwarding
        ("/anthropic/v1/files/%2E%2E/messages", (BillableCategory.LLM, "/anthropic")),
        ("/anthropic/v1/files/..%2Fmessages", (BillableCategory.LLM, "/anthropic")),
        ("/openai_passthrough/responses/compact", (BillableCategory.LLM, "/openai_passthrough")),
        # a path the pass-through could forward elsewhere than it reads keeps counting
        ("/anthropic/v1/messages/../files", (BillableCategory.LLM, "/anthropic")),
        # a model alias is never read as a resource
        ("/bedrock/model/openai/datasets/converse", (BillableCategory.LLM, "/bedrock")),
        (
            "/vertex_ai/v1/projects/p/locations/us-central1/publishers/google/models/openai/batches:rawPredict",
            (BillableCategory.LLM, "/vertex_ai"),
        ),
        # /openai_passthrough is served ahead of the native batch routes, so its cancel shape is read as forwarded
        ("/openai_passthrough/v1/batches/b/../../responses?/cancel", (BillableCategory.LLM, "/openai_passthrough")),
        # a pass-through may read a first segment with a colon, or a leading //, as part of a URL
        ("/openai_passthrough/files:responses/compact", (BillableCategory.LLM, "/openai_passthrough")),
        ("/openai_passthrough//files/responses/compact", (BillableCategory.LLM, "/openai_passthrough")),
        # a grader run can call a model
        ("/azure/openai/v1/fine_tuning/alpha/graders/run", (BillableCategory.LLM, "/azure")),
        # the pass-through ends the forwarded path at a decoded ? or #
        ("/anthropic/v1/messages?/files", (BillableCategory.LLM, "/anthropic")),
        ("/anthropic/v1/messages#/batches", (BillableCategory.LLM, "/anthropic")),
        # the Vertex pass-through can replace the project and location the caller names
        (
            "/vertex_ai/v1/projects/locations/locations/cachedContents/publishers/google/models/text-embedding-005:predict",
            (BillableCategory.LLM, "/vertex_ai"),
        ),
        (
            "/vertex_ai/v1/projects/datasets/locations/us-central1/publishers/google/models/text-embedding-005:predict",
            (BillableCategory.LLM, "/vertex_ai"),
        ),
        # Bare AWS-SDK-shaped route carries the operation in X-Amz-Target and writes SpendLogs
        ("/comprehendmedical", (BillableCategory.LLM, "/comprehendmedical")),
        ("/comprehendmedical/DetectEntitiesV2", (BillableCategory.LLM, "/comprehendmedical")),
        (
            "/azure_speech/speech/recognition/conversation/cognitiveservices/v1",
            (BillableCategory.LLM, "/azure_speech"),
        ),
        ("/azure_speech/speechtotext/v3.2/transcriptions", (BillableCategory.LLM, "/azure_speech")),
        ("/transcribe", (BillableCategory.LLM, "/transcribe")),
        ("/transcribe/StartTranscriptionJob", (BillableCategory.LLM, "/transcribe")),
        ("/eu_jev/v1/systemone", (BillableCategory.LLM, "/eu_jev/v1/systemone")),
        ("/mcp", (BillableCategory.MCP, "/mcp")),
        ("/mcp/", (BillableCategory.MCP, "/mcp")),
        ("/mcp/tools/list", (BillableCategory.MCP, "/mcp")),
        ("/github/mcp", (BillableCategory.MCP, "/mcp")),
        ("/github/mcp/", (BillableCategory.MCP, "/mcp")),
        ("/toolset/my-tools/mcp", (BillableCategory.MCP, "/mcp")),
        ("/github,slack/mcp", (BillableCategory.MCP, "/mcp")),
        # REST wrapper tool execution fires the same MCP spend logging as /mcp
        ("/mcp-rest/tools/call", (BillableCategory.MCP, "/mcp")),
        ("/a2a/agent-1/message/send", (BillableCategory.A2A, "/a2a")),
        ("/v1/a2a/agent-9/message/send", (BillableCategory.A2A, "/a2a")),
    ],
)
def test_classify_billable(path: str, expected: Tuple[BillableCategory, str]):
    assert classify_billable_request(path) == expected


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/health/readiness",
        "/metrics",
        "/ui",
        "/",
        "/v1/models",
        "/key/generate",
        "/v1/files",
        # tokenization helper, not an inference call
        "/v1/messages/count_tokens",
        # OpenAI Assistants thread messages write no SpendLogs row
        "/v1/threads/thread_abc123/messages",
        "/threads/thread_abc123/messages",
        # Google Interactions reads and cancel are not inference calls
        "/interactions/int_123",
        "/v1beta/interactions/int_123",
        "/interactions/int_123/cancel",
        "/v1beta/interactions/int_123/cancel",
        "/v1/interactions/int_123",
        "/v1/interactions/int_123/cancel",
        # observability passthrough writes no SpendLogs row
        "/langfuse/api/public/ingestion",
        "/opensearch/docs/_doc",
        "/opensearch/docs/_doc/_search",
        "/opensearch/docs/_doc/1",
        "/opensearch/docs/_bulk",
        "/opensearch/docs/_update/1",
        "/opensearch/docs/_count",
        "/opensearch/docs/_mget",
        "/opensearch/docs/_doc/search",
        "/opensearch/docs/_update/search",
        "/opensearch/docs/_create/embeddings",
        "/opensearch/docs/_doc/completions",
        "/opensearch/docs/_explain/rerank",
        # a bare provider prefix is not an inference call
        "/bedrock",
        "/eu_jev/v1/systemone/extra",
        "/eu_jev/v1/systemone2",
        "/v1/mcp",
        "/v1/mcp/tools",
        "/v1/mcp/server",
        "/v1/mcp/server/health",
        "/v1/mcp/server/some-id",
        "/v1/mcp/server/register",
        "/v1/mcp/oauth/some-id/authorize",
        "/a2a/agent-1/.well-known/agent-card.json",
        "/v1/a2a/discover",
        "/.well-known/oauth-protected-resource/github/mcp",
        "/mcp-rest/tools/list",
        "/mcp-rest/test/connection",
        "/mcp-rest/test/tools/list",
    ],
)
def test_classify_non_billable_returns_none(path: str):
    assert classify_billable_request(path) is None


@pytest.mark.parametrize(
    "path",
    [
        "/azure/openai/files",
        "/azure/openai/batches",
        "/azure/openai/batches/batch_abc/cancel",
        "/azure/openai/v1/files",
        "/azure/openai/v1/batches",
        "/azure_ai/openai/files",
        "/anthropic/v1/messages/batches",
        "/anthropic/v1/messages/batches/msgbatch_abc/cancel",
        "/vertex_ai/v1/projects/p/locations/us-central1/batchPredictionJobs",
        "/vertex_ai/v1/projects/p/locations/us-central1/batchPredictionJobs/123:cancel",
        "/gemini/v1beta/models/gemini-3.8-flash:batchGenerateContent",
        "/gemini/v1beta/models/gemini-embedding-001:asyncBatchEmbedContent",
        "/gemini/v1beta/batches/batch_abc:cancel",
        "/gemini/upload/v1beta/files",
        "/mistral/v1/batch/jobs",
        "/mistral/v1/batch/jobs/job_abc/cancel",
        "/cohere/v1/datasets",
        "/assemblyai/v2/upload",
        "/openai_passthrough/v1/containers/cntr_abc/files",
        "/mistral/v1/libraries/lib_abc/documents",
        "/gemini/upload/v1beta/fileSearchStores/store_abc:uploadToFileSearchStore",
        "/vertex_ai/v1/projects/p/locations/us-central1/ragCorpora/c/ragFiles:import",
        "/cohere/v1/embed-jobs",
        "/cohere/v1/embed-jobs/job_abc/cancel",
        "/openai_passthrough/v1/files",
        "/openai_passthrough/v1/batches",
        "/openai_passthrough/v1/batches/batch_abc/cancel",
        "/openai_passthrough/v1/uploads",
        "/openai_passthrough/v1/uploads/upload_abc/parts",
        "/openai_passthrough/v1/uploads/upload_abc/complete",
        "/openai_passthrough/v1/vector_stores/vs_abc/file_batches",
        "/openai_passthrough/v1/fine_tuning/jobs",
        "/openai_passthrough/files",
        "/openai_passthrough/batches",
        "/openai_passthrough/uploads",
        "/openai_passthrough/v1/vector_stores",
        "/anthropic/v1/skills",
        "/gemini/v1beta/cachedContents",
        "/vertex_ai/v1/projects/p/locations/us-central1/customJobs",
        "/watsonx/ml/v1/fine_tunings",
        "/azure_speech/speechtotext/v3.2/datasets",
        "/vertex_ai/cachedContents",
        "/vertex_ai/v1/projects/p/locations/us-central1/hyperparameterTuningJobs",
        "/watsonx/ml/v4/deployment_jobs",
        "/openai_passthrough/v1/fine_tuning/jobs/ftjob_abc/cancel",
        "/azure/openai/fine_tuning/jobs",
        "/mistral/v1/fine_tuning/jobs",
        "/cohere/v1/finetuning/finetuned-models",
        "/vertex_ai/v1/projects/p/locations/us-central1/tuningJobs",
        "/vertex_ai/v1/projects/p/locations/us-central1/tuningJobs/123:cancel",
        "/gemini/v1beta/openai/files",
        "/gemini/v1beta/openai/batches",
        "/gemini/v1beta/openai/batches/batch_abc/cancel",
        "/bedrock/model-invocation-job",
        "/bedrock/model-invocation-job/job_abc/stop",
    ],
)
def test_pass_through_batch_file_and_tuning_calls_do_not_count(path: str) -> None:
    assert classify_billable_request(path) is None


@pytest.mark.usefixtures("configured_eu_jev_route")
def test_a_pass_through_configured_at_the_eu_jev_decision_path_is_still_billed() -> None:
    assert classify_billable_request("/eu_jev/v1/systemone") == (BillableCategory.LLM, "/eu_jev/v1/systemone")


@pytest.mark.parametrize(
    "path",
    [
        "/v1/mcp/tools",
        "/v1/mcp/server",
        "/v1/mcp/server/register",
        "/v1/a2a/discover",
    ],
)
def test_classify_management_writes_are_not_billable(path: str):
    assert classify_billable_request(path, "POST") is None


@pytest.mark.parametrize(
    "path",
    [
        "/a2a/agent-1",
        "/a2a/agent-1/",
        "/v1/a2a/agent-1",
    ],
)
def test_classify_bare_a2a_route_is_not_billable(path: str):
    """
    The bare A2A route multiplexes JSON-RPC methods off the request body. Only
    message/send and message/stream write a SpendLogs row; tasks/get,
    tasks/cancel and the pushNotificationConfig RPCs are forwarded upstream and
    write none. Billing the path would count those task RPCs and push the metric
    above the dashboard's successful-request count, so it must stay unbilled.
    """
    assert classify_billable_request(path, "POST") is None


@pytest.mark.parametrize(
    "path",
    ["/v1/videos", "/v1/responses", "/v1/chat/completions", "/v1/messages"],
)
def test_classify_get_reads_are_not_billable(path: str):
    """GETs on inference resources (list videos, fetch a response) write no
    SpendLogs row and must not bill; only POST inference calls count."""
    assert classify_billable_request(path, "GET") is None


_PATH_PARAM: Final = re.compile(r"\{[^}]+\}")
_PASSTHROUGH_PREFIXES_THAT_COUNT_FILE_AND_BATCH_PATHS: Final = frozenset({"/bedrock"})
_PREFIXES_AND_HOW_THEIR_CATCH_ALL_COUNTS: Final = (
    *(
        (prefix, None)
        for prefix in billable_route_passthrough_prefixes()
        if prefix.count("/") == 1 and prefix not in _PASSTHROUGH_PREFIXES_THAT_COUNT_FILE_AND_BATCH_PATHS
    ),
    *(
        (prefix, (BillableCategory.LLM, prefix))
        for prefix in sorted(_PASSTHROUGH_PREFIXES_THAT_COUNT_FILE_AND_BATCH_PATHS)
    ),
    ("/mcp", (BillableCategory.MCP, "/mcp")),
)


def _first_route_serving(app: Starlette, path: str) -> BaseRoute | None:
    scope: Final = {"type": "http", "method": "POST", "path": path, "root_path": ""}
    return next((route for route in app.router.routes if route.matches(scope)[0] is Match.FULL), None)


async def _load_lazy_features_below(app: FastAPI, prefix: str) -> None:
    from litellm.proxy._lazy_features import LAZY_FEATURES, _force_load

    for feature in LAZY_FEATURES:
        if feature.matches(f"{prefix}/"):
            await _force_load(app, feature)


def _provider_scoped_posts(app: FastAPI) -> tuple[tuple[APIRoute, ...], frozenset[str]]:
    routes: Final = tuple(
        route
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/{provider}/") and "POST" in route.methods
    )
    unscoped_post_paths: Final = frozenset(
        _PATH_PARAM.sub("batch_abc", route.path.removeprefix("/{provider}")) for route in routes
    )
    assert {"/v1/files", "/v1/batches", "/v1/batches/batch_abc/cancel"} <= unscoped_post_paths
    return routes, frozenset(
        chain.from_iterable((path, f"{path}/", f"{path}/file_abc") for path in unscoped_post_paths)
    )


@pytest.mark.parametrize("prefix, catch_all_classification", _PREFIXES_AND_HOW_THEIR_CATCH_ALL_COUNTS)
def test_provider_scoped_routes_count_like_the_route_that_serves_them(
    prefix: str, catch_all_classification: tuple[BillableCategory, str] | None
) -> None:
    from litellm.proxy.proxy_server import app as proxy_app

    asyncio.run(_load_lazy_features_below(proxy_app, prefix))
    provider_scoped_routes, paths_and_their_neighbours = _provider_scoped_posts(proxy_app)

    assert {path: classify_billable_request(f"{prefix}{path}") for path in paths_and_their_neighbours} == {
        path: (
            classify_billable_request(path)
            if _first_route_serving(proxy_app, f"{prefix}{path}") in provider_scoped_routes
            else catch_all_classification
        )
        for path in paths_and_their_neighbours
    }


def test_classify_mcp_not_method_gated():
    assert classify_billable_request("/mcp/tools/list", "GET") == (BillableCategory.MCP, "/mcp")


def test_chat_completions_not_misclassified_as_plain_completions():
    """The /chat/completions suffix must win over /completions so the route label is correct."""
    category, route = classify_billable_request("/v1/chat/completions")
    assert route == "/chat/completions"


def test_rust_passthrough_prefixes_track_the_mapped_pass_through_routes():
    """
    The Rust classifier hardcodes the provider pass-through prefixes, so a provider added to
    LiteLLMRoutes.mapped_pass_through_routes must be added there too or it stops billing.
    /langfuse forwards observability traffic and /opensearch bills only index searches.
    """
    non_billable: Final = {"/langfuse", OPENSEARCH_PASS_THROUGH_ROUTE_PREFIX}
    expected: Final = set(LiteLLMRoutes.mapped_pass_through_routes.value) - non_billable

    assert set(billable_route_passthrough_prefixes()) == expected


# ── _extract_model_id ─────────────────────────────────────────────────────────


def test_extract_model_id_present():
    headers = [(b"content-type", b"application/json"), (b"x-litellm-model-id", b"deploy-123")]
    assert _extract_model_id(headers) == "deploy-123"


def test_extract_model_id_case_insensitive():
    assert _extract_model_id([(b"X-LiteLLM-Model-Id", b"deploy-9")]) == "deploy-9"


def test_extract_model_id_absent():
    assert _extract_model_id([(b"content-type", b"application/json")]) is None


# ── Middleware recording behaviour ────────────────────────────────────────────


def test_records_once_on_2xx_llm_with_model_id():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder, status_code=200, model_id="deploy-7")).post("/v1/chat/completions")
    assert recorder.calls == [
        {"category": BillableCategory.LLM, "route": "/chat/completions", "status_code": 200, "model_id": "deploy-7"}
    ]


@pytest.mark.parametrize("path", ["/9000/v1/messages", "/v1/messages"])
def test_records_messages_route_under_server_root_path_with_or_without_prefix(path: str):
    from litellm.proxy.middleware.per_request_root_path_middleware import StrippedRootPathMiddleware

    async def handler(request: Request) -> Response:
        return JSONResponse({})

    recorder = FakeRecorder()
    app = Starlette(routes=[Route("/v1/messages", handler, methods=["POST"])])
    app.add_middleware(BillableRequestMetricsMiddleware, recorder=recorder)
    app.add_middleware(StrippedRootPathMiddleware)
    response = TestClient(app, root_path="/9000").post(path)
    assert response.status_code == 200
    assert recorder.calls == [
        {"category": BillableCategory.LLM, "route": "/v1/messages", "status_code": 200, "model_id": None}
    ]


def test_records_mcp_category():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder)).post("/github/mcp")
    assert len(recorder.calls) == 1 and recorder.calls[0]["category"] == BillableCategory.MCP


def test_records_a2a_category():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder)).post("/a2a/agent-1/message/send")
    assert len(recorder.calls) == 1 and recorder.calls[0]["category"] == BillableCategory.A2A


def test_does_not_record_mcp_management_read():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder)).get("/v1/mcp/tools")
    assert recorder.calls == []


def test_does_not_record_mcp_management_write():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder)).post("/v1/mcp/server")
    assert recorder.calls == []


def test_does_not_record_a2a_discovery():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder)).post("/v1/a2a/discover")
    assert recorder.calls == []


def test_does_not_record_on_4xx():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder, status_code=404)).post("/v1/chat/completions")
    assert recorder.calls == []


def test_does_not_record_on_5xx():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder, status_code=503)).post("/v1/chat/completions")
    assert recorder.calls == []


def test_does_not_record_non_billable_path():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder, status_code=200)).get("/health")
    assert recorder.calls == []


def test_no_model_id_when_header_absent():
    recorder = FakeRecorder()
    TestClient(_make_app(recorder, status_code=200, model_id=None)).post("/github/mcp")
    assert recorder.calls[0]["model_id"] is None


def test_passthrough_when_recorder_is_none():
    """Non-enterprise: middleware records nothing and does not break the response."""
    response = TestClient(_make_app(None, status_code=200)).post("/v1/chat/completions")
    assert response.status_code == 200


def test_record_raising_does_not_fail_the_request():
    """A broken exporter must never surface to the client: the response was
    already served when record() runs, so exceptions are swallowed and logged."""

    class ExplodingRecorder:
        def record(self, *, category, route, status_code, model_id):
            raise RuntimeError("exporter down")

    app = _make_app(None, status_code=200)
    app.user_middleware.clear()
    app.add_middleware(BillableRequestMetricsMiddleware, recorder=ExplodingRecorder())
    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == 200


def test_non_http_scope_is_ignored():
    recorder = FakeRecorder()

    class _Inner:
        async def __call__(self, scope, receive, send):
            return None

    mw = BillableRequestMetricsMiddleware(_Inner(), recorder=recorder)
    asyncio.run(mw({"type": "lifespan"}, None, None))  # type: ignore[arg-type]
    assert recorder.calls == []


# ── lazy recorder factory ─────────────────────────────────────────────────────


def test_recorder_factory_not_called_at_init():
    """The factory must run on the first request, not at middleware construction:
    building at import time captured recorder=None before the YAML config's
    environment_variables loaded the license and cert env vars."""
    calls = []

    def factory():
        calls.append(1)
        return FakeRecorder()

    class _Inner:
        async def __call__(self, scope, receive, send):
            return None

    BillableRequestMetricsMiddleware(_Inner(), recorder_factory=factory)
    assert calls == []


def test_recorder_factory_resolved_once_on_first_request():
    recorder = FakeRecorder()
    calls = []

    def factory():
        calls.append(1)
        return recorder

    client = TestClient(_make_app_with_factory(factory, status_code=200))
    client.post("/v1/chat/completions")
    client.post("/v1/chat/completions")
    assert calls == [1]
    assert len(recorder.calls) == 2


def test_recorder_factory_returning_none_is_cached():
    calls = []

    def factory():
        calls.append(1)
        return None

    client = TestClient(_make_app_with_factory(factory, status_code=200))
    assert client.post("/v1/chat/completions").status_code == 200
    assert client.post("/v1/chat/completions").status_code == 200
    assert calls == [1]


def test_recorder_factory_resolved_once_under_concurrency():
    """Concurrent first requests must not each build a recorder: every extra
    build leaks a MeterProvider and its background exporter thread."""
    calls = []
    release = threading.Event()

    def slow_factory():
        calls.append(1)
        release.wait(timeout=2)
        return FakeRecorder()

    class _Inner:
        async def __call__(self, scope, receive, send):
            return None

    mw = BillableRequestMetricsMiddleware(_Inner(), recorder_factory=slow_factory)
    threads = [threading.Thread(target=mw._resolve_recorder) for _ in range(8)]
    for t in threads:
        t.start()
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert calls == [1]


def _make_app_with_factory(factory, status_code: int) -> Starlette:
    async def handler(request: Request) -> Response:
        return JSONResponse({}, status_code=status_code)

    app = Starlette(routes=[Route("/v1/chat/completions", handler, methods=["POST"])])
    app.add_middleware(BillableRequestMetricsMiddleware, recorder_factory=factory)
    return app


# ── Shutdown ordering ───────────────────────────────────────────────────────


def test_record_runs_before_request_leaves_the_in_flight_tracker():
    """
    The count is recorded after the inner app returns. If this middleware sat
    outside InFlightRequestsMiddleware, a request could be seen as drained while
    its record() had not run, letting proxy_shutdown_event flush and stop the
    exporter underneath it. Nested inside, the in-flight count still covers it.
    """
    observed: List[int] = []

    class _CountingRecorder:
        def record(self, *, category: BillableCategory, route: str, status_code: int, model_id: Optional[str]) -> None:
            observed.append(InFlightRequestsMiddleware.get_count())

    async def inner(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    stack = InFlightRequestsMiddleware(BillableRequestMetricsMiddleware(inner, recorder=_CountingRecorder()))
    assert TestClient(stack).post("/v1/chat/completions").status_code == 200

    assert observed == [1]
    assert InFlightRequestsMiddleware.get_count() == 0


def test_billable_middleware_is_registered_inside_the_in_flight_tracker():
    """Starlette makes the last-added middleware outermost, so the in-flight
    tracker must be registered after the billing middleware to wrap it."""
    from litellm.proxy.proxy_server import app as proxy_app

    classes = [middleware.cls for middleware in proxy_app.user_middleware]
    assert classes.index(InFlightRequestsMiddleware) < classes.index(BillableRequestMetricsMiddleware)


# ── gateway request sink (SGR) ────────────────────────────────────────────────


class FakeSink:
    def __init__(self) -> None:
        self.calls: List[dict] = []

    def record(self, *, category: BillableCategory, route: str, status_code: int) -> None:
        self.calls.append({"category": category, "route": route, "status_code": status_code})


def _make_sink_app(
    recorder: Optional[FakeRecorder],
    sink: Optional[FakeSink],
    status_code: int = 200,
    model_id: Optional[str] = None,
) -> Starlette:
    app = _make_app(None, status_code=status_code, model_id=model_id)
    app.user_middleware.clear()
    app.add_middleware(BillableRequestMetricsMiddleware, recorder=recorder, sink=sink)
    return app


def test_sink_records_on_2xx():
    sink = FakeSink()
    TestClient(_make_sink_app(None, sink, status_code=200, model_id="m-1")).post("/v1/chat/completions")
    assert sink.calls == [{"category": BillableCategory.LLM, "route": "/chat/completions", "status_code": 200}]


def test_varying_model_ids_fold_into_a_single_persisted_key():
    """
    The deployment that served a request reaches the middleware as the
    x-litellm-model-id header, and a caller has some say in which deployment
    that is. The SGR key is persisted, so it must not carry that dimension: a
    caller who could vary it could mint an unbounded number of table rows.
    """
    frozen_now: Final = datetime(2026, 3, 14, 12, 0, tzinfo=timezone.utc)
    accumulator = GatewayRequestAccumulator(clock=lambda: frozen_now)
    for model_id in ("deploy-1", "deploy-2", "deploy-3"):
        client = TestClient(_make_sink_app(None, accumulator, status_code=200, model_id=model_id))
        client.post("/v1/chat/completions")

    snapshot: Final = accumulator.drain()
    assert snapshot == {
        GatewayRequestKey(
            date=frozen_now.strftime("%Y-%m-%d"), category="llm", route="/chat/completions", status_code=200
        ): (GatewayRequestCounts(successful_requests=3, failed_requests=0))
    }


@pytest.mark.parametrize("status_code", [400, 429, 500, 503])
def test_sink_records_failures_that_billing_ignores(status_code: int):
    """SGR needs failed_requests, so the sink sees non-2xx. Billing must not."""
    sink, recorder = FakeSink(), FakeRecorder()
    TestClient(_make_sink_app(recorder, sink, status_code=status_code)).post("/v1/chat/completions")
    assert [call["status_code"] for call in sink.calls] == [status_code]
    assert recorder.calls == []


def test_sink_runs_when_billing_recorder_is_absent():
    """The OSS case. Billing is license-gated; the SGR dashboard is not, so an
    absent recorder must not switch off the sink."""
    sink = FakeSink()
    TestClient(_make_sink_app(None, sink, status_code=200)).post("/v1/chat/completions")
    assert len(sink.calls) == 1


def test_billing_recorder_still_2xx_only_when_sink_present():
    sink, recorder = FakeSink(), FakeRecorder()
    client = TestClient(_make_sink_app(recorder, sink, status_code=200))
    client.post("/v1/chat/completions")
    assert len(recorder.calls) == 1
    assert len(sink.calls) == 1


def _relay_app(sink: FakeSink, path: str, *, rewrites_the_path: bool) -> Starlette:
    async def relay(request: Request) -> Response:
        if rewrites_the_path:
            mark_model_group_relay(request)
        return JSONResponse({}, status_code=200)

    app: Final = Starlette(routes=[Route(path, relay, methods=["POST"])])
    app.add_middleware(BillableRequestMetricsMiddleware, sink=sink)
    return app


@pytest.mark.parametrize(
    "path, rewrites_the_path, recorded_routes",
    [
        ("/azure/openai/files", True, ["/azure"]),
        ("/azure/openai/files", False, []),
        ("/key/generate", True, []),
        ("/v1/files", True, []),
    ],
)
def test_a_management_path_counts_only_when_a_model_group_relay_rewrote_it(
    path: str, rewrites_the_path: bool, recorded_routes: list[str]
) -> None:
    sink: Final = FakeSink()
    TestClient(_relay_app(sink, path, rewrites_the_path=rewrites_the_path)).post(path)
    assert [call["route"] for call in sink.calls] == recorded_routes


def test_sink_ignores_non_billable_paths():
    sink = FakeSink()
    TestClient(_make_sink_app(None, sink, status_code=200)).post("/health")
    assert sink.calls == []


def test_sink_raising_does_not_fail_the_request_or_block_billing():
    class ExplodingSink:
        def record(self, *, category, route, status_code):
            raise RuntimeError("db gone")

    recorder = FakeRecorder()
    app = _make_app(None, status_code=200)
    app.user_middleware.clear()
    app.add_middleware(BillableRequestMetricsMiddleware, recorder=recorder, sink=ExplodingSink())
    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == 200
    assert len(recorder.calls) == 1


def test_passthrough_only_when_both_recorder_and_sink_are_none():
    response = TestClient(_make_sink_app(None, None, status_code=200)).post("/v1/chat/completions")
    assert response.status_code == 200


def test_sink_factory_not_called_at_init():
    calls = []

    def factory():
        calls.append(1)
        return FakeSink()

    BillableRequestMetricsMiddleware(_make_app(None), sink_factory=factory)
    assert calls == []


def test_sink_factory_resolved_once_across_requests():
    sink = FakeSink()
    calls = []

    def factory():
        calls.append(1)
        return sink

    app = _make_app(None, status_code=200)
    app.user_middleware.clear()
    app.add_middleware(BillableRequestMetricsMiddleware, sink_factory=factory)
    client = TestClient(app)
    client.post("/v1/chat/completions")
    client.post("/v1/chat/completions")
    assert calls == [1]
    assert len(sink.calls) == 2
