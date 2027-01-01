import json
import struct
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final

import httpx
import pytest
import redis
import respx
import websockets

import litellm
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from litellm.llms.soniox.common_utils import SonioxException
from litellm.realtime_api.main import realtime_health_check
from litellm.types.decisions import OpenAIDecisionResponse
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    EmbeddingResponse,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    TextCompletionResponse,
    TranscriptionResponse,
)
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_sse_response,
    openai_text_completion_response,
)
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service

API_KEY: Final = "test-api-key"
BEARER: Final = MappingProxyType({"authorization": " ".join(("Bearer", API_KEY))})
BEARER_TITLE: Final = MappingProxyType({"Authorization": BEARER["authorization"]})
MESSAGES: Final = ({"role": "user", "content": "hi"},)
TOOLS: Final = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
)
AUDIO: Final = ("speech.wav", b"RIFF-sdk-matrix-WAVE", "audio/wav")
QUESTIONS: Final = ({"type": "predicate", "name": "defect", "instructions": "Is this a defect?"},)
ERROR_CLASSES: Final = MappingProxyType(
    {
        401: litellm.exceptions.AuthenticationError,
        429: litellm.exceptions.RateLimitError,
        500: litellm.exceptions.InternalServerError,
    }
)

PROVIDERS: Final = frozenset(
    {
        "pg_vector",
        "pinstripes",
        "poe",
        "predibase",
        "prism",
        "publicai",
        "qwen_ai_platform",
        "qwencloud",
        "ragflow",
        "reducto",
        "refuseless",
        "reka",
        "resetdata",
        "sail",
        "sarvam",
        "scaledown",
        "scaleway",
        "scx-ai",
        "soniox",
        "strands_decider",
        "streamlake",
        "synthetic",
        "tencent",
        "tensormesh",
        "text-completion-inception",
        "topaz",
        "transcribe",
        "triton",
        "typesafe",
        "v0",
        "valkey",
        "vispark",
        "volcengine",
        "wally",
        "wandb",
        "xiaomi_mimo",
        "xinference",
        "zai",
        "zerogpu",
        "zoom_ai",
    }
)


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.delenv("XINFERENCE_API_BASE", raising=False)
    monkeypatch.delenv("PREDIBASE_TENANT_ID", raising=False)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(host="huggingface.co").mock(return_value=httpx.Response(404, json={}))
        yield router


def _json_body(request: httpx.Request) -> object:
    return json.loads(request.content)


def _headers(request: httpx.Request, expected: Mapping[str, str]) -> dict[str, str | None]:
    return {name: request.headers.get(name) for name in expected}


def _tool_call_reply() -> dict[str, object]:
    reply: Final = openai_chat_response()
    return {
        **reply,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }


def _error_reply(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": f"upstream status {status}", "type": "upstream"}})


@dataclass(frozen=True)
class ChatCase:
    provider: str
    url: str
    tools: bool
    model: str = "test-model"
    token_param: str | None = "max_tokens"
    api_base: str | None = None
    error_attempts: int = 1

    @property
    def wire_model(self) -> str:
        return self.model.rsplit("/", 1)[-1]

    def kwargs(self, **overrides: object) -> dict[str, object]:
        base: Final = {} if self.api_base is None else {"api_base": self.api_base}
        tokens: Final = {} if self.token_param is None else {"max_tokens": 7}
        return {
            "model": f"{self.provider}/{self.model}",
            "messages": [dict(message) for message in MESSAGES],
            "api_key": API_KEY,
            **base,
            **tokens,
            **overrides,
        }

    def expected_body(self, **extra: object) -> dict[str, object]:
        tokens: Final = {} if self.token_param is None else {self.token_param: 7}
        return {"model": self.wire_model, "messages": [dict(message) for message in MESSAGES], **tokens, **extra}


CHAT_CASES: Final = (
    ChatCase("pinstripes", "https://pinstripes.io/v1/chat/completions", tools=False),
    ChatCase("poe", "https://api.poe.com/v1/chat/completions", tools=False),
    ChatCase("prism", "https://api.prisminference.com/v1/chat/completions", tools=False),
    ChatCase("publicai", "https://api.publicai.co/v1/chat/completions", tools=False),
    ChatCase(
        "qwen_ai_platform", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", tools=True
    ),
    ChatCase("qwencloud", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions", tools=True),
    ChatCase(
        "ragflow",
        "https://ragflow.test/api/v1/chats_openai/chat-1/chat/completions",
        tools=True,
        model="chat/chat-1/gpt-4o",
        api_base="https://ragflow.test",
    ),
    ChatCase("refuseless", "https://api.refuseless.com/v1/chat/completions", tools=False),
    ChatCase("reka", "https://api.reka.ai/v1/chat/completions", tools=False),
    ChatCase("resetdata", "https://api.resetdata.ai/api/v1/chat/completions", tools=False),
    ChatCase("sail", "https://api.sailresearch.com/v1/chat/completions", tools=True),
    ChatCase("sarvam", "https://api.sarvam.ai/v2/chat/completions", tools=False),
    ChatCase("scaleway", "https://api.scaleway.ai/v1/chat/completions", tools=False),
    ChatCase("scx-ai", "https://api.scx.ai/v1/chat/completions", tools=False),
    ChatCase(
        "streamlake",
        "https://vanchin.streamlake.ai/api/gateway/v1/endpoints/chat/completions",
        tools=True,
        token_param="max_completion_tokens",
    ),
    ChatCase("synthetic", "https://api.synthetic.new/openai/v1/chat/completions", tools=False),
    ChatCase("tencent", "https://tokenhub-intl.tencentcloudmaas.com/v1/chat/completions", tools=True),
    ChatCase("tensormesh", "https://serverless.tensormesh.ai/v1/chat/completions", tools=False),
    ChatCase("v0", "https://api.v0.dev/v1/chat/completions", tools=True, token_param=None, error_attempts=3),
    ChatCase("vispark", "https://api.lab.vispark.in/v1/chat/completions", tools=False),
    ChatCase("volcengine", "https://ark.cn-beijing.volces.com/api/v3/chat/completions", tools=True),
    ChatCase("wally", "https://inference.runanywhere.ai/v1/chat/completions", tools=True),
    ChatCase("wandb", "https://api.inference.wandb.ai/v1/chat/completions", tools=True),
    ChatCase(
        "xinference", "https://xinference.test/v1/chat/completions", tools=True, api_base="https://xinference.test/v1"
    ),
    ChatCase("xiaomi_mimo", "https://api.xiaomimimo.com/v1/chat/completions", tools=False),
    ChatCase("zai", "https://api.z.ai/api/paas/v4/chat/completions", tools=True, error_attempts=3),
    ChatCase("zerogpu", "https://api.zerogpu.ai/v1/chat/completions", tools=False),
)
CHAT_PARAMS: Final = tuple(pytest.param(case, id=case.provider) for case in CHAT_CASES)


@pytest.mark.parametrize("case", CHAT_PARAMS)
def test_chat_completion_sends_provider_request_and_parses_reply(
    case: ChatCase, upstream: respx.MockRouter
) -> None:
    route: Final = upstream.post(case.url).mock(return_value=httpx.Response(200, json=openai_chat_response()))

    response: Final = litellm.completion(**case.kwargs())

    assert route.call_count == 1
    request: Final = route.calls.last.request
    assert _headers(request, BEARER) == dict(BEARER)
    assert _json_body(request) == case.expected_body()
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from fake upstream"
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (10, 5)


@pytest.mark.parametrize("case", CHAT_PARAMS)
def test_chat_completion_sync_stream_yields_chunks(case: ChatCase, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=openai_sse_response(tokens=("hel", "lo", "!")))

    chunks: Final = tuple(litellm.completion(**case.kwargs(stream=True)))

    assert all(isinstance(chunk, ModelResponseStream) for chunk in chunks)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "hello!"
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1] == "stop"
    assert _json_body(route.calls.last.request) == case.expected_body(stream=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CHAT_PARAMS)
async def test_chat_completion_async_stream_yields_chunks(case: ChatCase, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=openai_sse_response(tokens=("as", "ync")))

    stream: Final = await litellm.acompletion(**case.kwargs(stream=True))
    chunks: Final = [chunk async for chunk in stream]

    assert all(isinstance(chunk, ModelResponseStream) for chunk in chunks)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "async"
    assert _json_body(route.calls.last.request) == case.expected_body(stream=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CHAT_PARAMS)
async def test_chat_acompletion_parses_reply(case: ChatCase, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=httpx.Response(200, json=openai_chat_response()))

    response: Final = await litellm.acompletion(**case.kwargs())

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from fake upstream"
    assert _json_body(route.calls.last.request) == case.expected_body()


@pytest.mark.parametrize("case", CHAT_PARAMS)
def test_chat_completion_tool_calls_follow_provider_support(case: ChatCase, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=httpx.Response(200, json=_tool_call_reply()))
    tools: Final = [dict(tool) for tool in TOOLS]

    if not case.tools:
        with pytest.raises(litellm.exceptions.UnsupportedParamsError, match="tools"):
            litellm.completion(**case.kwargs(tools=tools))
        assert route.call_count == 0
        return

    response: Final = litellm.completion(**case.kwargs(tools=tools))

    assert _json_body(route.calls.last.request) == case.expected_body(tools=tools)
    assert isinstance(response, ModelResponse)
    assert response.choices[0].finish_reason == "tool_calls"
    tool_calls: Final = response.choices[0].message.tool_calls or []
    assert [(call.id, call.function.name, json.loads(call.function.arguments)) for call in tool_calls] == [
        ("call_1", "get_weather", {"city": "Paris"})
    ]


@pytest.mark.parametrize("status", (401, 429, 500))
@pytest.mark.parametrize("case", CHAT_PARAMS)
def test_chat_completion_maps_http_errors(case: ChatCase, status: int, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=_error_reply(status))

    with pytest.raises(ERROR_CLASSES[status]) as raised:
        litellm.completion(**case.kwargs(max_retries=0))

    assert type(raised.value) is ERROR_CLASSES[status]
    assert raised.value.status_code == status
    assert raised.value.llm_provider == case.provider
    assert route.call_count == (1 if status == 401 else case.error_attempts)


def _image_reply() -> httpx.Response:
    return httpx.Response(200, json={"created": 1700000000, "data": [{"url": "https://images.test/cat.png"}]})


def _rerank_reply() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "rerank-1",
            "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
            "usage": {"total_tokens": 5},
        },
    )


def _decision_reply(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "answers": {"defect": {"type": "noul", "noul": 0.78}},
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
    )


def _assert_embedding(response: object) -> None:
    assert isinstance(response, EmbeddingResponse)
    assert [item["embedding"] for item in response.data] == [[0.1, 0.2, 0.3]]


def _assert_image_url(response: object) -> None:
    assert isinstance(response, ImageResponse)
    assert [(image.url, image.b64_json) for image in response.data or []] == [("https://images.test/cat.png", None)]


def _assert_rerank(response: object) -> None:
    assert isinstance(response, RerankResponse)
    assert [(result["index"], result["relevance_score"]) for result in response.results or []] == [(1, 0.9), (0, 0.1)]


def _assert_decision(model: str) -> Callable[[object], None]:
    def check(response: object) -> None:
        assert isinstance(response, OpenAIDecisionResponse)
        assert response.model == model
        assert [(answer.type, answer.name, answer.probability) for answer in response.answers] == [
            ("predicate", "defect", 0.78)
        ]
        assert (response.usage.input_tokens, response.usage.output_tokens) == (3, 1)

    return check


def _assert_transcription(text: str) -> Callable[[object], None]:
    def check(response: object) -> None:
        assert isinstance(response, TranscriptionResponse)
        assert response.text == text

    return check


def _assert_text_completion(response: object) -> None:
    assert isinstance(response, TextCompletionResponse)
    assert [choice.text for choice in response.choices] == ["completed text"]


def _assert_chat_content(content: str) -> Callable[[object], None]:
    def check(response: object) -> None:
        assert isinstance(response, ModelResponse)
        assert response.choices[0].message.content == content

    return check


def _assert_topaz_image(response: object) -> None:
    assert isinstance(response, ImageResponse)
    assert [image.b64_json for image in response.data or []] == ["ZW5oYW5jZWQtYnl0ZXM="]


def _assert_search_page(response: object) -> None:
    assert response == {
        "object": "vector_store.search_results.page",
        "search_query": "what is litellm",
        "data": [
            {
                "file_id": "file-1",
                "filename": "notes.txt",
                "score": 0.9,
                "attributes": {},
                "content": [{"type": "text", "text": "litellm is a gateway"}],
            }
        ],
    }


def _assert_ragflow_dataset(response: object) -> None:
    assert isinstance(response, Mapping)
    assert (response["id"], response["object"], response["name"], response["created_at"]) == (
        "dataset-1",
        "vector_store",
        "knowledge",
        1700000000,
    )


@dataclass(frozen=True)
class EndpointCase:
    name: str
    provider: str
    url: str
    reply: Callable[[], httpx.Response]
    call: Callable[[], object]
    acall: Callable[[], Awaitable[object]]
    check_response: Callable[[object], None]
    headers: Mapping[str, str] = BEARER
    json_body: object = None
    multipart_parts: tuple[bytes, ...] = ()
    error_attempts: int = 1
    async_json_body: object = None
    async_finding: str | None = None


def _chat(model: str, **kwargs: object) -> Callable[[], object]:
    return lambda: litellm.completion(model=model, messages=[dict(m) for m in MESSAGES], api_key=API_KEY, **kwargs)


def _achat(model: str, **kwargs: object) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.acompletion(model=model, messages=[dict(m) for m in MESSAGES], api_key=API_KEY, **kwargs)


TRITON_GENERATE: Final = "https://triton.test/v2/models/llama/generate"
TRITON_INFER: Final = "https://triton.test/v2/models/llama/infer"
TRITON_EMBED: Final = "https://triton.test/v2/models/embedder/infer"
PREDIBASE_URL: Final = "https://serving.app.predibase.com/tenant-1/deployments/v2/llms/llama-3/generate"
PREDIBASE_REPLY: Final = MappingProxyType(
    {"generated_text": "hello predibase", "details": {"finish_reason": "stop", "generated_tokens": 2}}
)
SEARCH_REPLY: Final = MappingProxyType(
    {
        "object": "vector_store.search_results.page",
        "search_query": "what is litellm",
        "data": [
            {
                "file_id": "file-1",
                "filename": "notes.txt",
                "score": 0.9,
                "attributes": {},
                "content": [{"type": "text", "text": "litellm is a gateway"}],
            }
        ],
    }
)
TRITON_INFER_REPLY: Final = MappingProxyType(
    {
        "model_name": "llama",
        "outputs": [{"name": "text_output", "datatype": "BYTES", "shape": [1], "data": ["hello infer"]}],
    }
)
TRITON_EMBED_REPLY: Final = MappingProxyType(
    {
        "model_name": "embedder",
        "outputs": [{"name": "embedding", "shape": [1, 3], "datatype": "FP32", "data": [0.1, 0.2, 0.3]}],
    }
)


def _embed(model: str, **kwargs: object) -> Callable[[], object]:
    return lambda: litellm.embedding(model=model, input=["hi"], api_key=API_KEY, **kwargs)


def _aembed(model: str, **kwargs: object) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.aembedding(model=model, input=["hi"], api_key=API_KEY, **kwargs)


def _image(model: str, **kwargs: object) -> Callable[[], object]:
    return lambda: litellm.image_generation(model=model, prompt="a cat", api_key=API_KEY, **kwargs)


def _aimage(model: str, **kwargs: object) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.aimage_generation(model=model, prompt="a cat", api_key=API_KEY, **kwargs)


def _rerank(model: str) -> Callable[[], object]:
    return lambda: litellm.rerank(model=model, query="q", documents=["a", "b"], api_key=API_KEY)


def _arerank(model: str) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.arerank(model=model, query="q", documents=["a", "b"], api_key=API_KEY)


def _transcribe(model: str) -> Callable[[], object]:
    return lambda: litellm.transcription(model=model, file=AUDIO, api_key=API_KEY)


def _atranscribe(model: str) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.atranscription(model=model, file=AUDIO, api_key=API_KEY)


def _decide(model: str, **kwargs: object) -> Callable[[], object]:
    return lambda: litellm.decisions(
        model=model, input="ticket", questions=[dict(q) for q in QUESTIONS], api_key=API_KEY, **kwargs
    )


def _adecide(model: str, **kwargs: object) -> Callable[[], Awaitable[object]]:
    return lambda: litellm.adecisions(
        model=model, input="ticket", questions=[dict(q) for q in QUESTIONS], api_key=API_KEY, **kwargs
    )


DECISION_BODY: Final = MappingProxyType(
    {"state": "ticket", "questions": {"defect": {"type": "noul", "instructions": "Is this a defect?"}}}
)

ENDPOINT_CASES: Final = (
    EndpointCase(
        name="pg_vector-search",
        provider="pg_vector",
        url="https://pgvector.test/v1/vector_stores/vs_1/search",
        reply=lambda: httpx.Response(200, json=dict(SEARCH_REPLY)),
        call=lambda: litellm.vector_stores.search(
            vector_store_id="vs_1",
            query="what is litellm",
            custom_llm_provider="pg_vector",
            api_base="https://pgvector.test",
            api_key=API_KEY,
        ),
        acall=lambda: litellm.vector_stores.asearch(
            vector_store_id="vs_1",
            query="what is litellm",
            custom_llm_provider="pg_vector",
            api_base="https://pgvector.test",
            api_key=API_KEY,
        ),
        check_response=_assert_search_page,
        json_body={
            "query": "what is litellm",
            "filters": None,
            "max_num_results": None,
            "ranking_options": None,
            "rewrite_query": None,
        },
    ),
    EndpointCase(
        name="predibase-generate",
        provider="predibase",
        url=PREDIBASE_URL,
        reply=lambda: httpx.Response(200, json=dict(PREDIBASE_REPLY)),
        call=_chat("predibase/llama-3", max_tokens=9),
        acall=_achat("predibase/llama-3", max_tokens=9),
        check_response=_assert_chat_content("hello predibase"),
        json_body={"inputs": "hi", "parameters": {"details": True, "max_new_tokens": 9, "return_full_text": False}},
    ),
    EndpointCase(
        name="qwencloud-embedding",
        provider="qwencloud",
        url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1/embeddings",
        reply=lambda: httpx.Response(200, json=openai_embedding_response()),
        call=_embed("qwencloud/text-embedding-v4"),
        acall=_aembed("qwencloud/text-embedding-v4"),
        check_response=_assert_embedding,
        json_body={"model": "text-embedding-v4", "input": ["hi"]},
    ),
    EndpointCase(
        name="qwencloud-rerank",
        provider="qwencloud",
        url="https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks",
        reply=_rerank_reply,
        call=_rerank("qwencloud/gte-rerank-v2"),
        acall=_arerank("qwencloud/gte-rerank-v2"),
        check_response=_assert_rerank,
        json_body={"model": "gte-rerank-v2", "query": "q", "documents": ["a", "b"], "return_documents": True},
        async_json_body={"model": "gte-rerank-v2", "query": "q", "documents": ["a", "b"]},
    ),
    EndpointCase(
        name="qwen_ai_platform-embedding",
        provider="qwen_ai_platform",
        url="https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings",
        reply=lambda: httpx.Response(200, json=openai_embedding_response()),
        call=_embed("qwen_ai_platform/text-embedding-v4"),
        acall=_aembed("qwen_ai_platform/text-embedding-v4"),
        check_response=_assert_embedding,
        json_body={"model": "text-embedding-v4", "input": ["hi"]},
    ),
    EndpointCase(
        name="ragflow-dataset-create",
        provider="ragflow",
        url="https://ragflow.test/api/v1/datasets",
        reply=lambda: httpx.Response(
            200, json={"code": 0, "data": {"id": "dataset-1", "name": "knowledge", "create_time": 1700000000000}}
        ),
        call=lambda: litellm.vector_stores.create(
            name="knowledge", custom_llm_provider="ragflow", api_base="https://ragflow.test", api_key=API_KEY
        ),
        acall=lambda: litellm.vector_stores.acreate(
            name="knowledge", custom_llm_provider="ragflow", api_base="https://ragflow.test", api_key=API_KEY
        ),
        check_response=_assert_ragflow_dataset,
        json_body={"name": "knowledge", "chunk_method": "naive"},
    ),
    EndpointCase(
        name="scaledown-summarize",
        provider="scaledown",
        url="https://api.scaledown.xyz/summarization/abstractive",
        reply=lambda: httpx.Response(200, json={"summary": "short"}),
        call=_chat("scaledown/summarize"),
        acall=_achat("scaledown/summarize"),
        check_response=_assert_chat_content('{"summary":"short"}'),
        headers=MappingProxyType({"x-api-key": API_KEY}),
        json_body={"text": "hi"},
    ),
    EndpointCase(
        name="scaleway-rerank",
        provider="scaleway",
        url="https://api.scaleway.ai/v1/rerank",
        reply=_rerank_reply,
        call=_rerank("scaleway/bge-reranker"),
        acall=_arerank("scaleway/bge-reranker"),
        check_response=_assert_rerank,
        json_body={"model": "bge-reranker", "query": "q", "documents": ["a", "b"]},
    ),
    EndpointCase(
        name="strands_decider-decisions",
        provider="strands_decider",
        url="https://decider.test/v1/systemone",
        reply=lambda: _decision_reply("decider-1"),
        call=_decide("strands_decider/decider-1", api_base="https://decider.test"),
        acall=_adecide("strands_decider/decider-1", api_base="https://decider.test"),
        check_response=_assert_decision("decider-1"),
        json_body={"model": "decider-1", **DECISION_BODY},
    ),
    EndpointCase(
        name="typesafe-decisions",
        provider="typesafe",
        url="https://api.typesafe.ai/v1/systemone",
        reply=lambda: _decision_reply("jev-1.13.0"),
        call=_decide("typesafe/jev-1.13.0"),
        acall=_adecide("typesafe/jev-1.13.0"),
        check_response=_assert_decision("jev-1.13.0"),
        json_body={"model": "jev-1.13.0", **DECISION_BODY},
    ),
    EndpointCase(
        name="text-completion-inception-fim",
        provider="text-completion-inception",
        url="https://api.inceptionlabs.ai/v1/fim/completions",
        reply=lambda: httpx.Response(200, json=openai_text_completion_response()),
        call=lambda: litellm.text_completion(
            model="text-completion-inception/mercury-coder", prompt="def f(", api_key=API_KEY
        ),
        acall=lambda: litellm.atext_completion(
            model="text-completion-inception/mercury-coder", prompt="def f(", api_key=API_KEY
        ),
        check_response=_assert_text_completion,
        json_body={"model": "mercury-coder", "prompt": "def f("},
        error_attempts=3,
    ),
    EndpointCase(
        name="tencent-image-generation",
        provider="tencent",
        url="https://tokenhub-intl.tencentcloudmaas.com/v1/images/generations",
        reply=_image_reply,
        call=_image("tencent/hunyuan-image"),
        acall=_aimage("tencent/hunyuan-image"),
        check_response=_assert_image_url,
        json_body={"prompt": "a cat", "model": "hunyuan-image"},
        error_attempts=3,
    ),
    EndpointCase(
        name="triton-generate",
        provider="triton",
        url=TRITON_GENERATE,
        reply=lambda: httpx.Response(200, json={"model_name": "llama", "text_output": "hello triton"}),
        call=_chat("triton/llama", api_base=TRITON_GENERATE, max_tokens=5),
        acall=_achat("triton/llama", api_base=TRITON_GENERATE, max_tokens=5),
        check_response=_assert_chat_content("hello triton"),
        headers=MappingProxyType({"content-type": "application/json"}),
        json_body={"text_input": "hi", "parameters": {"max_tokens": 5}, "stream": False},
    ),
    EndpointCase(
        name="triton-infer",
        provider="triton",
        url=TRITON_INFER,
        reply=lambda: httpx.Response(200, json=dict(TRITON_INFER_REPLY)),
        call=_chat("triton/llama", api_base=TRITON_INFER, max_tokens=5),
        acall=_achat("triton/llama", api_base=TRITON_INFER, max_tokens=5),
        check_response=_assert_chat_content("hello infer"),
        headers=MappingProxyType({"content-type": "application/json"}),
        json_body={
            "inputs": [
                {"name": "text_input", "shape": [1], "datatype": "BYTES", "data": ["hi"]},
                {"name": "max_tokens", "shape": [1], "datatype": "INT32", "data": [5]},
            ]
        },
    ),
    EndpointCase(
        name="triton-embedding",
        provider="triton",
        url=TRITON_EMBED,
        reply=lambda: httpx.Response(200, json=dict(TRITON_EMBED_REPLY)),
        call=_embed("triton/embedder", api_base=TRITON_EMBED),
        acall=_aembed("triton/embedder", api_base=TRITON_EMBED),
        check_response=_assert_embedding,
        headers=MappingProxyType({}),
        json_body={"inputs": [{"name": "input_text", "shape": [1], "datatype": "BYTES", "data": ["hi"]}]},
    ),
    EndpointCase(
        name="volcengine-embedding",
        provider="volcengine",
        url="https://ark.cn-beijing.volces.com/api/v3/embeddings",
        reply=lambda: httpx.Response(200, json=openai_embedding_response()),
        call=_embed("volcengine/doubao-embedding"),
        acall=_aembed("volcengine/doubao-embedding"),
        check_response=_assert_embedding,
        json_body={"model": "doubao-embedding", "input": ["hi"]},
    ),
    EndpointCase(
        name="volcengine-image-generation",
        provider="volcengine",
        url="https://ark.cn-beijing.volces.com/api/v3/images/generations",
        reply=_image_reply,
        call=_image("volcengine/seedream-3-0"),
        acall=_aimage("volcengine/seedream-3-0"),
        check_response=_assert_image_url,
        json_body={"model": "seedream-3-0", "prompt": "a cat"},
        error_attempts=3,
    ),
    EndpointCase(
        name="xinference-embedding",
        provider="xinference",
        url="http://127.0.0.1:9997/v1/embeddings",
        reply=lambda: httpx.Response(200, json=openai_embedding_response()),
        call=_embed("xinference/bge"),
        acall=_aembed("xinference/bge"),
        check_response=_assert_embedding,
        json_body={"model": "bge", "input": ["hi"]},
        error_attempts=3,
    ),
    EndpointCase(
        name="xinference-image-generation",
        provider="xinference",
        url="https://xinference.test/v1/images/generations",
        reply=_image_reply,
        call=_image("xinference/sd", api_base="https://xinference.test/v1"),
        acall=_aimage("xinference/sd", api_base="https://xinference.test/v1"),
        check_response=_assert_image_url,
        json_body={"prompt": "a cat", "model": "sd"},
        error_attempts=3,
    ),
)

UNMAPPED_ERROR_CASES: Final = (
    EndpointCase(
        name="scaleway-transcription",
        provider="scaleway",
        url="https://api.scaleway.ai/v1/audio/transcriptions",
        reply=lambda: httpx.Response(200, json={"text": "hello scaleway"}),
        call=_transcribe("scaleway/whisper-large-v3"),
        acall=_atranscribe("scaleway/whisper-large-v3"),
        check_response=_assert_transcription("hello scaleway"),
        multipart_parts=(b'name="model"\r\n\r\nwhisper-large-v3', b'filename="speech.wav"', AUDIO[1]),
    ),
    EndpointCase(
        name="topaz-image-variation",
        provider="topaz",
        url="https://api.topazlabs.com/image/v1/enhance",
        reply=lambda: httpx.Response(200, content=b"enhanced-bytes", headers={"content-type": "image/jpeg"}),
        call=lambda: litellm.image_variation(model="topaz/Standard V2", image=b"\x89PNG-source", api_key=API_KEY),
        acall=lambda: litellm.aimage_variation(model="topaz/Standard V2", image=b"\x89PNG-source", api_key=API_KEY),
        check_response=_assert_topaz_image,
        headers=MappingProxyType({"x-api-key": API_KEY}),
        multipart_parts=(b'name="image"; filename="image.png"', b"\x89PNG-source"),
        async_finding="main finding: topaz aimage_variation raises TypeError, the async handler is called without api_key",
    ),
    EndpointCase(
        name="zoom_ai-transcription",
        provider="zoom_ai",
        url="https://api.zoom.us/v2/aiservices/scribe/transcribe",
        reply=lambda: httpx.Response(
            200, json={"result": {"text_display": "hello zoom", "language": "en-US"}, "duration_sec": 1.5}
        ),
        call=_transcribe("zoom_ai/zoom-scribe-en"),
        acall=_atranscribe("zoom_ai/zoom-scribe-en"),
        check_response=_assert_transcription("hello zoom"),
        multipart_parts=(b'{"model": "zoom-scribe-en", "language": "en-US"}', b'filename="speech.wav"', AUDIO[1]),
    ),
)

ALL_ENDPOINT_PARAMS: Final = tuple(pytest.param(case, id=case.name) for case in (*ENDPOINT_CASES, *UNMAPPED_ERROR_CASES))


@pytest.fixture
def predibase_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "predibase_tenant_id", "tenant-1")


ASYNC_ENDPOINT_PARAMS: Final = tuple(
    pytest.param(
        case,
        id=case.name,
        marks=() if case.async_finding is None else (pytest.mark.skip(reason=case.async_finding),),
    )
    for case in (*ENDPOINT_CASES, *UNMAPPED_ERROR_CASES)
)


def _assert_endpoint_request(case: EndpointCase, route: respx.Route, json_body: object) -> None:
    assert route.call_count == 1
    request: Final = route.calls.last.request
    assert _headers(request, case.headers) == dict(case.headers)
    if json_body is not None:
        assert _json_body(request) == json_body
    assert [part in request.content for part in case.multipart_parts] == [True] * len(case.multipart_parts)


@pytest.mark.usefixtures("predibase_tenant")
@pytest.mark.parametrize("case", ALL_ENDPOINT_PARAMS)
def test_provider_endpoint_sends_request_and_parses_reply(case: EndpointCase, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(side_effect=lambda _request: case.reply())

    response: Final = case.call()

    _assert_endpoint_request(case, route, case.json_body)
    case.check_response(response)


@pytest.mark.asyncio
@pytest.mark.usefixtures("predibase_tenant")
@pytest.mark.parametrize("case", ASYNC_ENDPOINT_PARAMS)
async def test_provider_endpoint_async_sends_request_and_parses_reply(
    case: EndpointCase, upstream: respx.MockRouter
) -> None:
    route: Final = upstream.post(case.url).mock(side_effect=lambda _request: case.reply())

    response: Final = await case.acall()

    _assert_endpoint_request(case, route, case.json_body if case.async_json_body is None else case.async_json_body)
    case.check_response(response)


@pytest.mark.usefixtures("predibase_tenant")
@pytest.mark.parametrize("status", (401, 429, 500))
@pytest.mark.parametrize("case", tuple(pytest.param(case, id=case.name) for case in ENDPOINT_CASES))
def test_provider_endpoint_maps_http_errors(case: EndpointCase, status: int, upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(case.url).mock(return_value=_error_reply(status))

    with pytest.raises(ERROR_CLASSES[status]) as raised:
        case.call()

    assert type(raised.value) is ERROR_CLASSES[status]
    assert raised.value.status_code == status
    assert route.call_count == (1 if status == 401 else case.error_attempts)


@pytest.mark.skip(reason="main finding: scaleway, topaz, and zoom_ai raise provider exceptions, not litellm.exceptions")
@pytest.mark.parametrize("status", (401, 429, 500))
@pytest.mark.parametrize("case", tuple(pytest.param(case, id=case.name) for case in UNMAPPED_ERROR_CASES))
def test_provider_endpoint_maps_http_errors_for_unmapped_routes(
    case: EndpointCase, status: int, upstream: respx.MockRouter
) -> None:
    upstream.post(case.url).mock(return_value=_error_reply(status))

    with pytest.raises(ERROR_CLASSES[status]) as raised:
        case.call()

    assert type(raised.value) is ERROR_CLASSES[status]


SONIOX_BASE: Final = "https://api.soniox.com/v1"


def _soniox_routes(router: respx.MockRouter) -> tuple[respx.Route, ...]:
    return (
        router.post(f"{SONIOX_BASE}/files").mock(return_value=httpx.Response(200, json={"id": "file-1"})),
        router.post(f"{SONIOX_BASE}/transcriptions").mock(return_value=httpx.Response(200, json={"id": "tx-1"})),
        router.get(f"{SONIOX_BASE}/transcriptions/tx-1").mock(
            return_value=httpx.Response(200, json={"status": "completed"})
        ),
        router.get(f"{SONIOX_BASE}/transcriptions/tx-1/transcript").mock(
            return_value=httpx.Response(200, json={"text": "hello soniox", "tokens": []})
        ),
        router.delete(f"{SONIOX_BASE}/transcriptions/tx-1").mock(return_value=httpx.Response(200, json={})),
        router.delete(f"{SONIOX_BASE}/files/file-1").mock(return_value=httpx.Response(200, json={})),
    )


def test_soniox_transcription_uploads_creates_polls_reads_and_cleans_up(upstream: respx.MockRouter) -> None:
    routes: Final = _soniox_routes(upstream)

    response: Final = litellm.transcription(model="soniox/stt-async-v4", file=AUDIO, api_key=API_KEY)

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "hello soniox"
    assert [route.call_count for route in routes] == [1, 1, 1, 1, 1, 1]
    assert [
        (call.request.method, str(call.request.url), call.request.headers.get("authorization"))
        for call in upstream.calls
        if call.request.url.host == "api.soniox.com"
    ] == [
        ("POST", f"{SONIOX_BASE}/files", BEARER["authorization"]),
        ("POST", f"{SONIOX_BASE}/transcriptions", BEARER["authorization"]),
        ("GET", f"{SONIOX_BASE}/transcriptions/tx-1", BEARER["authorization"]),
        ("GET", f"{SONIOX_BASE}/transcriptions/tx-1/transcript", BEARER["authorization"]),
        ("DELETE", f"{SONIOX_BASE}/transcriptions/tx-1", BEARER["authorization"]),
        ("DELETE", f"{SONIOX_BASE}/files/file-1", BEARER["authorization"]),
    ]
    assert AUDIO[1] in routes[0].calls.last.request.content
    assert _json_body(routes[1].calls.last.request) == {"model": "stt-async-v4", "file_id": "file-1"}


def test_soniox_transcription_with_audio_url_skips_upload(upstream: respx.MockRouter) -> None:
    routes: Final = _soniox_routes(upstream)

    response: Final = litellm.transcription(
        model="soniox/stt-async-v4", file=AUDIO, audio_url="https://audio.test/speech.wav", api_key=API_KEY
    )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "hello soniox"
    assert [route.call_count for route in routes] == [0, 1, 1, 1, 1, 0]
    assert _json_body(routes[1].calls.last.request) == {
        "model": "stt-async-v4",
        "audio_url": "https://audio.test/speech.wav",
    }


@pytest.mark.skip(reason="main finding: soniox transcription leaks MaskedHTTPStatusError instead of litellm.exceptions")
@pytest.mark.parametrize("status", (401, 429, 500))
def test_soniox_transcription_maps_http_errors(status: int, upstream: respx.MockRouter) -> None:
    upstream.post(f"{SONIOX_BASE}/transcriptions").mock(return_value=_error_reply(status))

    with pytest.raises(ERROR_CLASSES[status]):
        litellm.transcription(
            model="soniox/stt-async-v4", file=AUDIO, audio_url="https://audio.test/speech.wav", api_key=API_KEY
        )


@dataclass
class _FakeSonioxSocket:
    frames: tuple[str, ...]
    sent: list[str | bytes]  # mutable-ok: records what the client wrote to the socket

    async def __aenter__(self) -> "_FakeSonioxSocket":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    def __aiter__(self) -> AsyncIterator[str]:
        return self._frames()

    async def _frames(self) -> AsyncIterator[str]:
        for frame in self.frames:
            yield frame


@dataclass(frozen=True)
class _SonioxConnect:
    socket: _FakeSonioxSocket
    connections: list[tuple[str, Mapping[str, str]]]  # mutable-ok: records each websockets.connect call

    def __call__(self, url: str, *, additional_headers: Mapping[str, str], **_options: object) -> _FakeSonioxSocket:
        self.connections.append((url, dict(additional_headers)))
        return self.socket


def _fake_soniox_connect(monkeypatch: pytest.MonkeyPatch, frames: tuple[str, ...]) -> _SonioxConnect:
    connect: Final = _SonioxConnect(socket=_FakeSonioxSocket(frames=frames, sent=[]), connections=[])
    monkeypatch.setattr(websockets, "connect", connect)
    return connect


@pytest.mark.asyncio
async def test_soniox_realtime_health_check_streams_start_silence_and_end(monkeypatch: pytest.MonkeyPatch) -> None:
    connect: Final = _fake_soniox_connect(
        monkeypatch,
        (json.dumps({"tokens": [{"text": "hi", "is_final": True}]}), json.dumps({"tokens": [], "finished": True})),
    )

    healthy: Final = await realtime_health_check(model="stt-rt-v4", custom_llm_provider="soniox", api_key=API_KEY)

    assert healthy is True
    assert connect.connections == [("wss://stt-rt.soniox.com/transcribe-websocket", dict(BEARER_TITLE))]
    start, silence, end = connect.socket.sent
    assert isinstance(start, str)
    assert json.loads(start) == {
        "model": "stt-rt-v4",
        "audio_format": "pcm_s16le",
        "sample_rate": 24000,
        "num_channels": 1,
        "enable_endpoint_detection": True,
    }
    assert isinstance(silence, bytes) and len(silence) > 0 and set(silence) == {0}
    assert end == ""


@pytest.mark.asyncio
async def test_soniox_realtime_health_check_raises_on_error_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_soniox_connect(monkeypatch, (json.dumps({"error_code": 401, "error_message": "invalid key"}),))

    with pytest.raises(SonioxException) as raised:
        await realtime_health_check(model="stt-rt-v4", custom_llm_provider="soniox", api_key=API_KEY)

    assert raised.value.status_code == 401
    assert "invalid key" in str(raised.value)


@pytest.mark.asyncio
async def test_soniox_realtime_health_check_fails_when_stream_never_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_soniox_connect(monkeypatch, (json.dumps({"tokens": [{"text": "hi", "is_final": False}]}),))

    with pytest.raises(SonioxException) as raised:
        await realtime_health_check(model="stt-rt-v4", custom_llm_provider="soniox", api_key=API_KEY)

    assert raised.value.status_code == 502


@dataclass
class _FakeValkeyIndex:
    docs: tuple[SimpleNamespace, ...]
    searches: list[tuple[str, Mapping[str, object]]]  # mutable-ok: records each FT.SEARCH issued

    def search(self, query: object, query_params: Mapping[str, object]) -> SimpleNamespace:
        self.searches.append((str(getattr(query, "query_string")()), dict(query_params)))
        return SimpleNamespace(docs=list(self.docs))


@dataclass
class _FakeValkeyClient:
    index: _FakeValkeyIndex
    urls: list[str]  # mutable-ok: records each connection URL
    index_names: list[str]  # mutable-ok: records each FT index addressed

    def from_url(self, url: str, **_options: object) -> "_FakeValkeyClient":
        self.urls.append(url)
        return self

    def ft(self, index_name: str) -> _FakeValkeyIndex:
        self.index_names.append(index_name)
        return self.index

    def close(self) -> None:
        return None


def test_valkey_vector_store_search_embeds_query_and_runs_knn(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    client: Final = _FakeValkeyClient(
        index=_FakeValkeyIndex(
            docs=(SimpleNamespace(id="doc:1", vector_distance="0.25", text="valkey hit"),), searches=[]
        ),
        urls=[],
        index_names=[],
    )
    monkeypatch.setattr(redis, "Redis", client)
    embeddings: Final = upstream.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(200, json=openai_embedding_response(embedding=(0.5, 0.5)))
    )

    response: Final = litellm.vector_stores.search(
        vector_store_id="docs-index",
        query="what is litellm",
        custom_llm_provider="valkey",
        litellm_embedding_model="openai/text-embedding-3-small",
        litellm_embedding_config={"api_key": API_KEY},
        valkey_host="valkey.test",
        max_num_results=3,
    )

    assert _json_body(embeddings.calls.last.request) == {"model": "text-embedding-3-small", "input": ["what is litellm"]}
    assert _headers(embeddings.calls.last.request, BEARER) == dict(BEARER)
    assert client.urls == ["redis://valkey.test:6379"]
    assert client.index_names == ["docs-index"]
    assert client.index.searches == [
        ("*=>[KNN 3 @embedding $vec AS vector_distance]", {"vec": struct.pack("<2f", 0.5, 0.5)})
    ]
    assert response == {
        "object": "vector_store.search_results.page",
        "search_query": "what is litellm",
        "data": [
            {
                "score": 0.75,
                "content": [{"text": "valkey hit", "type": "text"}],
                "file_id": "doc:1",
                "filename": "doc:1",
            }
        ],
    }


REDUCTO_REPLY: Final = MappingProxyType(
    {
        "job_id": "job-1",
        "usage": {"num_pages": 1, "credits": 2},
        "result": {
            "chunks": [
                {
                    "content": "hello reducto",
                    "blocks": [{"content": "hello reducto", "bbox": {"page": 1}, "kind": "text"}],
                }
            ]
        },
    }
)


@pytest.mark.requires_rust_extension
def test_reducto_ocr_posts_parse_and_maps_pages() -> None:
    with recording_service() as server:
        server.enqueue(ResponseSpec(body=dict(REDUCTO_REPLY)))
        response: Final = litellm.ocr(
            model="reducto/parse-v3",
            document={"type": "document_url", "document_url": "reducto://doc.pdf"},
            api_key=API_KEY,
            api_base=server.base_url,
        )
        requests: Final = tuple(server.requests)

    assert [(request.method, request.path, request.body) for request in requests] == [
        ("POST", "/parse", {"input": "reducto://doc.pdf"})
    ]
    assert requests[0].headers["authorization"] == BEARER["authorization"]
    assert isinstance(response, OCRResponse)
    assert response.model == "parse-v3"
    assert [(page.index, page.markdown) for page in response.pages] == [(0, "hello reducto")]
    assert response.usage_info is not None
    assert (response.usage_info.pages_processed, response.usage_info.credits) == (1, 2.0)


@pytest.mark.requires_rust_extension
@pytest.mark.parametrize("status", (401, 429, 500))
def test_reducto_ocr_maps_http_errors(status: int) -> None:
    with recording_service() as server:
        server.enqueue(ResponseSpec(body={"error": f"upstream status {status}"}, status=status))
        with pytest.raises(ERROR_CLASSES[status]) as raised:
            litellm.ocr(
                model="reducto/parse-v3",
                document={"type": "document_url", "document_url": "reducto://doc.pdf"},
                api_key=API_KEY,
                api_base=server.base_url,
            )
        attempts: Final = len(server.requests)

    assert type(raised.value) is ERROR_CLASSES[status]
    assert attempts == 1


def test_triton_generate_stream_yields_chunks(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{TRITON_GENERATE}_stream").mock(
        return_value=httpx.Response(
            200,
            content=b'data: {"text_output":"hel"}\n\ndata: {"text_output":"lo"}\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )

    chunks: Final = tuple(
        litellm.completion(
            model="triton/llama",
            messages=[dict(m) for m in MESSAGES],
            api_base=TRITON_GENERATE,
            stream=True,
            max_tokens=5,
            api_key=API_KEY,
        )
    )

    assert _json_body(route.calls.last.request) == {
        "text_input": "hi",
        "parameters": {"max_tokens": 5},
        "stream": True,
    }
    assert all(isinstance(chunk, ModelResponseStream) for chunk in chunks)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "hello"


def test_ragflow_agent_model_routes_to_agent_endpoint(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post("https://ragflow.test/api/v1/agents_openai/agent-1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_chat_response())
    )

    response: Final = litellm.completion(
        model="ragflow/agent/agent-1/gpt-4o",
        messages=[dict(m) for m in MESSAGES],
        api_base="https://ragflow.test",
        api_key=API_KEY,
    )

    assert _json_body(route.calls.last.request) == {"model": "gpt-4o", "messages": [dict(m) for m in MESSAGES]}
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from fake upstream"


@pytest.mark.parametrize(
    ("model", "kwargs", "error", "message"),
    (
        pytest.param("ragflow/test-model", {}, litellm.exceptions.BadRequestError, "ragflow", id="ragflow-format"),
        pytest.param(
            "scaledown/test-model", {}, litellm.exceptions.BadRequestError, "test-model", id="scaledown-operation"
        ),
        pytest.param(
            "v0/v0-1.5-md", {"max_tokens": 7}, litellm.exceptions.UnsupportedParamsError, "max_tokens", id="v0-params"
        ),
        pytest.param("triton/llama", {}, litellm.exceptions.APIConnectionError, "api_base", id="triton-api-base"),
        pytest.param(
            "predibase/llama-3", {}, litellm.exceptions.APIConnectionError, "Tenant ID", id="predibase-tenant"
        ),
    ),
)
def test_provider_rejects_incomplete_requests_before_sending(
    model: str,
    kwargs: Mapping[str, object],
    error: type[Exception],
    message: str,
    upstream: respx.MockRouter,
) -> None:
    catch_all: Final = upstream.route(host__regex=r"^(?!huggingface\.co$)").mock(return_value=httpx.Response(200))

    with pytest.raises(error, match=message):
        litellm.completion(
            model=model, messages=[dict(m) for m in MESSAGES], api_key=API_KEY, api_base=None, **kwargs
        )

    assert catch_all.call_count == 0


@pytest.mark.skip(reason="main finding: predibase ignores the documented tenant_id kwarg, only predibase_tenant_id works")
def test_predibase_tenant_id_kwarg_is_used(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(PREDIBASE_URL).mock(return_value=httpx.Response(200, json=dict(PREDIBASE_REPLY)))

    litellm.completion(
        model="predibase/llama-3", messages=[dict(m) for m in MESSAGES], tenant_id="tenant-1", api_key=API_KEY
    )

    assert route.call_count == 1


def test_predibase_tenant_from_kwarg_alias(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(PREDIBASE_URL).mock(return_value=httpx.Response(200, json=dict(PREDIBASE_REPLY)))

    response: Final = litellm.completion(
        model="predibase/llama-3",
        messages=[dict(m) for m in MESSAGES],
        predibase_tenant_id="tenant-1",
        api_key=API_KEY,
    )

    assert route.call_count == 1
    assert _headers(route.calls.last.request, BEARER) == dict(BEARER)
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello predibase"


@pytest.mark.skip(
    reason="main finding: xinference chat ignores its local default base and XINFERENCE_API_BASE, so it posts the "
    "caller's key to api.openai.com"
)
def test_xinference_chat_uses_xinference_api_base_env(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    monkeypatch.setenv("XINFERENCE_API_BASE", "https://xinference-env.test/v1")
    route: Final = upstream.post("https://xinference-env.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openai_chat_response())
    )

    litellm.completion(model="xinference/qwen", messages=[dict(m) for m in MESSAGES], api_key=API_KEY)

    assert route.call_count == 1


@pytest.mark.skip(
    reason="main finding: transcribe is an enum and cost-map entry only, transcription raises UnsupportedEndpointError"
)
def test_transcribe_transcription_returns_transcript(upstream: respx.MockRouter) -> None:
    upstream.post(host__regex=r"transcribe\..*\.amazonaws\.com").mock(
        return_value=httpx.Response(200, json={"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED"}})
    )

    response: Final = litellm.transcription(model="transcribe/StartTranscriptionJob", file=AUDIO, api_key=API_KEY)

    assert isinstance(response, TranscriptionResponse)


def test_transcribe_transcription_is_rejected_on_main(upstream: respx.MockRouter) -> None:
    catch_all: Final = upstream.route().mock(return_value=httpx.Response(200))

    with pytest.raises(litellm.exceptions.UnsupportedEndpointError, match="does not support audio transcription"):
        litellm.transcription(model="transcribe/StartTranscriptionJob", file=AUDIO, api_key=API_KEY)

    assert catch_all.call_count == 0
