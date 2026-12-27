import importlib
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Final

import httpx2 as httpx
import pytest
from openai import OpenAI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import litellm
from litellm.integrations.opentelemetry import RAW_REQUEST_SPAN_NAME, OpenTelemetry, OpenTelemetryConfig
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai import embedding_response
from litellm.llms.openai.embedding_response import embedding_response_dict


def _sdk_parse(content: bytes) -> dict[str, object]:
    transport: Final = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=content, headers={"content-type": "application/json"})
    )
    with OpenAI(api_key="unused", http_client=httpx.Client(transport=transport)) as client, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return client.embeddings.with_raw_response.create(
            input="unused", model="unused", encoding_format="float"
        ).parse().model_dump()


def _body(*embeddings: object, **extra: object) -> bytes:
    return json.dumps(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": index, "embedding": embedding}
                for index, embedding in enumerate(embeddings)
            ],
            **extra,
        }
    ).encode()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            _body([0.25, -1.5, 3e-7], [1.0, 2.0, 3.0], usage={"prompt_tokens": 9, "total_tokens": 9}), id="floats"
        ),
        pytest.param(_body([1, 2.5, 0], usage={"prompt_tokens": 1, "total_tokens": 1}), id="integers-become-floats"),
        pytest.param(_body([0.5, "0.25", None, True, [1]]), id="values-that-are-not-numbers"),
        pytest.param(_body("AACAPwAAAEA="), id="base64-vector"),
        pytest.param(_body([0.5], "AACAPw=="), id="mixed-float-and-base64"),
        pytest.param(_body([]), id="empty-vector"),
        pytest.param(_body(), id="no-items"),
        pytest.param(_body([0.5], usage=None, provider_field={"nested": [1, 2]}), id="unknown-top-level-field"),
        pytest.param(
            json.dumps({"data": [{"embedding": [0.5], "index": 0, "sparse": {"1": 0.5}}], "model": None}).encode(),
            id="missing-and-extra-item-fields",
        ),
        pytest.param(json.dumps({"data": [[0.5], {"index": 0}]}).encode(), id="items-without-a-vector"),
        pytest.param(json.dumps({"data": None}).encode(), id="data-is-null"),
        pytest.param(json.dumps({"error": {"message": "overloaded"}}).encode(), id="no-data"),
    ],
)
def test_embedding_response_dict_equals_the_sdk_parse(content: bytes) -> None:
    fast: Final = embedding_response_dict(content)
    sdk: Final = _sdk_parse(content)

    assert fast == sdk
    assert json.dumps(fast) == json.dumps(sdk)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"upstream unavailable", id="invalid-json"),
        pytest.param(b"", id="empty-body"),
    ],
)
def test_embedding_response_dict_rejects_a_body_that_is_not_json(content: bytes) -> None:
    with pytest.raises(json.JSONDecodeError):
        embedding_response_dict(content)


_USAGE: Final = '{"prompt_tokens":1,"total_tokens":1}'


def _raw_body(vector: str, usage: str = _USAGE) -> str:
    return (
        '{"object":"list","model":"text-embedding-3-small",'
        f'"data":[{{"object":"embedding","index":0,"embedding":{vector}}}],"usage":{usage}}}'
    )


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_raw_body("[NaN,0.25]").encode(), id="nan"),
        pytest.param(_raw_body("[Infinity,-Infinity]").encode(), id="infinity"),
        pytest.param(_raw_body("[1e999,0.25]").encode(), id="float-that-overflows"),
        pytest.param(b"\xef\xbb\xbf" + _raw_body("[0.5,0.25]").encode(), id="utf-8-byte-order-mark"),
        pytest.param(_raw_body("[0.5,0.25]").encode("utf-16"), id="utf-16"),
        pytest.param(_raw_body("[0.5,0.25]").encode("utf-32"), id="utf-32"),
        pytest.param(
            _raw_body("[0.5]", '{"prompt_tokens":1,"total_tokens":1,"extra":' + "[" * 1020 + "]" * 1020 + "}").encode(),
            id="nesting-at-the-fast-decoder-limit",
        ),
        pytest.param(
            _raw_body("[0.5]", '{"prompt_tokens":1,"total_tokens":1,"extra":' + "[" * 1500 + "]" * 1500 + "}").encode(),
            id="nesting-past-the-fast-decoder-limit",
        ),
        pytest.param(_raw_body("[9007199254740993,0.25,3]").encode(), id="integer-a-float-cannot-hold"),
        pytest.param(_raw_body("[0.5,-36893488147419103233]").encode(), id="vector-integer-wider-than-64-bits"),
        pytest.param(_raw_body("[1,36893488147419103233]").encode(), id="integers-only-vector-wider-than-64-bits"),
        pytest.param(_raw_body("[0.5,-9223372036854775809]").encode(), id="vector-integer-below-the-signed-64-bit-range"),
        pytest.param(
            _raw_body("[0.5]", '{"prompt_tokens":-9223372036854775809,"total_tokens":1}').encode(),
            id="usage-integer-below-the-signed-64-bit-range",
        ),
        pytest.param(
            _raw_body("[0.5]", '{"prompt_tokens":36893488147419103233,"total_tokens":1}').encode(),
            id="usage-integer-wider-than-64-bits",
        ),
        pytest.param(
            _raw_body("[0.5]", '{"prompt_tokens":1,"total_tokens":1,"details":[{"cached":-36893488147419103233}]}').encode(),
            id="nested-negative-integer-wider-than-64-bits",
        ),
    ],
)
def test_embedding_response_dict_reads_every_body_the_sdk_parse_reads(content: bytes) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert json.dumps(embedding_response_dict(content)) == json.dumps(_sdk_parse(content))


def test_embedding_response_dict_rejects_a_json_body_that_is_not_an_object() -> None:
    with pytest.raises(TypeError, match="Unexpected embedding response"):
        embedding_response_dict(json.dumps([{"embedding": [0.5]}]).encode())


def test_embedding_response_dict_equals_the_sdk_parse_without_meteorjson(monkeypatch: pytest.MonkeyPatch) -> None:
    content: Final = _body([0.25, -1.5, 3e-7], [1, 2.5], usage={"prompt_tokens": 9, "total_tokens": 9})
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "meteorjson", None)
        without_meteorjson: Final = importlib.reload(embedding_response)
        fast: Final = without_meteorjson.embedding_response_dict(content)
    importlib.reload(embedding_response)

    assert fast == _sdk_parse(content)


def test_sync_embedding_keeps_the_response_body_out_of_the_opentelemetry_raw_request_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_executor: Final = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(litellm.utils, "executor", logging_executor)
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    transport: Final = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=_raw_body("[0.5,0.25]").encode())
    )
    logging_obj: Final = Logging(
        model="text-embedding-3-small",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="embedding-raw-span",
        function_id="embedding-raw-span",
        dynamic_success_callbacks=[otel],
    )

    with OpenAI(api_key="unused", http_client=httpx.Client(transport=transport)) as client:
        litellm.embedding(
            model="openai/text-embedding-3-small",
            input="unused",
            encoding_format="float",
            client=client,
            num_retries=0,
            litellm_logging_obj=logging_obj,
        )
    logging_executor.shutdown(wait=True)
    provider.force_flush()

    raw_spans: Final = [span for span in exporter.get_finished_spans() if span.name == RAW_REQUEST_SPAN_NAME]
    assert len(raw_spans) == 1
    assert {"llm.openai.data", "llm.openai.usage", "llm.openai.object"}.isdisjoint(raw_spans[0].attributes or {})
