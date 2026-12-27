import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import Span, SpanSinks, recorded_spans
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

AuditConfigWriter = Callable[[Path, Mapping[str, JsonValue]], Path]


@pytest.fixture(scope="module")
def gateway(audit_sinks: SpanSinks) -> Iterator[Gateway]:
    with gateway_from_environment() as base:
        yield base


@pytest.mark.parametrize(
    ("tokens", "expected_texts"),
    [([1, 2, 3], ["[1, 2, 3]"]), ([[1, 2, 3], [4, 5]], ["[1, 2, 3]", "[4, 5]"])],
    ids=["one_token_array", "batch_of_token_arrays"],
)
def test_otel_span_records_embedding_token_array_input(
    gateway: Gateway,
    audit_sinks: SpanSinks,
    otel_audit_config: AuditConfigWriter,
    tmp_path: Path,
    tokens: list[JsonValue],
    expected_texts: list[str],
) -> None:
    def upstream(request: Request) -> Reply:
        assert request.target.endswith("/embeddings"), request.target
        assert json.loads(request.body)["input"] == tokens
        return Reply(
            body=json.dumps(
                {
                    "object": "list",
                    "model": "text-embedding-3-small",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                }
            ).encode()
        )

    overrides: Final = {"OTEL_EXPORTER": "http/json", "OTEL_ENDPOINT": audit_sinks.operator}
    with (
        wire_server(upstream) as provider,
        owned_proxy(gateway, tmp_path, overrides, config=otel_audit_config(tmp_path, {})) as candidate,
        candidate.scenario() as scenario,
    ):
        model: Final = scenario.model(model="openai/text-embedding-3-small", api_base=provider.url + "/v1")
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = candidate.request("POST", "/v1/embeddings", {"model": model, "input": tokens})
        assert response.status_code == 200, response.text

        def input_spans() -> tuple[Span, ...]:
            return tuple(
                span
                for span in recorded_spans(audit_sinks.operator, start)[1]
                if "gen_ai.input.messages" in span["attributes"]
            )

        spans: Final = eventually(input_spans, lambda values: len(values) > 0, seconds=60)
        assert [json.loads(str(span["attributes"]["gen_ai.input.messages"])) for span in spans] == [
            [{"role": "user", "parts": [{"type": "text", "content": text}]} for text in expected_texts]
        ], spans
