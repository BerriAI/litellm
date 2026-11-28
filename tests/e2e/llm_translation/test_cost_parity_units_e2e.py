"""Cost parity for the per-unit translation scenarios: Bedrock rerank (per search
unit), Bedrock image generation (per image), Azure AI OCR (per page) and Azure
streamed audio transcription (per second).

Each scenario mirrors the request shape and model of the baseline test named in its
`sources`, at the cost map's per-unit rate and at a custom per-unit rate, judged by
the three checks in cost_parity.py. The unit count is what the caller was shown:
`meta.billed_units.search_units` on rerank (Bedrock's transformation writes it when
the provider omits it), the images in `data`, `usage_info.pages_processed` on OCR,
and on a transcription the done event's duration usage, else the uploaded file's
length, the duration cost_calculator._transcription_duration_for_cost bills.
The row is filed under the body's `id` when the body has one and the call id
otherwise, the order spend_tracking_utils.get_spend_logs_id resolves them in.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Final

import pytest
from coverage_registry.schema import LlmCapability
from e2e_config import unique_marker
from e2e_http import StreamingResponse
from llm_translation.cost_oracle import unit_usage
from llm_translation.cost_parity import (
    Clients,
    Deployment,
    Driver,
    Endpoint,
    Observation,
    Pricing,
    Scenario,
    Streaming,
    Turn,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
    scenario_params,
    turn_rows,
)
from llm_translation.cost_parity_backends import (
    AZURE_GPT_TRANSCRIBE,
    BEDROCK_COHERE_RERANK,
    BEDROCK_STABLE_IMAGE_CORE,
    FOUNDRY_DOC_INTELLIGENCE_LAYOUT,
    FOUNDRY_MISTRAL_DOCUMENT_AI,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE, response_header
from models import OcrBody, OcrDocument, OcrResponse, RerankBody
from proxy_client import ProxyClient
from pydantic import BaseModel
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

RERANK: Final = "llm_translation/test_rerank_e2e.py::TestRerank::test_bedrock_rerank_scores_top_n"
IMAGES: Final = (
    "llm_translation/test_image_generation_e2e.py::TestImageGeneration::test_bedrock_image_generation_returns_image"
)
OCR: Final = "llm_translation/test_ocr_rust_e2e.py"
TRANSCRIPTION: Final = (
    "llm_translation/test_audio_transcriptions_e2e.py::TestStreamedAudioTranscriptions"
    "::test_stream_sends_transcript_deltas_then_done_and_bills_the_call[azure]"
)
WEATHER_WAV: Final = Path(__file__).parent / "realtime" / "fixtures" / "weather_question_24k.wav"
STREAM_DONE: Final = "[DONE]"
CALL_ID: Final = "x-litellm-call-id"
RESPONSE_COST: Final = "x-litellm-response-cost"
DOCUMENTS: Final = [
    "Carson City is the capital city of the American state of Nevada.",
    "The Commonwealth of the Northern Mariana Islands is a group of islands in the Pacific Ocean.",
    "Washington, D.C. is the capital of the United States.",
    "Capital punishment has existed in the United States since before it was a country.",
]
QUERY: Final = "What is the capital of the United States?"
TEST_PDF_URL: Final = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/llm_translation/fixtures/dummy.pdf"
)
TEST_IMAGE_URL: Final = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/image_gen_tests/test_image.png"
)


class BodyId(BaseModel):
    id: str | None = None


class BilledUnits(BaseModel):
    search_units: int | None = None


class RerankMeta(BaseModel):
    billed_units: BilledUnits | None = None


class RerankReply(BaseModel):
    meta: RerankMeta | None = None


def _logged_id(body: str, call_id: str) -> str:
    return BodyId.model_validate_json(body).id or call_id


def _answered(sent: StreamingResponse, what: str) -> str:
    assert sent.ok, f"{what} answered {sent.status_code}: {sent.body[:300]}"
    assert sent.call_id, f"{what} answered without x-litellm-call-id"
    return sent.call_id


def _rerank(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    transport: Final = clients.proxy.transport
    sent: Final = transport.send(
        "/v1/rerank",
        headers=transport.bearer(key),
        json=RerankBody(model=model, query=f"{QUERY} {unique_marker()}", documents=DOCUMENTS, top_n=3),
    )
    call_id: Final = _answered(sent, "/v1/rerank")
    meta: Final = RerankReply.model_validate_json(sent.body).meta
    units: Final = meta.billed_units.search_units if meta and meta.billed_units else None
    return (
        Turn(
            request_id=_logged_id(sent.body, call_id),
            call_id=call_id,
            usage=unit_usage(units, "search"),
            header_cost=sent.response_cost,
        ),
    )


def _generate_image(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    raw: Final = clients.sdk.openai(key).images.with_raw_response.generate(
        model=model, prompt=f"Draw a cute cat {unique_marker()}", extra_body=NO_PROXY_CACHE
    )
    images: Final = raw.parse()
    call_id: Final = response_header(raw.headers, CALL_ID)
    cost: Final = response_header(raw.headers, RESPONSE_COST)
    assert call_id, f"/v1/images/generations for {model} answered without x-litellm-call-id"
    return (
        Turn(
            request_id=_logged_id(raw.text, call_id),
            call_id=call_id,
            usage=unit_usage(len(images.data) if images.data is not None else None, "image"),
            header_cost=None if cost is None else float(cost),
        ),
    )


def _ocr(document: OcrDocument) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        transport: Final = clients.proxy.transport
        sent: Final = transport.send(
            "/v1/ocr", headers=transport.bearer(key), json=OcrBody(model=model, document=document)
        )
        call_id: Final = _answered(sent, "/v1/ocr")
        usage_info: Final = OcrResponse.model_validate_json(sent.body).usage_info
        return (
            Turn(
                request_id=_logged_id(sent.body, call_id),
                call_id=call_id,
                usage=unit_usage(usage_info.pages_processed if usage_info else None, "page"),
                header_cost=sent.response_cost,
            ),
        )

    return drive


class TranscriptUsage(BaseModel):
    type: str
    seconds: float | None = None


class TranscriptEvent(BaseModel):
    type: str
    usage: TranscriptUsage | None = None


def _file_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def _billed_seconds(done: TranscriptEvent | None) -> float | None:
    if done is None:
        return None
    if done.usage is not None and done.usage.type == "duration":
        return done.usage.seconds
    return _file_seconds(WEATHER_WAV)


def _streamed_transcription(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    with clients.sdk.openai(key).audio.transcriptions.with_streaming_response.create(
        model=model, file=(WEATHER_WAV.name, WEATHER_WAV.read_bytes(), "audio/wav"), stream=True
    ) as response:
        call_id: Final = response_header(response.headers, CALL_ID)
        payloads: Final = tuple(
            line.removeprefix("data: ") for line in response.iter_lines() if line.startswith("data: ")
        )
    assert call_id, f"the streamed transcription on {model} answered without x-litellm-call-id"
    events: Final = tuple(
        TranscriptEvent.model_validate_json(payload) for payload in payloads if payload != STREAM_DONE
    )
    done: Final = next((event for event in events if event.type == "transcript.text.done"), None)
    return (
        Turn(
            request_id=call_id,
            call_id=call_id,
            usage=unit_usage(_billed_seconds(done), "second"),
            header_cost=None,
        ),
    )


def _both(
    deployment: Deployment,
    capability: LlmCapability,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    endpoint: Endpoint,
    variant: str = "",
    streaming: Streaming = "nonstream",
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
        return Scenario(
            endpoint=endpoint,
            deployment=deployment,
            capability=capability,
            streaming=streaming,
            pricing=pricing,
            sources=sources,
            drive=drive,
            variant=variant,
        )

    return build("default"), build("custom")


SCENARIOS: Final = (
    *_both(
        AZURE_GPT_TRANSCRIBE,
        "basic",
        (TRANSCRIPTION,),
        _streamed_transcription,
        endpoint="audio_transcriptions",
        variant="gpt_transcribe",
        streaming="stream",
    ),
    *_both(BEDROCK_COHERE_RERANK, "basic", (RERANK,), _rerank, endpoint="rerank", variant="cohere_rerank"),
    *_both(
        BEDROCK_STABLE_IMAGE_CORE,
        "basic",
        (IMAGES,),
        _generate_image,
        endpoint="images_generations",
        variant="stable_image_core",
    ),
    *_both(
        FOUNDRY_MISTRAL_DOCUMENT_AI,
        "pdf_input",
        (f"{OCR}::TestRustOcrGateway::test_rust_ocr_response[azure-ai]",),
        _ocr(OcrDocument(type="document_url", document_url=TEST_PDF_URL)),
        endpoint="ocr",
        variant="mistral_document_ai",
    ),
    *_both(
        FOUNDRY_DOC_INTELLIGENCE_LAYOUT,
        "pdf_input",
        (f"{OCR}::TestRustOcrGateway::test_rust_ocr_response[azure-document-intelligence]",),
        _ocr(OcrDocument(type="document_url", document_url=TEST_PDF_URL)),
        endpoint="ocr",
        variant="doc_intelligence_layout",
    ),
    *_both(
        FOUNDRY_MISTRAL_DOCUMENT_AI,
        "vision",
        (f"{OCR}::TestOcrDocumentContent::test_ocr_reads_the_document_and_bills_its_pages[azure-ai-image]",),
        _ocr(OcrDocument(type="image_url", image_url=TEST_IMAGE_URL)),
        endpoint="ocr",
        variant="mistral_document_ai",
    ),
)


class TestPerUnitCostParity:
    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "calculation"), indirect=True)
    def test_each_turn_is_billed_at_the_independent_price_of_its_usage(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_billed_at_rates(observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "attribution"), indirect=True)
    def test_each_turn_has_one_spend_row_attributed_to_its_key_team_user_and_deployment(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_attributed(proxy, observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "reconciliation"), indirect=True)
    def test_key_team_user_and_usage_export_spend_equal_the_spend_rows(
        self, observed: Observation, proxy: ProxyClient, spend: SpendClient
    ) -> None:
        assert_rollups_reconcile(spend, observed, turn_rows(proxy, observed))
