from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_embedding_response

AWS_ACCESS_KEY: Final = "test-aws-access-key"
AWS_SECRET_KEY: Final = "test-aws-secret-key"
AWS_SESSION_TOKEN: Final = "test-aws-session-token"
TINY_PNG_B64: Final = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png-bytes").decode("ascii")


def _set_aws_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    region: str = "us-east-1",
    session_token: str | None = None,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", AWS_ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", AWS_SECRET_KEY)
    monkeypatch.setenv("AWS_REGION_NAME", region)
    monkeypatch.delenv("AWS_REGION", raising=False)
    if session_token is not None:
        monkeypatch.setenv("AWS_SESSION_TOKEN", session_token)
    else:
        monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)


def _assert_sigv4(
    headers: Mapping[str, str],
    *,
    region: str,
    service: str,
    expect_session_token: bool = False,
) -> None:
    lowered = {k.lower(): v for k, v in headers.items()}
    auth = lowered.get("authorization", "")
    assert auth.startswith("AWS4-HMAC-SHA256 "), f"expected SigV4 header, got: {auth!r}"
    assert f"Credential={AWS_ACCESS_KEY}/" in auth
    assert f"/{region}/{service}/aws4_request" in auth
    assert "x-amz-date" in lowered
    if expect_session_token:
        assert lowered.get("x-amz-security-token") == AWS_SESSION_TOKEN


@dataclass(frozen=True)
class _RecordedHttpRequest:
    method: str
    path: str
    headers: Mapping[str, str]
    body: bytes


@contextmanager
def _local_json_server(
    replies: list[tuple[int, Mapping[str, object]]],
) -> Iterator[tuple[str, list[_RecordedHttpRequest]]]:
    recorded: list[_RecordedHttpRequest] = []
    remaining = list(replies)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            recorded.append(
                _RecordedHttpRequest(
                    method="POST",
                    path=self.path,
                    headers=dict(self.headers.items()),
                    body=raw_body,
                )
            )
            status, payload = remaining.pop(0) if remaining else (500, {"message": "unexpected request"})
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/x-amz-json-1.1")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.asyncio
async def test_aws_polly_speech_and_aspeech_voice_format_ssml_and_sigv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-west-2", session_token=AWS_SESSION_TOKEN)
    disable_aiohttp_transport(monkeypatch)
    polly_url = "https://polly.us-west-2.amazonaws.com/v1/speech"
    fake_mp3 = b"ID3-fake-mp3-audio"
    fake_ogg = b"OggS-fake-ogg-audio"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(polly_url).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=fake_mp3),
                httpx.Response(200, headers={"content-type": "audio/ogg"}, content=fake_ogg),
            ]
        )
        sync_audio = litellm.speech(
            model="aws_polly/generative",
            voice="alloy",
            input="Hello from AWS Polly",
            response_format="mp3",
            language_code="en-US",
            sample_rate="24000",
        )
        async_audio = await litellm.aspeech(
            model="standard",
            custom_llm_provider="aws_polly",
            voice="Matthew",
            input="<speak>Hello <emphasis>SSML</emphasis></speak>",
            response_format="opus",
            lexicon_names=["custom-lex"],
        )

    assert len(route.calls) == 2
    _assert_sigv4(route.calls[0].request.headers, region="us-west-2", service="polly", expect_session_token=True)
    sync_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sync_body == {
        "Engine": "generative",
        "OutputFormat": "mp3",
        "Text": "Hello from AWS Polly",
        "VoiceId": "Joanna",
        "TextType": "text",
        "LanguageCode": "en-US",
        "SampleRate": "24000",
    }
    assert sync_audio.content == fake_mp3

    async_body = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert async_body == {
        "Engine": "standard",
        "OutputFormat": "ogg_vorbis",
        "Text": "<speak>Hello <emphasis>SSML</emphasis></speak>",
        "VoiceId": "Matthew",
        "TextType": "ssml",
        "LexiconNames": ["custom-lex"],
    }
    assert async_audio.content == fake_ogg


@pytest.mark.parametrize("status_code", [400, 403, 429, 500])
def test_aws_polly_speech_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    polly_url = "https://polly.us-east-1.amazonaws.com/v1/speech"

    with respx.mock(assert_all_called=True) as router:
        router.post(polly_url).mock(return_value=httpx.Response(status_code, json={"message": "polly failure"}))
        with pytest.raises(BaseLLMException) as exc_info:
            litellm.speech(
                model="aws_polly/neural",
                voice="Joanna",
                input="trigger error",
            )

    assert exc_info.value.status_code == status_code


@pytest.mark.asyncio
async def test_aws_textract_ocr_and_aocr_detect_and_analyze_with_sigv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="eu-west-1")
    detect_reply = {
        "DocumentMetadata": {"Pages": 1},
        "Blocks": [
            {"BlockType": "PAGE"},
            {"BlockType": "LINE", "Text": "Invoice 98765"},
        ],
    }
    analyze_reply = {
        "DocumentMetadata": {"Pages": 2},
        "Blocks": [
            {"BlockType": "PAGE", "Page": 1},
            {"BlockType": "LINE", "Page": 1, "Text": "Total: $42.00"},
        ],
    }
    document = {"type": "image_url", "image_url": f"data:image/png;base64,{TINY_PNG_B64}"}

    with _local_json_server([(200, detect_reply), (200, analyze_reply)]) as (base_url, recorded):
        sync_resp = litellm.ocr(
            model="aws_textract/detect-document-text",
            document=document,
            api_base=f"{base_url}/",
            aws_region_name="eu-west-1",
        )
        async_resp = await litellm.aocr(
            model="analyze-document",
            custom_llm_provider="aws_textract",
            document=document,
            api_base=f"{base_url}/",
            aws_region_name="eu-west-1",
        )

    assert len(recorded) == 2
    _assert_sigv4(recorded[0].headers, region="eu-west-1", service="textract")
    assert recorded[0].headers.get("x-amz-target") == "Textract.DetectDocumentText"
    assert recorded[0].headers.get("content-type") == "application/x-amz-json-1.1"
    assert json.loads(recorded[0].body.decode("utf-8")) == {"Document": {"Bytes": TINY_PNG_B64}}
    assert sync_resp.pages[0].markdown == "Invoice 98765"
    assert sync_resp.usage_info is not None and sync_resp.usage_info.pages_processed == 1

    _assert_sigv4(recorded[1].headers, region="eu-west-1", service="textract")
    assert recorded[1].headers.get("x-amz-target") == "Textract.AnalyzeDocument"
    assert "Total: $42.00" in async_resp.pages[0].markdown
    assert async_resp.usage_info is not None and async_resp.usage_info.pages_processed == 2


def test_aws_textract_invalid_operation_and_upstream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    document = {"type": "image_url", "image_url": f"data:image/png;base64,{TINY_PNG_B64}"}

    with pytest.raises(litellm.BadRequestError):
        litellm.ocr(
            model="aws_textract/AnalyzeDocument",
            document=document,
        )

    with _local_json_server([(429, {"__type": "ThrottlingException", "message": "Rate exceeded"})]) as (
        base_url,
        recorded,
    ):
        with pytest.raises(litellm.RateLimitError):
            litellm.ocr(
                model="aws_textract/detect-document-text",
                document=document,
                api_base=f"{base_url}/",
                aws_region_name="us-east-1",
            )
    assert len(recorded) == 1


@pytest.mark.asyncio
async def test_s3_vectors_search_and_asearch_sigv4_and_score_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1", session_token=AWS_SESSION_TOKEN)
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    embed_url = "https://api.openai.com/v1/embeddings"
    s3_vectors_url = "https://s3vectors.us-east-1.api.aws/QueryVectors"
    vectors_reply = {
        "vectors": [
            {
                "key": "vec-1",
                "distance": 0.2,
                "metadata": {
                    "source_text": "LiteLLM supports AWS S3 Vectors.",
                    "chunk_index": "3",
                    "filename": "guide.md",
                },
            },
            {
                "key": "vec-empty",
                "distance": 0.1,
                "metadata": {"chunk_index": "4"},
            },
        ]
    }

    with respx.mock(assert_all_called=True) as router:
        router.post(embed_url).mock(
            return_value=httpx.Response(200, json=openai_embedding_response(embedding=(0.5, 0.25, 0.75)))
        )
        s3_route = router.post(s3_vectors_url).mock(
            side_effect=[
                httpx.Response(200, json=vectors_reply),
                httpx.Response(200, json=vectors_reply),
            ]
        )

        sync_res = litellm.vector_stores.search(
            vector_store_id="my-bucket:my-index",
            query="What does LiteLLM support?",
            max_num_results=3,
            custom_llm_provider="s3_vectors",
        )
        async_res = await litellm.vector_stores.asearch(
            vector_store_id="my-index",
            query="What does LiteLLM support?",
            custom_llm_provider="s3_vectors",
            vector_bucket_name="fallback-bucket",
        )

    assert len(s3_route.calls) == 2
    _assert_sigv4(
        s3_route.calls[0].request.headers,
        region="us-east-1",
        service="s3vectors",
        expect_session_token=True,
    )
    sync_body = json.loads(s3_route.calls[0].request.content.decode("utf-8"))
    assert sync_body == {
        "vectorBucketName": "my-bucket",
        "indexName": "my-index",
        "queryVector": {"float32": [0.5, 0.25, 0.75]},
        "topK": 3,
        "returnDistance": True,
        "returnMetadata": True,
    }
    assert len(sync_res["data"]) == 1
    assert sync_res["data"][0]["content"][0]["text"] == "LiteLLM supports AWS S3 Vectors."
    assert sync_res["data"][0]["score"] == pytest.approx(0.8)
    assert sync_res["data"][0]["file_id"] == "s3-vectors-chunk-3"
    assert sync_res["data"][0]["filename"] == "guide.md"

    async_body = json.loads(s3_route.calls[1].request.content.decode("utf-8"))
    assert async_body["vectorBucketName"] == "fallback-bucket"
    assert async_body["indexName"] == "my-index"
    assert async_body["topK"] == 5
    assert len(async_res["data"]) == 1


def test_s3_vectors_missing_bucket_and_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    with pytest.raises(Exception, match="vector_store_id must be in format"):
        litellm.vector_stores.search(
            vector_store_id="index-without-bucket",
            query="hello",
            custom_llm_provider="s3_vectors",
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.openai.com/v1/embeddings").mock(
            return_value=httpx.Response(200, json=openai_embedding_response(embedding=(0.1, 0.2)))
        )
        router.post("https://s3vectors.us-east-1.api.aws/QueryVectors").mock(
            return_value=httpx.Response(403, json={"message": "AccessDeniedException"})
        )
        with pytest.raises(litellm.PermissionDeniedError):
            litellm.vector_stores.search(
                vector_store_id="my-bucket:my-index",
                query="hello",
                custom_llm_provider="s3_vectors",
            )
