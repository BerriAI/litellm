import asyncio
import base64
import http.server
import io
import json
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import pytest

import litellm
from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT
from litellm.models.managed_files import BatchInputFileSummary, BatchInputRowGroup
from litellm.batches.batch_utils import estimate_batch_entry_tokens
from litellm.proxy.hooks.batch_input_file_summary import (
    _COUNT_AT_UPLOAD_MAX_BYTES,
    _ESTIMATE_AT_UPLOAD_MAX_BYTES,
    MAX_BATCH_ROW_MODEL_CHARS,
    MAX_BATCH_ROW_MODELS,
    copy_readabilities,
    deployment_model_counted_at_upload,
    estimate_upload_to_deployment,
    estimate_uploaded_batch_input,
    summarize_batch_input,
    summarize_upload_to_deployment,
    run_batch_create_count,
    run_upload_count,
    summarize_uploaded_batch_input,
)
from litellm.types.llms.openai import BatchInputFormat


def _router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "gemini-batch",
                "litellm_params": {"model": "gemini/gemini-3.8-flash", "api_key": "gemini-test-key"},
                "model_info": {"id": "gemini-deployment"},
            },
            {
                "model_name": "gemini-batch",
                "litellm_params": {"model": "gemini/gemini-3.7-flash", "api_key": "gemini-test-key"},
                "model_info": {"id": "second-gemini-deployment"},
            },
            {
                "model_name": "openai-batch",
                "litellm_params": {"model": "openai/gpt-5.5-mini", "api_key": "openai-test-key"},
                "model_info": {"id": "openai-deployment"},
            },
            {
                "model_name": "next-proxy-batch",
                "litellm_params": {
                    "model": "litellm_proxy/gemini-batch",
                    "api_key": "next-proxy-key",
                    "api_base": "https://next-proxy.example",
                },
                "model_info": {"id": "next-proxy-deployment"},
            },
        ]
    )


@pytest.mark.parametrize(
    ("purpose", "model_ids", "counted_model"),
    [
        ("batch", ("gemini-deployment",), "gemini-3.8-flash"),
        ("batch", ("second-gemini-deployment", "gemini-deployment"), "gemini-3.7-flash"),
        ("batch", ("openai-deployment",), None),
        ("batch", ("next-proxy-deployment",), "gemini-batch"),
        ("batch", ("gemini-deployment", "openai-deployment"), None),
        ("batch", ("no-such-deployment",), None),
        ("batch", (), None),
        ("user_data", ("gemini-deployment",), None),
    ],
    ids=[
        "gemini",
        "first of two gemini copies",
        "openai serves its copy back",
        "another LiteLLM proxy",
        "an openai copy can be read",
        "unknown deployment",
        "no upload",
        "not a batch file",
    ],
)
def test_only_a_batch_file_no_deployment_will_serve_back_is_counted_at_upload(
    purpose: str, model_ids: tuple[str, ...], counted_model: str | None
):
    assert deployment_model_counted_at_upload(_router(), purpose, model_ids) == counted_model


def test_an_upload_is_counted_as_the_deployment_copy_with_rows_renamed_to_the_deployment_model():
    messages: Final = [{"role": "user", "content": "Say hi to the whole team"}]
    rows: Final = (
        {
            "custom_id": "a",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "gemini-batch", "messages": messages, "max_tokens": 7},
        },
        {
            "custom_id": "b",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "gemini-batch", "messages": messages},
        },
    )
    uploaded: Final = "\n".join(map(json.dumps, rows)).encode()

    summary: Final = summarize_upload_to_deployment(
        {"file": ("rows.jsonl", uploaded, "application/jsonl"), "purpose": "batch"}, "gemini-3.8-flash"
    )

    row_tokens: Final = litellm.token_counter(model="gemini-3.8-flash", messages=messages)
    assert summary is not None
    assert summary.row_groups == (
        BatchInputRowGroup(
            row_model="gemini-3.8-flash",
            request_count=2,
            input_tokens=2 * row_tokens,
            capped_output_tokens=7,
            uncapped_outputs=1,
        ),
    )


@pytest.mark.parametrize("row", [b"[1, 2]", b'"just a string"', b"{ not json"], ids=["list", "string", "malformed"])
def test_a_row_that_is_not_an_object_still_counts_as_a_request_with_an_uncapped_output(row: bytes):
    summary: Final = summarize_batch_input(row + b"\n", BatchInputFormat.OPENAI)

    assert summary.row_groups == (
        BatchInputRowGroup(
            row_model=None,
            request_count=1,
            input_tokens=estimate_batch_entry_tokens(row),
            capped_output_tokens=0,
            uncapped_outputs=1,
        ),
    )


@pytest.mark.parametrize(
    ("model_ids", "readabilities"),
    [
        (("_provider_upload_gemini",), ("never_served",)),
        (("_provider_upload_openai",), ("served",)),
        (("_provider_upload_litellm_proxy",), ("maybe_served",)),
        (("gemini-batch",), ("never_served",)),
        (("gemini-deployment",), ("never_served",)),
        (("next-proxy-deployment",), ("maybe_served",)),
        (("gemini-deployment", "openai-deployment"), ("never_served", "served")),
        (("no-such-model",), ("served",)),
        ((), ()),
    ],
    ids=[
        "raw gemini upload",
        "raw openai upload",
        "raw upload to another LiteLLM proxy",
        "gemini model name",
        "gemini deployment id",
        "another LiteLLM proxy deployment",
        "mixed",
        "unknown",
        "none",
    ],
)
def test_each_recorded_copy_is_read_back_as_its_provider_allows(
    model_ids: tuple[str, ...], readabilities: tuple[str, ...]
):
    assert copy_readabilities(_router(), model_ids) == readabilities


def _image_rows(count: int, padding: int = 0) -> bytes:
    return b"\n".join(
        json.dumps(
            {
                "custom_id": str(index),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "model-0",
                    "max_tokens": 7,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hi"},
                                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                                {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
                            ],
                        }
                    ],
                },
                "padding": "x" * padding,
            }
        ).encode()
        for index in range(count)
    )


def _totals(summary: BatchInputFileSummary | None) -> tuple[int, int, int]:
    assert summary is not None
    return (
        sum(group.request_count for group in summary.row_groups),
        sum(group.input_tokens for group in summary.row_groups),
        sum(group.capped_output_tokens for group in summary.row_groups),
    )


@pytest.mark.parametrize("as_stream", [False, True], ids=["bytes", "file object"])
def test_an_upload_over_the_counting_cap_is_estimated_from_its_rows_with_every_image(as_stream: bool):
    oversized: Final = _image_rows(2_100, padding=10_000)
    assert len(oversized) > _COUNT_AT_UPLOAD_MAX_BYTES

    for summary in (
        summarize_uploaded_batch_input(("rows.jsonl", io.BytesIO(oversized) if as_stream else oversized, "a")),
        summarize_upload_to_deployment(
            {"file": ("rows.jsonl", io.BytesIO(oversized) if as_stream else oversized, "a"), "purpose": "batch"},
            "gemini-3.8-flash",
        ),
    ):
        requests, input_tokens, capped_outputs = _totals(summary)
        assert requests == 2_100
        assert capped_outputs == 2_100 * 7
        assert input_tokens >= 2_100 * 2 * DEFAULT_IMAGE_TOKEN_COUNT


def test_an_upload_over_the_estimate_cap_is_left_uncounted():
    with tempfile.TemporaryFile() as handle:
        handle.truncate(_ESTIMATE_AT_UPLOAD_MAX_BYTES + 1)

        assert summarize_uploaded_batch_input(("rows.jsonl", handle, "application/jsonl")) is None
        assert (
            summarize_upload_to_deployment(
                {"file": ("rows.jsonl", handle, "application/jsonl"), "purpose": "batch"}, "gemini-3.8-flash"
            )
            is None
        )


def test_an_estimate_never_charges_image_rows_less_than_their_count():
    rows: Final = _image_rows(50)

    counted: Final = _totals(summarize_uploaded_batch_input(("rows.jsonl", rows, "application/jsonl")))
    estimated: Final = _totals(estimate_uploaded_batch_input(("rows.jsonl", rows, "application/jsonl")))

    assert estimated[0] == counted[0]
    assert estimated[2] == counted[2]
    assert estimated[1] >= counted[1]


def test_an_estimate_of_a_managed_upload_charges_its_rows_to_the_deployment_model():
    summary: Final = estimate_upload_to_deployment(
        {"file": ("rows.jsonl", _image_rows(3), "application/jsonl"), "purpose": "batch"}, "gemini-3.8-flash"
    )

    assert summary is not None
    assert [group.row_model for group in summary.row_groups] == ["gemini-3.8-flash"]


def test_a_file_whose_rows_each_name_a_different_model_is_counted_once_per_model():
    rows: Final = tuple(
        json.dumps(
            {
                "custom_id": str(index),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": f"model-{index % 500}", "messages": [{"role": "user", "content": "hi"}]},
            }
        )
        for index in range(2000)
    )

    summary: Final = summarize_batch_input("\n".join(rows).encode(), BatchInputFormat.OPENAI)

    assert len(summary.row_groups) == 500
    assert {group.request_count for group in summary.row_groups} == {4}
    assert sum(group.request_count for group in summary.row_groups) == 2000


def _seconds_to_count(rows: int, distinct_models: bool) -> float:
    content: Final = "\n".join(
        json.dumps(
            {
                "custom_id": str(index),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": f"model-{index % MAX_BATCH_ROW_MODELS}" if distinct_models else "model-0",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            }
        )
        for index in range(rows)
    ).encode()
    started: Final = time.monotonic()
    summarize_batch_input(content, BatchInputFormat.OPENAI)
    return time.monotonic() - started


def test_counting_a_file_costs_about_the_same_however_many_models_its_rows_name():
    one_model: Final = _seconds_to_count(10_000, distinct_models=False)
    every_row_its_own: Final = _seconds_to_count(10_000, distinct_models=True)

    assert every_row_its_own < 2.5 * one_model


def _rows_naming(models: int) -> bytes:
    return "\n".join(
        json.dumps(
            {
                "custom_id": str(index),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": f"model-{index}", "messages": [{"role": "user", "content": "hi"}]},
            }
        )
        for index in range(models)
    ).encode()


def test_a_file_naming_up_to_the_model_cap_keeps_a_group_per_model():
    summary: Final = summarize_batch_input(_rows_naming(MAX_BATCH_ROW_MODELS), BatchInputFormat.OPENAI)

    assert not summary.too_many_row_models
    assert len(summary.row_groups) == MAX_BATCH_ROW_MODELS


def test_rows_with_no_model_do_not_count_toward_the_model_cap():
    modelless_row: Final = json.dumps(
        {"custom_id": "no-model", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": []}}
    )
    content: Final = _rows_naming(MAX_BATCH_ROW_MODELS) + b"\n" + modelless_row.encode()

    summary: Final = summarize_batch_input(content, BatchInputFormat.OPENAI)

    assert not summary.too_many_row_models
    assert len(summary.row_groups) == MAX_BATCH_ROW_MODELS + 1


def test_an_upload_naming_more_models_than_the_cap_stores_only_that_it_is_over():
    summary: Final = summarize_uploaded_batch_input(
        ("rows.jsonl", _rows_naming(MAX_BATCH_ROW_MODELS + 1), "application/jsonl")
    )

    assert summary is not None
    assert summary.too_many_row_models
    assert summary.row_groups == ()


@pytest.mark.asyncio
async def test_batch_file_counts_leave_the_threads_completion_calls_wait_for_free():
    loop: Final = asyncio.get_running_loop()
    default_threads: Final = ThreadPoolExecutor(max_workers=2)
    loop.set_default_executor(default_threads)
    release: Final = threading.Event()
    counts: Final = tuple(asyncio.create_task(run_upload_count(release.wait, release.wait)) for _ in range(3))
    await asyncio.sleep(0)
    try:
        assert await asyncio.wait_for(loop.run_in_executor(None, lambda: "ran"), timeout=2) == "ran"
    finally:
        release.set()
        await asyncio.gather(*counts)
        default_threads.shutdown()


@pytest.mark.asyncio
async def test_a_batch_create_count_does_not_queue_behind_upload_counts():
    release: Final = threading.Event()
    uploads: Final = tuple(asyncio.create_task(run_upload_count(release.wait, release.wait)) for _ in range(3))
    await asyncio.sleep(0)
    try:
        assert await asyncio.wait_for(run_batch_create_count(lambda: "counted"), timeout=2) == "counted"
    finally:
        release.set()
        await asyncio.gather(*uploads)


def _row_naming(model: str) -> bytes:
    return json.dumps(
        {
            "custom_id": "0",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": model, "messages": [{"role": "user", "content": "hi"}]},
        }
    ).encode()


def test_a_model_name_up_to_the_length_cap_is_counted_and_a_longer_one_is_over_the_cap():
    at_cap: Final = summarize_batch_input(_row_naming("m" * MAX_BATCH_ROW_MODEL_CHARS), BatchInputFormat.OPENAI)
    over_cap: Final = summarize_batch_input(
        _row_naming("m" * (MAX_BATCH_ROW_MODEL_CHARS + 1)), BatchInputFormat.OPENAI
    )

    assert not at_cap.too_many_row_models
    assert [group.request_count for group in at_cap.row_groups] == [1]
    assert over_cap.too_many_row_models
    assert over_cap.row_groups == ()


@pytest.mark.asyncio
async def test_an_upload_count_that_fails_leaves_the_file_uncounted_instead_of_failing_the_upload():
    class HandleTheCounterCannotRead:
        pass

    counted: Final = await run_upload_count(
        summarize_uploaded_batch_input,
        estimate_uploaded_batch_input,
        ("rows.jsonl", HandleTheCounterCannotRead(), "application/jsonl"),
    )

    assert counted is None


_ONE_PIXEL_PNG: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@pytest.fixture
def image_host() -> Iterator[tuple[str, list[str]]]:
    requested: Final[list[str]] = []  # mutable-ok: the handler thread records every image request it serves

    class ImageHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(_ONE_PIXEL_PNG)))
            self.end_headers()
            self.wfile.write(_ONE_PIXEL_PNG)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ImageHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", requested
    finally:
        server.shutdown()


def test_counting_an_upload_never_fetches_the_images_its_rows_link(
    monkeypatch: pytest.MonkeyPatch, image_host: tuple[str, list[str]]
):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    host, requested = image_host
    row: Final = json.dumps(
        {
            "custom_id": "0",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this"},
                            {"type": "image_url", "image_url": {"url": f"{host}/photo.png", "detail": "high"}},
                        ],
                    }
                ],
            },
        }
    ).encode()

    summary: Final = summarize_uploaded_batch_input(("rows.jsonl", row, "application/jsonl"))

    assert summary is not None
    assert [group.request_count for group in summary.row_groups] == [1]
    assert requested == []


def _padded_row(index: int) -> bytes:
    return json.dumps(
        {
            "custom_id": str(index),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "model-0", "messages": [{"role": "user", "content": "hi"}]},
            "padding": "x" * 10_000,
        }
    ).encode()


def test_counting_an_upload_handle_reads_it_a_line_at_a_time():
    content: Final = b"\n".join(_padded_row(index) for index in range(2_000))
    with tempfile.TemporaryFile() as handle:
        handle.write(content)
        handle.seek(0)

        tracemalloc.start()
        try:
            summary: Final = summarize_uploaded_batch_input(("rows.jsonl", handle, "application/jsonl"))
            peak: Final = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert summary is not None
        assert sum(group.request_count for group in summary.row_groups) == 2_000
        assert peak < len(content) // 4
        assert handle.tell() == 0


@pytest.mark.asyncio
async def test_an_upload_arriving_while_every_count_thread_is_busy_is_estimated_at_once_with_every_image():
    release: Final = threading.Event()
    busy: Final = tuple(asyncio.create_task(run_upload_count(release.wait, release.wait)) for _ in range(2))
    await asyncio.sleep(0)
    rows: Final = ("rows.jsonl", _image_rows(4), "application/jsonl")
    try:
        estimated: Final = await asyncio.wait_for(
            run_upload_count(summarize_uploaded_batch_input, estimate_uploaded_batch_input, rows), timeout=5
        )
    finally:
        release.set()
        await asyncio.gather(*busy)

    requests, input_tokens, _ = _totals(estimated)
    assert requests == 4
    assert input_tokens >= 4 * 2 * DEFAULT_IMAGE_TOKEN_COUNT
    assert await run_upload_count(lambda: "counted", lambda: "estimated") == "counted"
