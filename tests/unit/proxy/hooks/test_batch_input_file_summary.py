import io
import json
from typing import Final

import pytest

import litellm
from litellm.models.managed_files import BatchInputRowGroup
from litellm.batches.batch_utils import estimate_batch_entry_tokens
from litellm.proxy.hooks.batch_input_file_summary import (
    _COUNT_AT_UPLOAD_MAX_BYTES,
    copy_readabilities,
    deployment_model_counted_at_upload,
    summarize_batch_input,
    summarize_upload_to_deployment,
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


@pytest.mark.parametrize("as_stream", [False, True], ids=["bytes", "file object"])
def test_an_upload_over_the_counting_cap_is_left_uncounted(as_stream: bool):
    oversized: Final = b"\n" * (_COUNT_AT_UPLOAD_MAX_BYTES + 1)
    content: Final = io.BytesIO(oversized) if as_stream else oversized

    assert summarize_uploaded_batch_input(("rows.jsonl", content, "application/jsonl")) is None
    assert (
        summarize_upload_to_deployment(
            {"file": ("rows.jsonl", content, "application/jsonl"), "purpose": "batch"}, "gemini-3.8-flash"
        )
        is None
    )
