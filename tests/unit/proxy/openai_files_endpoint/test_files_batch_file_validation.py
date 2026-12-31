import io
import json
import sys
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy._types import ProxyException
from litellm.proxy.openai_files_endpoints.batch_file_validation import (
    BATCH_LINE_SHAPE,
    PASSTHROUGH_BATCH_LINE_SHAPE,
    BatchFileEmpty,
    BatchFileInvalidJsonLine,
    BatchFileLineNotObject,
    BatchFileMissingLineKey,
    BatchFileResponseIdRefused,
    BatchFileTooLarge,
    BatchFileTooManyRecords,
    BatchFileWrongExtension,
    check_batch_file_upload,
    first_line_naming_a_refused_response_id,
    raise_batch_file_validation_failure,
)
from litellm.proxy.openai_files_endpoints.file_usage_caps import FileUsageLimit

VALID_LINE = (
    b'{"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions",'
    b' "body": {"model": "gpt-4.1-nano", "messages": [{"role": "user", "content": "hi"}]}}'
)


def test_valid_bytes_pass():
    assert check_batch_file_upload("batch.jsonl", VALID_LINE + b"\n" + VALID_LINE + b"\n", 10) is None


def test_valid_binaryio_passes_and_resets_position():
    handle = io.BytesIO(VALID_LINE + b"\n" + VALID_LINE + b"\n")
    handle.seek(17)
    assert check_batch_file_upload("batch.jsonl", handle, 10) is None
    assert handle.tell() == 0


def test_uppercase_extension_accepted():
    assert check_batch_file_upload("BATCH.JSONL", VALID_LINE, None) is None


@pytest.mark.parametrize("filename", ["batch.csv", "batch.json", "batch", None])
def test_wrong_extension_rejected(filename):
    assert check_batch_file_upload(filename, VALID_LINE, None) == BatchFileWrongExtension(filename=filename or "")


def test_size_over_cap_rejected_for_bytes():
    content = b"x" * (2 * 1024 * 1024)
    assert check_batch_file_upload("batch.jsonl", content, 1) == BatchFileTooLarge(size_bytes=len(content), limit_mb=1)


def test_size_over_cap_rejected_for_binaryio():
    content = b"x" * (2 * 1024 * 1024)
    assert check_batch_file_upload("batch.jsonl", io.BytesIO(content), 1) == BatchFileTooLarge(
        size_bytes=len(content), limit_mb=1
    )


def test_size_exactly_at_cap_allowed():
    line = VALID_LINE + b"\n"
    padding_key = b'{"custom_id": "pad", "method": "POST", "url": "/v1/chat/completions", "body": {"note": "'
    pad_line = padding_key + b"a" * (1024 * 1024 - len(line) - len(padding_key) - len(b'"}}\n')) + b'"}}\n'
    content = line + pad_line
    assert len(content) == 1024 * 1024
    assert check_batch_file_upload("batch.jsonl", content, 1) is None


def test_no_cap_skips_size_check():
    content = (VALID_LINE + b"\n") * 5000
    assert check_batch_file_upload("batch.jsonl", content, None) is None


@pytest.mark.parametrize("cap", [0, -3])
def test_nonpositive_cap_disables_size_check(cap):
    content = (VALID_LINE + b"\n") * 5000
    assert check_batch_file_upload("batch.jsonl", content, cap) is None


@pytest.mark.parametrize("content", [b"", b"\n\n", b"  \n\t\n"])
def test_empty_file_rejected(content):
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileEmpty()


def test_invalid_json_line_rejected_with_line_number():
    content = VALID_LINE + b"\n" + b"not json at all\n" + VALID_LINE + b"\n"
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileInvalidJsonLine(line_number=2)


def test_non_utf8_line_rejected_as_invalid_json():
    assert check_batch_file_upload("batch.jsonl", b"\xff\xfe\x00\x01\n", None) == BatchFileInvalidJsonLine(
        line_number=1
    )


@pytest.mark.parametrize(
    "unparseable_line",
    [b"[" * 1_000_000, b'{"n": ' + b"9" * (sys.get_int_max_str_digits() + 1) + b"}"],
)
def test_line_too_deep_or_too_long_to_parse_rejected_as_invalid_json(unparseable_line: bytes):
    content = VALID_LINE + b"\n" + unparseable_line + b"\n"
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileInvalidJsonLine(line_number=2)


def test_non_object_line_rejected():
    content = VALID_LINE + b"\n" + b'["custom_id", "method"]\n'
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileLineNotObject(line_number=2)


@pytest.mark.parametrize("missing_key", BATCH_LINE_SHAPE.required_keys)
def test_missing_required_key_rejected(missing_key):
    import json

    line_dict = {
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "gpt-4.1-nano"},
    }
    del line_dict[missing_key]
    content = VALID_LINE + b"\n" + json.dumps(line_dict).encode() + b"\n"
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileMissingLineKey(
        line_number=2, key=missing_key
    )


def test_blank_lines_do_not_shift_line_numbers():
    content = b"\n" + VALID_LINE + b"\n\n" + b"broken\n"
    assert check_batch_file_upload("batch.jsonl", content, None) == BatchFileInvalidJsonLine(line_number=4)


def test_failed_scan_leaves_handle_open_and_reset():
    handle = io.BytesIO(b"not json\n" + VALID_LINE + b"\n")
    assert check_batch_file_upload("batch.jsonl", handle, None) == BatchFileInvalidJsonLine(line_number=1)
    assert not handle.closed
    assert handle.tell() == 0


def test_scan_stops_at_first_failure():
    class ExplodingLines(io.BytesIO):
        def __init__(self):
            super().__init__(b"not json\n" + VALID_LINE + b"\n")
            self.lines_read = 0

        def __next__(self):
            self.lines_read += 1
            return super().__next__()

    handle = ExplodingLines()
    assert check_batch_file_upload("batch.jsonl", handle, None) == BatchFileInvalidJsonLine(line_number=1)
    assert handle.lines_read == 1


@pytest.mark.parametrize(
    "failure, expected_code, expected_param, expected_fragments",
    [
        (
            BatchFileTooLarge(size_bytes=220200960, limit_mb=10),
            "413",
            "file",
            ("210.0 MB", "max_batch_file_size_mb", "10 MB", "not forwarded"),
        ),
        (
            BatchFileTooManyRecords(limit=FileUsageLimit("max_batch_file_records", 1000, "team")),
            "413",
            "file",
            ("more than 1000 records", "max_batch_file_records of 1000", "this team's metadata", "not forwarded"),
        ),
        (
            BatchFileWrongExtension(filename="batch.csv"),
            "400",
            "file",
            ("batch.csv", ".jsonl", "not forwarded"),
        ),
        (BatchFileEmpty(), "400", "file", ("no request lines", "not forwarded")),
        (BatchFileInvalidJsonLine(line_number=3), "400", "file", ("line 3", "not valid JSON")),
        (BatchFileLineNotObject(line_number=2), "400", "file", ("line 2", "JSON object")),
        (
            BatchFileMissingLineKey(line_number=5, key="method"),
            "400",
            "method",
            ("'method'", "line 5", "custom_id, method, url, body"),
        ),
    ],
)
def test_failures_map_to_openai_shaped_proxy_exceptions(failure, expected_code, expected_param, expected_fragments):
    with pytest.raises(ProxyException) as exc_info:
        raise_batch_file_validation_failure(failure)
    assert exc_info.value.code == expected_code
    assert exc_info.value.type == "invalid_request_error"
    assert exc_info.value.param == expected_param
    for fragment in expected_fragments:
        assert fragment in exc_info.value.message


NATIVE_VERTEX_LINE = b'{"request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}}'


def test_passthrough_keys_accept_native_vertex_rows():
    content = NATIVE_VERTEX_LINE + b"\n" + NATIVE_VERTEX_LINE + b"\n"
    assert check_batch_file_upload("batch.jsonl", content, None, PASSTHROUGH_BATCH_LINE_SHAPE) is None


def test_passthrough_keys_reject_openai_rows():
    content = NATIVE_VERTEX_LINE + b"\n" + VALID_LINE + b"\n"
    assert check_batch_file_upload(
        "batch.jsonl", content, None, PASSTHROUGH_BATCH_LINE_SHAPE
    ) == BatchFileMissingLineKey(line_number=2, key="request", line_shape=PASSTHROUGH_BATCH_LINE_SHAPE)


def test_default_keys_still_reject_native_vertex_rows():
    assert check_batch_file_upload("batch.jsonl", NATIVE_VERTEX_LINE, None) == BatchFileMissingLineKey(
        line_number=1, key="custom_id"
    )


def test_passthrough_missing_key_message_says_what_a_passthrough_upload_takes():
    with pytest.raises(ProxyException) as exc_info:
        raise_batch_file_validation_failure(
            BatchFileMissingLineKey(line_number=3, key="request", line_shape=PASSTHROUGH_BATCH_LINE_SHAPE)
        )
    assert exc_info.value.param == "request"
    assert "line 3" in exc_info.value.message
    assert "passthrough upload takes native Vertex batch rows" in exc_info.value.message
    assert "with a request key." in exc_info.value.message
    assert "custom_id" not in exc_info.value.message


RECORD_LIMIT_3 = FileUsageLimit("max_batch_file_records", 3, "key")


@pytest.mark.parametrize(
    "content, expected",
    [
        ((VALID_LINE + b"\n") * 3, None),
        ((VALID_LINE + b"\n") * 4, BatchFileTooManyRecords(limit=RECORD_LIMIT_3)),
        (b"\n\n" + (VALID_LINE + b"\n\n  \n") * 3, None),
        (io.BytesIO((VALID_LINE + b"\n") * 4), BatchFileTooManyRecords(limit=RECORD_LIMIT_3)),
        (b"broken\n" + (VALID_LINE + b"\n") * 4, BatchFileInvalidJsonLine(line_number=1)),
    ],
)
def test_record_limit_counts_non_blank_request_lines(content, expected):
    assert check_batch_file_upload("batch.jsonl", content, None, max_records=RECORD_LIMIT_3) == expected


def test_record_limit_applies_to_passthrough_rows():
    content = (NATIVE_VERTEX_LINE + b"\n") * 4
    assert check_batch_file_upload(
        "batch.jsonl", content, None, PASSTHROUGH_BATCH_LINE_SHAPE, RECORD_LIMIT_3
    ) == BatchFileTooManyRecords(limit=RECORD_LIMIT_3)


_FOREIGN_RESPONSE_ID: Final = "resp_foreign_conversation"
_OWN_RESPONSE_ID: Final = "resp_own_conversation"
_REFUSAL_DETAIL: Final = "Forbidden. This response id was not issued by this proxy."


def _refuse_foreign(response_id: str) -> str | None:
    return _REFUSAL_DETAIL if response_id == _FOREIGN_RESPONSE_ID else None


def _responses_line(body: Mapping[str, object]) -> bytes:
    request = {"model": "gpt-6.3-astra", **body}
    line = {"custom_id": "req-responses", "method": "POST", "url": "/v1/responses", "body": request}
    return json.dumps(line).encode()


_TOP_LEVEL_RESPONSE_ID_LOCATIONS: Final = (
    pytest.param(lambda response_id: {"previous_response_id": response_id}, id="previous_response_id"),
    pytest.param(
        lambda response_id: {"prompt_cache_options": {"comparison_response_id": response_id}},
        id="comparison_response_id",
    ),
)
_EXTRA_BODY_RESPONSE_ID_LOCATIONS: Final = (
    pytest.param(lambda response_id: {"extra_body": {"previous_response_id": response_id}}, id="extra_body-previous"),
    pytest.param(
        lambda response_id: {"extra_body": {"prompt_cache_options": {"comparison_response_id": response_id}}},
        id="extra_body-comparison",
    ),
)


@pytest.mark.parametrize("located", _TOP_LEVEL_RESPONSE_ID_LOCATIONS)
@pytest.mark.parametrize("as_handle", (False, True), ids=("bytes", "handle"))
def test_line_naming_a_refused_response_id_is_rejected_with_its_line_number(located, as_handle):
    content = VALID_LINE + b"\n\n" + _responses_line(located(_OWN_RESPONSE_ID)) + b"\n" + _responses_line(
        located(_FOREIGN_RESPONSE_ID)
    )
    source = io.BytesIO(content) if as_handle else content

    failure = check_batch_file_upload("batch.jsonl", source, None, refuse_response_id=_refuse_foreign)

    assert failure == BatchFileResponseIdRefused(line_number=4, detail=_REFUSAL_DETAIL)
    if as_handle:
        assert source.tell() == 0


def test_every_response_id_on_a_line_is_checked_even_when_extra_body_overrides_the_top_level():
    line = _responses_line(
        {"previous_response_id": _FOREIGN_RESPONSE_ID, "extra_body": {"previous_response_id": _OWN_RESPONSE_ID}}
    )

    assert check_batch_file_upload("batch.jsonl", line, None, refuse_response_id=_refuse_foreign) == (
        BatchFileResponseIdRefused(line_number=1, detail=_REFUSAL_DETAIL)
    )


def test_lines_naming_only_allowed_response_ids_pass_and_non_string_ids_are_not_checked():
    checked: list[str] = []

    def refuse_nothing(response_id: str) -> str | None:
        checked.append(response_id)
        return None

    content = b"\n".join(
        (
            VALID_LINE,
            _responses_line({"previous_response_id": _OWN_RESPONSE_ID}),
            _responses_line({"previous_response_id": None, "prompt_cache_options": {"comparison_response_id": 7}}),
            _responses_line({"previous_response_id": "", "extra_body": {"prompt_cache_options": "not an object"}}),
            json.dumps({"custom_id": "no-body", "method": "POST", "url": "/v1/responses", "body": "text"}).encode(),
        )
    )

    assert check_batch_file_upload("batch.jsonl", content, None, refuse_response_id=refuse_nothing) is None
    assert checked == [_OWN_RESPONSE_ID]


def test_a_missing_key_on_an_earlier_line_is_reported_before_a_later_refused_response_id():
    content = b'{"custom_id": "a", "method": "POST", "body": {}}\n' + _responses_line(
        {"previous_response_id": _FOREIGN_RESPONSE_ID}
    )

    assert check_batch_file_upload("batch.jsonl", content, None, refuse_response_id=_refuse_foreign) == (
        BatchFileMissingLineKey(line_number=1, key="url")
    )


def test_refused_response_id_maps_to_a_403_naming_the_line_and_the_reason():
    with pytest.raises(ProxyException) as exc_info:
        raise_batch_file_validation_failure(BatchFileResponseIdRefused(line_number=4, detail=_REFUSAL_DETAIL))

    assert exc_info.value.code == "403"
    assert exc_info.value.type == "permission_error"
    assert exc_info.value.param == "file"
    assert "line 4" in exc_info.value.message
    assert _REFUSAL_DETAIL in exc_info.value.message
    assert "not forwarded" in exc_info.value.message


@pytest.mark.parametrize("as_handle", (False, True), ids=("bytes", "handle"))
def test_first_refused_line_keeps_file_line_numbers_past_blank_and_unparseable_lines(as_handle):
    content = b"\n".join(
        (
            _responses_line({"previous_response_id": _OWN_RESPONSE_ID}),
            b"",
            b"not json",
            b"[1, 2]",
            _responses_line({"extra_body": {"previous_response_id": _FOREIGN_RESPONSE_ID}}),
        )
    )

    refused = first_line_naming_a_refused_response_id(io.BytesIO(content) if as_handle else content, _refuse_foreign)

    assert refused == BatchFileResponseIdRefused(line_number=5, detail=_REFUSAL_DETAIL)


def test_first_refused_line_is_none_when_every_id_is_allowed():
    content = _responses_line({"previous_response_id": _OWN_RESPONSE_ID}) + b"\n" + VALID_LINE

    assert first_line_naming_a_refused_response_id(content, _refuse_foreign) is None



def _line(url: str, body: Mapping[str, object]) -> bytes:
    return json.dumps({"custom_id": "req", "method": "POST", "url": url, "body": body}).encode()


@pytest.mark.parametrize(
    "line",
    (
        pytest.param(
            _line("/v1/chat/completions", {"model": "m", "messages": [], "previous_response_id": _FOREIGN_RESPONSE_ID}),
            id="chat-line",
        ),
        pytest.param(
            _line("/v1/embeddings", {"model": "m", "input": "hi", "previous_response_id": _FOREIGN_RESPONSE_ID}),
            id="embeddings-line",
        ),
        pytest.param(
            _responses_line({"extra_body": {"previous_response_id": _FOREIGN_RESPONSE_ID}}), id="extra-body-at-upload"
        ),
    ),
)
def test_upload_ignores_ids_the_provider_never_reads(line):
    assert check_batch_file_upload("batch.jsonl", line, None, refuse_response_id=_refuse_foreign) is None


@pytest.mark.parametrize("located", (*_TOP_LEVEL_RESPONSE_ID_LOCATIONS, *_EXTRA_BODY_RESPONSE_ID_LOCATIONS))
@pytest.mark.parametrize("url", ("/v1/responses", "/v1/responses/"))
def test_first_refused_line_reads_the_ids_litellm_merges_from_extra_body(located, url):
    content = VALID_LINE + b"\n" + _line(url, {"model": "m", "input": "hi", **located(_FOREIGN_RESPONSE_ID)})

    assert first_line_naming_a_refused_response_id(content, _refuse_foreign) == BatchFileResponseIdRefused(
        line_number=2, detail=_REFUSAL_DETAIL
    )


def test_first_refused_line_skips_lines_that_do_not_target_responses():
    chat_body = {"model": "m", "messages": [], "previous_response_id": _FOREIGN_RESPONSE_ID}
    content = _line("/v1/chat/completions", chat_body)

    assert first_line_naming_a_refused_response_id(content, _refuse_foreign) is None
