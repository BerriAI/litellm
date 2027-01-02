import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import BinaryIO, Final, NoReturn
from urllib.parse import urlsplit

from pydantic import TypeAdapter
from typing_extensions import TypeAliasType, assert_never

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import ProxyException
from litellm.proxy.openai_files_endpoints.file_usage_caps import FileUsageLimit, describe_limit_source

_MB: Final = 1024 * 1024
_DECODED_LINE: Final = TypeAdapter(object)


@dataclass(frozen=True, slots=True)
class BatchLineShape:
    required_keys: tuple[str, ...]
    hint: str


BATCH_LINE_SHAPE: Final = BatchLineShape(
    required_keys=("custom_id", "method", "url", "body"),
    hint="Each line must be a JSON object with keys custom_id, method, url, body",
)
PASSTHROUGH_BATCH_LINE_SHAPE: Final = BatchLineShape(
    required_keys=("request",),
    hint="A passthrough upload takes native Vertex batch rows, so each line must be a JSON object with a request key",
)


@dataclass(frozen=True, slots=True)
class BatchFileTooLarge:
    size_bytes: int
    limit_mb: int


@dataclass(frozen=True, slots=True)
class BatchFileTooManyRecords:
    limit: FileUsageLimit


@dataclass(frozen=True, slots=True)
class BatchFileWrongExtension:
    filename: str


@dataclass(frozen=True, slots=True)
class BatchFileEmpty:
    pass


@dataclass(frozen=True, slots=True)
class BatchFileInvalidJsonLine:
    line_number: int


@dataclass(frozen=True, slots=True)
class BatchFileLineNotObject:
    line_number: int


@dataclass(frozen=True, slots=True)
class BatchFileMissingLineKey:
    line_number: int
    key: str
    line_shape: BatchLineShape = BATCH_LINE_SHAPE


ResponseIdRefuser = TypeAliasType("ResponseIdRefuser", Callable[[str], str | None])


@dataclass(frozen=True, slots=True)
class BatchFileResponseIdRefused:
    line_number: int
    detail: str


BatchFileValidationFailure = (
    BatchFileTooLarge
    | BatchFileTooManyRecords
    | BatchFileWrongExtension
    | BatchFileEmpty
    | BatchFileInvalidJsonLine
    | BatchFileLineNotObject
    | BatchFileMissingLineKey
    | BatchFileResponseIdRefused
)


def _file_size_bytes(file_source: bytes | BinaryIO) -> int:
    if isinstance(file_source, bytes):
        return len(file_source)
    file_source.seek(0, 2)
    size: Final = file_source.tell()
    file_source.seek(0)
    return size


def _iter_lines(file_source: bytes | BinaryIO) -> Iterator[bytes]:
    if isinstance(file_source, bytes):
        return iter(file_source.splitlines())
    file_source.seek(0)
    return iter(file_source)


def _comparison_response_id(fields: Mapping[str, object]) -> object:
    options: Final = as_str_mapping(fields.get("prompt_cache_options"))
    return None if options is None else options.get("comparison_response_id")


def _response_ids_in(fields: Mapping[str, object]) -> tuple[object, ...]:
    return (fields.get("previous_response_id"), _comparison_response_id(fields))


def _targets_responses(url: object) -> bool:
    return isinstance(url, str) and urlsplit(url).path.rstrip("/").endswith("/responses")


def _addressed_response_ids(body: Mapping[str, object], merges_extra_body: bool) -> tuple[str, ...]:
    """A provider runs a row's top-level ids, while LiteLLM also merges the ``extra_body`` ids over them."""
    extra_body: Final = as_str_mapping(body.get("extra_body")) if merges_extra_body else None
    candidates: Final = (*_response_ids_in(body), *(() if extra_body is None else _response_ids_in(extra_body)))
    return tuple(candidate for candidate in candidates if isinstance(candidate, str) and candidate)


def _response_id_refusal_in(
    body: Mapping[str, object], refuse_response_id: ResponseIdRefuser, merges_extra_body: bool
) -> str | None:
    refusals: Final = (
        refuse_response_id(response_id) for response_id in _addressed_response_ids(body, merges_extra_body)
    )
    return next((refusal for refusal in refusals if refusal is not None), None)


def _refused_response_id(
    line_number: int, parsed: Mapping[str, object], refuse_response_id: ResponseIdRefuser, merges_extra_body: bool
) -> BatchFileResponseIdRefused | None:
    body: Final = as_str_mapping(parsed.get("body")) if _targets_responses(parsed.get("url")) else None
    detail: Final = None if body is None else _response_id_refusal_in(body, refuse_response_id, merges_extra_body)
    return None if detail is None else BatchFileResponseIdRefused(line_number=line_number, detail=detail)


def _parsed_object(raw_line: bytes) -> Mapping[str, object] | None:
    try:
        return as_str_mapping(_DECODED_LINE.validate_python(json.loads(raw_line)))
    except (ValueError, RecursionError):
        return None


def _numbered_objects(file_source: bytes | BinaryIO) -> Iterator[tuple[int, Mapping[str, object]]]:
    candidates: Final = (
        (line_number, _parsed_object(raw_line))
        for line_number, raw_line in enumerate(_iter_lines(file_source), start=1)
        if raw_line.strip()
    )
    return ((line_number, parsed) for line_number, parsed in candidates if parsed is not None)


def first_line_naming_a_refused_response_id(
    file_source: bytes | BinaryIO, refuse_response_id: ResponseIdRefuser
) -> BatchFileResponseIdRefused | None:
    refusals: Final = (
        _refused_response_id(line_number, parsed, refuse_response_id, merges_extra_body=True)
        for line_number, parsed in _numbered_objects(file_source)
    )
    return next((refusal for refusal in refusals if refusal is not None), None)


def _check_line(
    line_number: int,
    raw_line: bytes,
    line_shape: BatchLineShape,
    refuse_response_id: ResponseIdRefuser | None,
) -> BatchFileValidationFailure | None:
    try:
        parsed: Final = as_str_mapping(_DECODED_LINE.validate_python(json.loads(raw_line)))
    except (ValueError, RecursionError):
        return BatchFileInvalidJsonLine(line_number=line_number)
    if parsed is None:
        return BatchFileLineNotObject(line_number=line_number)
    missing: Final = next((key for key in line_shape.required_keys if key not in parsed), None)
    if missing is not None:
        return BatchFileMissingLineKey(line_number=line_number, key=missing, line_shape=line_shape)
    if refuse_response_id is None:
        return None
    return _refused_response_id(line_number, parsed, refuse_response_id, merges_extra_body=False)


def _check_record(
    record_number: int,
    line_number: int,
    raw_line: bytes,
    line_shape: BatchLineShape,
    max_records: FileUsageLimit | None,
    refuse_response_id: ResponseIdRefuser | None,
) -> BatchFileValidationFailure | None:
    if max_records is not None and record_number > max_records.value:
        return BatchFileTooManyRecords(limit=max_records)
    return _check_line(line_number, raw_line, line_shape, refuse_response_id)


def _scan_lines(
    file_source: bytes | BinaryIO,
    line_shape: BatchLineShape,
    max_records: FileUsageLimit | None,
    refuse_response_id: ResponseIdRefuser | None,
) -> BatchFileValidationFailure | None:
    content_lines: Final = (
        (line_number, raw_line)
        for line_number, raw_line in enumerate(_iter_lines(file_source), start=1)
        if raw_line.strip()
    )
    first_line: Final = next(content_lines, None)
    if first_line is None:
        return BatchFileEmpty()
    failures: Final = (
        _check_record(record_number, line_number, raw_line, line_shape, max_records, refuse_response_id)
        for record_number, (line_number, raw_line) in enumerate(chain((first_line,), content_lines), start=1)
    )
    return next((failure for failure in failures if failure is not None), None)


def check_batch_file_upload(
    filename: str | None,
    file_source: bytes | BinaryIO,
    max_batch_file_size_mb: int | None,
    line_shape: BatchLineShape = BATCH_LINE_SHAPE,
    max_records: FileUsageLimit | None = None,
    refuse_response_id: ResponseIdRefuser | None = None,
) -> BatchFileValidationFailure | None:
    if filename is None or not filename.lower().endswith(".jsonl"):
        return BatchFileWrongExtension(filename=filename or "")
    if max_batch_file_size_mb is not None and max_batch_file_size_mb > 0:
        size_bytes: Final = _file_size_bytes(file_source)
        if size_bytes > max_batch_file_size_mb * _MB:
            return BatchFileTooLarge(size_bytes=size_bytes, limit_mb=max_batch_file_size_mb)
    scan_failure: Final = _scan_lines(file_source, line_shape, max_records, refuse_response_id)
    if not isinstance(file_source, bytes):
        file_source.seek(0)
    return scan_failure


def raise_batch_file_validation_failure(failure: BatchFileValidationFailure) -> NoReturn:
    match failure:
        case BatchFileTooLarge(size_bytes=size_bytes, limit_mb=limit_mb):
            raise ProxyException(
                message=(
                    f"Batch input file is {size_bytes / _MB:.1f} MB, which exceeds the configured "
                    f"max_batch_file_size_mb of {limit_mb} MB. The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param="file",
                code=413,
            )
        case BatchFileTooManyRecords(limit=limit):
            raise ProxyException(
                message=(
                    f"Batch input file has more than {limit.value} records, which exceeds the "
                    f"{limit.setting} of {limit.value} set {describe_limit_source(limit.source)}. "
                    "The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param="file",
                code=413,
            )
        case BatchFileWrongExtension(filename=filename):
            raise ProxyException(
                message=(
                    f"Invalid file format for Batch API: '{filename}'. "
                    "Batch input files must be .jsonl files. The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param="file",
                code=400,
            )
        case BatchFileEmpty():
            raise ProxyException(
                message="Batch input file has no request lines. The file was not forwarded to the provider.",
                type="invalid_request_error",
                param="file",
                code=400,
            )
        case BatchFileInvalidJsonLine(line_number=line_number):
            raise ProxyException(
                message=(
                    f"Batch input file line {line_number} is not valid JSON. "
                    "The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param="file",
                code=400,
            )
        case BatchFileLineNotObject(line_number=line_number):
            raise ProxyException(
                message=(
                    f"Batch input file line {line_number} must be a JSON object. "
                    "The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param="file",
                code=400,
            )
        case BatchFileMissingLineKey(line_number=line_number, key=key, line_shape=line_shape):
            raise ProxyException(
                message=(
                    f"Missing required parameter: '{key}' (batch input file line {line_number}). "
                    f"{line_shape.hint}. "
                    "The file was not forwarded to the provider."
                ),
                type="invalid_request_error",
                param=key,
                code=400,
            )
        case BatchFileResponseIdRefused():
            raise _response_id_refused(failure, "The file was not forwarded to the provider.")
        case _:
            assert_never(failure)


def _response_id_refused(failure: BatchFileResponseIdRefused, outcome: str) -> ProxyException:
    return ProxyException(
        message=(
            f"Batch input file line {failure.line_number} names a response id this key may not use. "
            f"{failure.detail} {outcome}"
        ),
        type="permission_error",
        param="file",
        code=403,
    )


def raise_response_id_refused_at_batch_create(failure: BatchFileResponseIdRefused) -> NoReturn:
    raise _response_id_refused(failure, "The batch was not created.")
