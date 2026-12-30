"""
Hold the rows of a batch input file to the vector store allowlist a direct call with the same body meets.

Runs after ``batch_file_validation.check_batch_file_upload``, so every line here is already known to parse as a
JSON object.
"""

import asyncio
import json
from collections.abc import Iterator, Mapping
from itertools import islice
from typing import BinaryIO, Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import names_vector_stores, vector_store_access_check_for_request
from litellm.proxy.openai_files_endpoints.batch_file_validation import iter_lines

_DECODED_LINE: Final = TypeAdapter(object)
_LINES_PER_READ: Final = 1024


def _row_body(raw_line: bytes) -> Mapping[str, object] | None:
    row: Final = as_str_mapping(_DECODED_LINE.validate_python(json.loads(raw_line)))
    return as_str_mapping(row.get("body")) if row is not None else None


def _bodies_naming_vector_stores(lines: Iterator[bytes]) -> tuple[Mapping[str, object], ...] | None:
    """The next read's row bodies that name a vector store, or None once the file is exhausted."""
    raw_lines: Final = tuple(islice(lines, _LINES_PER_READ))
    if not raw_lines:
        return None
    bodies: Final = (_row_body(raw_line) for raw_line in raw_lines if raw_line.strip())
    return tuple(body for body in bodies if body is not None and names_vector_stores(body))


async def refuse_batch_rows_naming_vector_stores_the_key_may_not_use(
    file_source: bytes | BinaryIO, user_api_key_dict: UserAPIKeyAuth
) -> None:
    lines: Final = iter_lines(file_source)
    try:
        while (bodies := await asyncio.to_thread(_bodies_naming_vector_stores, lines)) is not None:
            for body in bodies:
                await vector_store_access_check_for_request(body, user_api_key_dict)
    finally:
        if not isinstance(file_source, bytes):
            file_source.seek(0)
