"""
Hold the rows of a batch input file to the vector store allowlist a direct call with the same body meets.

Runs after ``batch_file_validation.check_batch_file_upload``, so every line here is already known to parse as a
JSON object.
"""

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import BinaryIO, Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import RequestedVectorStoreIds, caller_vector_store_access
from litellm.proxy.openai_files_endpoints.batch_file_validation import iter_lines

_DECODED_LINE: Final = TypeAdapter(object)


def _row_body(raw_line: bytes) -> Mapping[str, object] | None:
    row: Final = as_str_mapping(_DECODED_LINE.validate_python(json.loads(raw_line)))
    return as_str_mapping(row.get("body")) if row is not None else None


def _vector_store_ids_named_by_rows(
    file_source: bytes | BinaryIO, requested_ids: Callable[[Mapping[str, object]], RequestedVectorStoreIds]
) -> tuple[RequestedVectorStoreIds, ...]:
    bodies: Final = (_row_body(raw_line) for raw_line in iter_lines(file_source) if raw_line.strip())
    requested: Final = (requested_ids(body) for body in bodies if body is not None)
    return tuple(dict.fromkeys(ids for ids in requested if ids != ()))


async def refuse_batch_rows_naming_vector_stores_the_key_may_not_use(
    file_source: bytes | BinaryIO, user_api_key_dict: UserAPIKeyAuth
) -> None:
    access: Final = caller_vector_store_access(user_api_key_dict)
    try:
        requested: Final = await asyncio.to_thread(_vector_store_ids_named_by_rows, file_source, access.requested_ids)
    finally:
        if not isinstance(file_source, bytes):
            file_source.seek(0)
    await access.check(requested)
