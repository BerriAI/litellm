import asyncio
import base64
import functools
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException
from openai import APIConnectionError
from pydantic import TypeAdapter

if TYPE_CHECKING:
    from litellm.types.utils import LiteLLMBatch

from litellm_enterprise.proxy.hooks.managed_files import (
    PROXY_LiteLLMManagedFiles,
    _provider_file_retrieve_credentials,
)

from litellm import Router
from litellm.caching import DualCache
from litellm.constants import UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.prompt_templates.file_id_utils import get_format_from_file_id
from litellm.proxy._types import CallTypes, LiteLLM_ManagedFileTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.openai_files_endpoints.common_utils import (
    BATCH_CREATE_HIDDEN_PARAM,
    BATCH_CREATE_MODEL_HIDDEN_PARAM,
    BATCH_CREATE_PROVIDER_HIDDEN_PARAM,
    TeamProviderDeployment,
    convert_b64_uid_to_unified_uid,
    encode_file_id_with_model,
    get_models_from_unified_file_id,
    is_base64_encoded_unified_file_id,
    prepare_data_with_credentials,
    provider_file_id_from_managed_id,
)
from litellm.types.llms.openai import OpenAIFileObject
from litellm.types.utils import CallTypesLiteral
from tests.unit.litellm_core_utils.attribute_forwarder import AttributeForwarder


class _InMemoryManagedFileTable:
    def __init__(self, *rows: LiteLLM_ManagedFileTable) -> None:
        self.rows: dict[str, LiteLLM_ManagedFileTable] = {
            row.unified_file_id: row for row in rows
        }
        self.find_first_calls: list[Mapping[str, object]] = []
        self.find_many_calls: list[Mapping[str, object]] = []
        self.upsert_calls: list[
            tuple[Mapping[str, object], Mapping[str, Mapping[str, object]]]
        ] = []
        self.update_many_calls: list[
            tuple[Mapping[str, object], Mapping[str, object]]
        ] = []

    async def find_first(
        self, where: Mapping[str, object]
    ) -> LiteLLM_ManagedFileTable | None:
        self.find_first_calls.append(where)
        or_filters: Final = where.get("OR")
        if isinstance(or_filters, list):
            for clause in or_filters:
                if (matched := await self.find_first(clause)) is not None:
                    return matched
            return None
        unified_file_id: Final = where.get("unified_file_id")
        if isinstance(unified_file_id, str):
            return self.rows.get(unified_file_id)
        if isinstance(unified_file_id, Mapping):
            return next((self.rows[uid] for uid in unified_file_id.get("in", ()) if uid in self.rows), None)
        raw_file_filter: Final = where.get("flat_model_file_ids")
        if isinstance(raw_file_filter, Mapping):
            raw_file_id: Final = raw_file_filter.get("has")
            if isinstance(raw_file_id, str):
                return next(
                    (row for row in self.rows.values() if raw_file_id in row.flat_model_file_ids),
                    None,
                )
            raw_file_ids: Final = raw_file_filter.get("hasSome")
            if isinstance(raw_file_ids, list):
                return next(
                    (row for row in self.rows.values() if set(raw_file_ids) & set(row.flat_model_file_ids)),
                    None,
                )
        return None

    async def upsert(
        self,
        where: Mapping[str, object],
        data: Mapping[str, Mapping[str, object]],
    ) -> LiteLLM_ManagedFileTable:
        self.upsert_calls.append((where, data))
        unified_file_id: Final = cast(str, where["unified_file_id"])
        previous_row: Final = self.rows.get(unified_file_id)
        values: Final = {
            **(
                cast(dict[str, object], previous_row.model_dump())
                if previous_row is not None
                else {}
            ),
            **data["update" if previous_row is not None else "create"],
        }
        raw_model_mappings: Final = values.get("model_mappings", "{}")
        model_mappings: Final = (
            cast(dict[str, str], json.loads(raw_model_mappings))
            if isinstance(raw_model_mappings, str)
            else cast(dict[str, str], raw_model_mappings)
        )
        raw_file_object: Final = values.get("file_object")
        file_object: Final = cast(
            dict[str, object] | None,
            json.loads(raw_file_object)
            if isinstance(raw_file_object, str)
            else raw_file_object,
        )
        row: Final = LiteLLM_ManagedFileTable.model_validate(
            {
                **values,
                "file_object": file_object,
                "model_mappings": model_mappings,
            }
        )
        self.rows[unified_file_id] = row
        return row

    async def update_many(
        self,
        where: Mapping[str, object],
        data: Mapping[str, object],
    ) -> int:
        self.update_many_calls.append((where, data))
        unified_file_id: Final = cast(str, where["unified_file_id"])
        existing_row: Final = self.rows.get(unified_file_id)
        if existing_row is None:
            return 0
        expected_file_object: Final = where.get("file_object")
        if isinstance(expected_file_object, Mapping) and json.loads(cast(str, expected_file_object["equals"])) != (
            None if existing_row.file_object is None else existing_row.file_object.model_dump(mode="json")
        ):
            return 0
        file_object: Final = OpenAIFileObject.model_validate(
            json.loads(cast(str, data["file_object"]))
        )
        self.rows[unified_file_id] = existing_row.model_copy(
            update={"file_object": file_object}
        )
        return 1

    async def delete(
        self, where: Mapping[str, object]
    ) -> LiteLLM_ManagedFileTable | None:
        return self.rows.pop(cast(str, where["unified_file_id"]), None)

    async def find_many(
        self,
        where: Mapping[str, object],
        **_query: object,
    ) -> list[LiteLLM_ManagedFileTable]:
        self.find_many_calls.append(where)
        unified_file_ids: Final = where.get("unified_file_id")
        if isinstance(unified_file_ids, Mapping) and "in" in unified_file_ids:
            return [row for row in self.rows.values() if row.unified_file_id in unified_file_ids["in"]]
        raw_file_ids: Final = where.get("flat_model_file_ids")
        if isinstance(raw_file_ids, Mapping) and "hasSome" in raw_file_ids:
            return [
                row for row in self.rows.values() if not set(row.flat_model_file_ids).isdisjoint(raw_file_ids["hasSome"])
            ]
        if "OR" not in where or len(where) != 1:
            return list(self.rows.values())
        return [
            row
            for row in self.rows.values()
            if await _InMemoryManagedFileTable(row).find_first(where) is not None
        ]


class _InMemoryManagedObjectTable:
    async def find_first(self, where: Mapping[str, object]) -> None:
        return None

    async def update_many(
        self, where: Mapping[str, object], data: Mapping[str, object]
    ) -> int:
        return 0

    async def upsert(
        self,
        where: Mapping[str, object],
        data: Mapping[str, object],
    ) -> None:
        return None


class _InMemoryManagedFilesDatabase:
    def __init__(self, managed_file_table: _InMemoryManagedFileTable) -> None:
        self.litellm_managedfiletable: Final = managed_file_table
        self.litellm_managedobjecttable: Final = _InMemoryManagedObjectTable()


class _InMemoryManagedFilesPrismaClient:
    def __init__(self, managed_file_table: _InMemoryManagedFileTable) -> None:
        self.db: Final = _InMemoryManagedFilesDatabase(managed_file_table)
        self.writer_db: Final = self.db


def _managed_files_with_fake_prisma(
    *rows: LiteLLM_ManagedFileTable,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[PROXY_LiteLLMManagedFiles, _InMemoryManagedFileTable]:
    managed_file_table: Final = _InMemoryManagedFileTable(*rows)
    prisma_client: Final = _InMemoryManagedFilesPrismaClient(managed_file_table)
    managed_files: Final = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client, sleep=sleep
    )
    return managed_files, managed_file_table


def _marked_fallback_file_row(
    *,
    size_bytes: int = 0,
    created_at: int = 123,
) -> LiteLLM_ManagedFileTable:
    from litellm.types.llms.openai import OpenAIFileObject

    file_object: Final = OpenAIFileObject(
        id="unified-output",
        object="file",
        bytes=size_bytes,
        created_at=created_at,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
        litellm_details_fallback=True,
    )
    return LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=file_object,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
        team_id="team-123",
    )


def _batch_response_for_output_listing() -> "LiteLLMBatch":
    from openai.types.batch import BatchRequestCounts

    from litellm.types.utils import LiteLLMBatch

    response: Final = LiteLLMBatch(
        id="batch-123",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="input-file",
        object="batch",
        status="completed",
        output_file_id="provider-output",
        request_counts=BatchRequestCounts(completed=1, failed=0, total=1),
    )
    response.hidden_params = {
        "model_id": "model-123",
        "model_name": "bedrock/model-x",
    }
    return response


async def _resolve_batch_for_output_listing(
    managed_files: PROXY_LiteLLMManagedFiles,
    response: "LiteLLMBatch",
) -> "LiteLLMBatch | None":
    from litellm.proxy._types import UserAPIKeyAuth

    return await managed_files._resolve_listed_batch(
        row=SimpleNamespace(
            unified_object_id="batch-row",
            created_by="user-123",
            team_id="team-123",
        ),
        batch_obj=response,
        unified_id_by_raw_id={},
        user_api_key_dict=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
    )


def test_provider_credentials_warning_sanitizes_newlines(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model_id: Final = "deployment-123\nforged warning"
    router: Final = MagicMock()
    router.registry.return_value.credentials.side_effect = RuntimeError(
        "credential lookup failed\nforged warning"
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        credentials: Final = _provider_file_retrieve_credentials(
            llm_router=router,
            model_id=model_id,
        )

    warnings: Final = tuple(
        record.getMessage()
        for record in caplog.records
        if "Failed to retrieve credentials for provider file" in record.getMessage()
    )
    assert credentials is None
    assert warnings == (
        "Failed to retrieve credentials for provider file "
        "model_id=deployment-123forged warning: credential lookup failedforged warning",
    )
    assert all("\n" not in warning and "\r" not in warning for warning in warnings)


def test_get_file_ids_from_messages():
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this recording?"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCxmYzdmMmVhNS0wZjUwLTQ5ZjYtODljMS03ZTZhNTRiMTIxMzg",
                    },
                },
            ],
        },
    ]
    file_ids = proxy_managed_files.get_file_ids_from_messages(messages)
    assert file_ids == [
        "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCxmYzdmMmVhNS0wZjUwLTQ5ZjYtODljMS03ZTZhNTRiMTIxMzg"
    ]


def test_get_file_ids_from_messages_skips_bedrock_content_blocks_without_type():
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"text": "What is Apptio?"},
                {
                    "toolResult": {
                        "toolUseId": "tooluse_123",
                        "status": "success",
                        "content": [
                            {
                                "searchResult": {
                                    "source": "source",
                                    "title": "title",
                                    "content": [{"text": "snippet"}],
                                    "citations": {"enabled": True},
                                }
                            }
                        ],
                    }
                },
                {"type": "file", "file": {"file_id": "file-keep"}},
            ],
        }
    ]
    file_ids = proxy_managed_files.get_file_ids_from_messages(messages)
    assert file_ids == ["file-keep"]


@pytest.mark.asyncio
async def test_async_pre_call_hook_batch_retrieve():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    return_value = MagicMock()
    return_value.created_by = "123"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = return_value
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )
    data = {
        "user_api_key_dict": UserAPIKeyAuth(
            user_id="123", parent_otel_span=MagicMock()
        ),
        "data": {
            "batch_id": "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDpteS1nZW5lcmFsLWF6dXJlLWRlcGxveW1lbnQ7bGxtX2JhdGNoX2lkOmJhdGNoX2EzMjJiNmJhLWFjN2UtNDg4OC05MjljLTFhZDM0NDJmMDZlZA",
        },
        "call_type": "aretrieve_batch",
        "cache": MagicMock(),
    }
    response = await proxy_managed_files.async_pre_call_hook(**data)
    assert response["batch_id"] == "batch_a322b6ba-ac7e-4888-929c-1ad3442f06ed"
    assert response["model"] == "my-general-azure-deployment"


@pytest.mark.asyncio
async def test_list_user_batches_limit_zero_returns_empty_page_without_db_query():
    """OpenAI parity for GET /v1/batches?limit=0: an empty page, never the
    default page of 20 (issue #37149). `min(limit or 20, 100)` treated 0 as
    unset before this regression guard existed."""
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = MagicMock()
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=prisma_client)

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="123"),
        limit=0,
    )

    assert page == {"object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False}
    prisma_client.db.litellm_managedobjecttable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_forget_unified_file_id_drops_the_cached_and_stored_owner_row() -> None:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_managedfiletable.find_many = AsyncMock(
        return_value=[
            MagicMock(unified_file_id="file-team-a", flat_model_file_ids=["file-team-a"]),
            MagicMock(unified_file_id="managed-two-copies", flat_model_file_ids=["file-team-a", "file-b"]),
        ]
    )
    prisma_client.db.litellm_managedfiletable.delete_many = AsyncMock(return_value=1)
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=prisma_client)
    await proxy_managed_files.internal_usage_cache.async_set_cache(
        key="file-team-a",
        value=LiteLLM_ManagedFileTable(
            unified_file_id="file-team-a",
            model_mappings={"_provider_upload_openai": "file-team-a"},
            flat_model_file_ids=["file-team-a"],
            created_by="user-a",
            team_id="team-a",
        ).model_dump(),
    )
    cached_before: Final = await proxy_managed_files.get_unified_file_id("file-team-a")

    await proxy_managed_files.forget_unified_file_id(file_id="file-team-a", litellm_parent_otel_span=None)

    assert cached_before is not None and cached_before.team_id == "team-a"
    assert await proxy_managed_files.get_unified_file_id("file-team-a") is None
    prisma_client.db.litellm_managedfiletable.delete_many.assert_awaited_once_with(
        where={"unified_file_id": {"in": ["file-team-a"]}}
    )


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_resolves_model_id_from_litellm_metadata():
    """
    For batch operations the router stores model_info under
    kwargs["litellm_metadata"]["model_info"] (not top-level kwargs["model_info"]).
    async_pre_call_deployment_hook must check both locations so the managed
    file ID is resolved to the provider-specific file ID.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    managed_file_id = "managed-file-abc"
    model_id = "deployment-xyz"
    provider_file_id = "gs://bucket/path/to/file.jsonl"

    # model_info is nested under litellm_metadata (batch path)
    kwargs = {
        "input_file_id": managed_file_id,
        "model_file_id_mapping": {
            managed_file_id: {model_id: provider_file_id},
        },
        "litellm_metadata": {
            "model_info": {"id": model_id},
        },
    }

    result = await proxy_managed_files.async_pre_call_deployment_hook(
        kwargs=kwargs, call_type=CallTypes.acreate_batch
    )

    assert (
        result["input_file_id"] == provider_file_id
    ), f"Expected provider file ID '{provider_file_id}', got '{result['input_file_id']}'"


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_prefers_top_level_model_info():
    """
    When model_info exists at top-level kwargs, async_pre_call_deployment_hook
    should use it without falling back to litellm_metadata.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    managed_file_id = "managed-file-abc"
    top_level_model_id = "deployment-top"
    nested_model_id = "deployment-nested"
    top_level_provider_file = "file-top-123"
    nested_provider_file = "file-nested-456"

    kwargs = {
        "input_file_id": managed_file_id,
        "model_file_id_mapping": {
            managed_file_id: {
                top_level_model_id: top_level_provider_file,
                nested_model_id: nested_provider_file,
            },
        },
        "model_info": {"id": top_level_model_id},
        "litellm_metadata": {
            "model_info": {"id": nested_model_id},
        },
    }

    result = await proxy_managed_files.async_pre_call_deployment_hook(
        kwargs=kwargs, call_type=CallTypes.acreate_batch
    )

    assert (
        result["input_file_id"] == top_level_provider_file
    ), "Should prefer top-level model_info over litellm_metadata"


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_reads_model_info_that_forwards_its_fields():
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=MagicMock())
    kwargs: Final = {
        "input_file_id": "managed-file-abc",
        "model_file_id_mapping": {"managed-file-abc": {"deployment-xyz": "file-provider-123"}},
        "model_info": AttributeForwarder({"id": "deployment-xyz"}),
    }

    result: Final = await proxy_managed_files.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.acreate_batch)

    assert result["input_file_id"] == "file-provider-123"


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_no_model_info_leaves_file_id_unchanged():
    """
    When model_info is absent from both top-level and litellm_metadata,
    the managed file ID should remain unchanged.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    managed_file_id = "managed-file-abc"

    kwargs = {
        "input_file_id": managed_file_id,
        "model_file_id_mapping": {
            managed_file_id: {"some-model": "provider-file-xyz"},
        },
    }

    result = await proxy_managed_files.async_pre_call_deployment_hook(
        kwargs=kwargs, call_type=CallTypes.acreate_batch
    )

    assert (
        result["input_file_id"] == managed_file_id
    ), "File ID should remain unchanged when model_info is not available"


# def test_list_managed_files():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Create some test files
#     file1 = proxy_managed_files.create_file(
#         file=("test1.txt", b"test content 1", "text/plain"),
#         purpose="assistants"
#     )
#     file2 = proxy_managed_files.create_file(
#         file=("test2.pdf", b"test content 2", "application/pdf"),
#         purpose="assistants"
#     )

#     # List all files
#     files = proxy_managed_files.list_files()

#     # Verify response
#     assert len(files) == 2
#     assert all(f.id.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value) for f in files)
#     assert any(f.filename == "test1.txt" for f in files)
#     assert any(f.filename == "test2.pdf" for f in files)
#     assert all(f.purpose == "assistants" for f in files)

# def test_retrieve_managed_file():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Create a test file
#     test_content = b"test content for retrieve"
#     created_file = proxy_managed_files.create_file(
#         file=("test.txt", test_content, "text/plain"),
#         purpose="assistants"
#     )

#     # Retrieve the file
#     retrieved_file = proxy_managed_files.retrieve_file(created_file.id)

#     # Verify response
#     assert retrieved_file.id == created_file.id
#     assert retrieved_file.filename == "test.txt"
#     assert retrieved_file.purpose == "assistants"
#     assert retrieved_file.bytes == len(test_content)
#     assert retrieved_file.status == "uploaded"

# def test_delete_managed_file():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Create a test file
#     created_file = proxy_managed_files.create_file(
#         file=("test.txt", b"test content", "text/plain"),
#         purpose="assistants"
#     )

#     # Delete the file
#     deleted_file = proxy_managed_files.delete_file(created_file.id)

#     # Verify deletion
#     assert deleted_file.id == created_file.id
#     assert deleted_file.deleted == True

#     # Verify file is no longer retrievable
#     with pytest.raises(Exception):
#         proxy_managed_files.retrieve_file(created_file.id)

#     # Verify file is not in list
#     files = proxy_managed_files.list_files()
#     assert created_file.id not in [f.id for f in files]

# def test_retrieve_nonexistent_file():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Try to retrieve a non-existent file
#     with pytest.raises(Exception):
#         proxy_managed_files.retrieve_file("nonexistent-file-id")

# def test_delete_nonexistent_file():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Try to delete a non-existent file
#     with pytest.raises(Exception):
#         proxy_managed_files.delete_file("nonexistent-file-id")

# def test_list_files_with_purpose_filter():
#     proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache())

#     # Create files with different purposes
#     file1 = proxy_managed_files.create_file(
#         file=("test1.txt", b"test content 1", "text/plain"),
#         purpose="assistants"
#     )
#     file2 = proxy_managed_files.create_file(
#         file=("test2.pdf", b"test content 2", "application/pdf"),
#         purpose="batch"
#     )

#     # List files with purpose filter
#     assistant_files = proxy_managed_files.list_files(purpose="assistants")
#     batch_files = proxy_managed_files.list_files(purpose="batch")

#     # Verify filtering
#     assert len(assistant_files) == 1
#     assert len(batch_files) == 1
#     assert assistant_files[0].id == file1.id
#     assert batch_files[0].id == file2.id


@pytest.mark.asyncio
async def test_async_post_call_success_hook_for_unified_finetuning_job():
    from litellm.types.utils import LiteLLMFineTuningJob

    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9vY3RldC1zdHJlYW07dW5pZmllZF9pZCxiZTQ0ZDVlYi1mNDU3LTRiNzktOWM4My01N2QxMTMxYWM0YzY7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00LjEtb3BlbmFpO2xsbV9vdXRwdXRfZmlsZV9pZCxmaWxlLURKMnQ0OWZlQ2NTQk5vNG9oekZ6NGc7bGxtX291dHB1dF9maWxlX21vZGVsX2lkLGRiNjY5ODcwNzdkZTdmYzZjNzAzY2Y1MDczMGU2MmNkOWQ3YTU1N2NlNjVmMDUzNTFkYTM4YTA3ZjBlZDEyNzQ"
    provider_ft_job = LiteLLMFineTuningJob(
        object="fine_tuning.job",
        id="ftjob-0kEBV5b4sPrFcMnuzmYSzU1G",
        model="gpt-3.5-turbo-0613",
        created_at=1692779769,
        finished_at=None,
        fine_tuned_model=None,
        organization_id="org-dUVLhaAQ37YCGwVC2QVY8sdB",
        result_files=[],
        status="validating_files",
        validation_file=None,
        training_file="file-azQuKMLAmiFdEjxpCcbI11zF",
        hyperparameters={"n_epochs": 8},
        trained_tokens=None,
        seed=0,
    )
    provider_ft_job._hidden_params = {
        "unified_file_id": unified_file_id,
        "model_id": "gpt-3.5-turbo-0613",
    }
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=AsyncMock()
    )
    data = {
        "user_api_key_dict": {"parent_otel_span": MagicMock()},
    }

    response = await proxy_managed_files.async_post_call_success_hook(
        data=data,
        user_api_key_dict=MagicMock(),
        response=provider_ft_job,
    )

    assert isinstance(response, LiteLLMFineTuningJob)
    assert is_base64_encoded_unified_file_id(response.id)


@pytest.mark.asyncio
async def test_async_pre_call_hook_for_unified_finetuning_job():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    return_value = MagicMock()
    return_value.created_by = "123"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = return_value
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )
    data = {
        "user_api_key_dict": UserAPIKeyAuth(
            user_id="123", parent_otel_span=MagicMock()
        ),
        "data": {
            "fine_tuning_job_id": "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDo0OTIxODU4MWY3OGViZTllZjE4NDE0ZmE0ZjdmYjlmYTc0YzA5NWVkMTEyY2E4NDBkZDU2ZGZmZTliZDMwZGQxO2dlbmVyaWNfcmVzcG9uc2VfaWQ6ZnRqb2ItalRCeXM3YlZzYnlaRE93TDlHbHBZcVhS",
        },
        "call_type": "acancel_fine_tuning_job",
        "cache": MagicMock(),
    }

    response = await proxy_managed_files.async_pre_call_hook(**data)
    assert response["fine_tuning_job_id"] == "ftjob-jTBys7bVsbyZDOwL9GlpYqXR"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type", ["afile_content", "afile_delete", "afile_retrieve"]
)
async def test_can_user_call_unified_file_id(call_type):
    """
    Test that on file retrieve, delete, and content we check if the user has access to the file
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    return_value = MagicMock()
    return_value.created_by = "123"
    prisma_client.db.litellm_managedfiletable.find_first.return_value = return_value
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )
    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9vY3RldC1zdHJlYW07dW5pZmllZF9pZCxmMTNlNDAzZS01YWM3LTRhZjktOGQzNS0wNDgwZDMxOTgyYTg7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00by1taW5pLW9wZW5haTtsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1Ib3UxZDFXc3c1SDNKcjFMYllpZDJiO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxmODBiNWU2NzQ1NzdkNjkyMjM4YmVhNTIxZDdiMGI5ZGYyY2FmMTEwMTU2YmU5YzBjM2NjMmNkNTBjOTM1ZDI0"

    with pytest.raises(HTTPException):
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="456", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"file_id": unified_file_id},
            call_type=call_type,
        )


@pytest.mark.asyncio
async def test_router_acreate_batch_only_selects_from_file_id_mapping(monkeypatch):
    """
    Test that router.acreate_batch only selects model_id from the file_id_mapping
    """
    import litellm

    prisma_client = AsyncMock()
    return_value = MagicMock()
    return_value.created_by = "123"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = return_value
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [proxy_managed_files],
    )

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_info": {"id": "1234"},
            },
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_info": {"id": "5678"},
            },
        ],
    )

    file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9vY3RldC1zdHJlYW07dW5pZmllZF9pZCw2YmQ4ZjhhYS02NmEzLTRmY2MtOTIxZS1lMTYwYzIzZWZjNzU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1MTENVRkI1MnVUTWE5aE5ZanRldzlWO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxmMzJlNWQ0OC05YWZmLTQ5YjMtOWE1Ny0zYzJhN2JjN2NjMmE"

    model_file_id_mapping = {file_id: {"5678": "file-LLCUFB52uTMa9hNYjtew9V"}}

    with patch.object(
        litellm, "acreate_batch", return_value=AsyncMock()
    ) as mock_acreate_batch:
        for _ in range(1000):
            await router.acreate_batch(
                model="gpt-5-mini",
                input_file_id=file_id,
                model_file_id_mapping=model_file_id_mapping,
            )

            mock_acreate_batch.assert_called()
            assert "5678" in json.dumps(mock_acreate_batch.call_args.kwargs)


@pytest.mark.asyncio
async def test_output_file_id_for_batch_retrieve():
    from openai.types.batch import BatchRequestCounts

    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject
    from litellm.types.utils import LiteLLMBatch

    batch = LiteLLMBatch(
        id="bGl0ZWxsbV9wcm94eTttb2RlbF9pZDoxMjM0NTY3OTtsbG1fYmF0Y2hfaWQ6YmF0Y2hfNjg1YzVlNWQ2Mzk4ODE5MGI4NWJkYjIxNDdiYTEzMWQ",
        completion_window="24h",
        created_at=1750883933,
        endpoint="/v1/chat/completions",
        input_file_id="file-8ci8gux8s7oES7GydYvnMG",
        object="batch",
        status="completed",
        cancelled_at=None,
        cancelling_at=None,
        completed_at=1750883939,
        error_file_id=None,
        errors=None,
        expired_at=None,
        expires_at=1750970333,
        failed_at=None,
        finalizing_at=1750883938,
        in_progress_at=1750883934,
        metadata={"description": "nightly eval job"},
        output_file_id="file-3BZYhmdJQ3V2oZPAtQsEax",
        request_counts=BatchRequestCounts(completed=1, failed=0, total=1),
        usage=None,
    )

    batch._hidden_params = {
        "litellm_call_id": "dcd789e0-c0ad-4244-9564-4e611448d650",
        "api_base": "https://api.openai.com",
        "model_id": "12345679",
        "response_cost": 0.0,
        "additional_headers": {},
        "litellm_model_name": "gpt-5.5",
        "unified_batch_id": "litellm_proxy;model_id:12345679;llm_batch_id:batch_685c5e5d63988190b85bdb2147ba131d",
    }
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    provider_file_object = OpenAIFileObject(
        id="file-provider-output",
        object="file",
        bytes=123,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            return_value=provider_file_object,
        ),
    ):
        response = await proxy_managed_files.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            response=batch,
        )

    output_file_id = cast(str, cast(LiteLLMBatch, response).output_file_id)
    assert not output_file_id.startswith("file-")
    stored_file_object = managed_file_table.rows[output_file_id].file_object
    assert stored_file_object is not None
    assert stored_file_object.id == output_file_id
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_file_object.model_dump_json()
    )


@pytest.mark.asyncio
async def test_output_file_id_preserves_target_model_names_when_model_name_missing():
    """
    Regression test: when provider response does not include _hidden_params.model_name
    (e.g. Vertex batch retrieve), unified output_file_id should still include
    target_model_names from the managed input file ID.
    """
    from openai.types.batch import BatchRequestCounts

    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject
    from litellm.types.utils import LiteLLMBatch

    batch = LiteLLMBatch(
        id="batch_123",
        completion_window="24h",
        created_at=1750883933,
        endpoint="/v1/chat/completions",
        input_file_id="file-input-provider-id",
        object="batch",
        status="completed",
        output_file_id="file-provider-output-id",
        request_counts=BatchRequestCounts(completed=1, failed=0, total=1),
        usage=None,
    )

    # Build a valid managed input id string and base64 encode it.
    managed_input_file_payload = (
        "litellm_proxy:application/octet-stream;"
        "unified_id,test-uuid;"
        "target_model_names,gemini-2.5-pro;"
        "llm_output_file_id,file-input-1;"
        "llm_output_file_model_id,model-id-1"
    )
    managed_input_file_id = (
        base64.urlsafe_b64encode(managed_input_file_payload.encode())
        .decode()
        .rstrip("=")
    )

    batch._hidden_params = {
        "model_id": "model-id-1",
        "unified_batch_id": "litellm_proxy;model_id:model-id-1;llm_batch_id:batch_123",
        "unified_file_id": managed_input_file_id,
        # Intentionally omit model_name to mimic Vertex issue.
    }

    provider_output_file = OpenAIFileObject(
        id="file-provider-output-id",
        object="file",
        bytes=1,
        created_at=1,
        filename="predictions.jsonl",
        purpose="batch_output",
    )
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            return_value=provider_output_file,
        ) as mock_retrieve,
    ):
        response = await proxy_managed_files.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            response=batch,
        )

    decoded_output_file_id = is_base64_encoded_unified_file_id(
        cast(LiteLLMBatch, response).output_file_id
    )
    assert decoded_output_file_id
    assert "target_model_names,gemini-2.5-pro" in cast(str, decoded_output_file_id)
    mock_retrieve.assert_awaited_once()
    output_file_id = cast(str, cast(LiteLLMBatch, response).output_file_id)
    stored_file_object = managed_file_table.rows[output_file_id].file_object
    assert stored_file_object is not None
    assert stored_file_object.id == output_file_id
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_file_object.model_dump_json()
    )


@pytest.mark.asyncio
async def test_error_file_id_for_failed_batch():
    """
    Test that the error_file_id is properly managed when a batch fails
    """
    from openai.types.batch import BatchRequestCounts

    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject
    from litellm.types.utils import LiteLLMBatch

    batch = LiteLLMBatch(
        id="bGl0ZWxsbV9wcm94eTttb2RlbF9pZDoxMjM0NTY3OTtsbG1fYmF0Y2hfaWQ6YmF0Y2hfYWJjMTIz",
        completion_window="24h",
        created_at=1714508499,
        endpoint="/v1/chat/completions",
        input_file_id="file-abc123",
        object="batch",
        status="failed",
        cancelled_at=None,
        cancelling_at=None,
        completed_at=None,
        error_file_id="error-abc123",
        errors=None,
        expired_at=None,
        expires_at=1714536634,
        failed_at=None,
        finalizing_at=None,
        in_progress_at=None,
        metadata=None,
        output_file_id=None,
        request_counts=BatchRequestCounts(completed=0, failed=0, total=0),
        usage=None,
    )

    batch._hidden_params = {
        "litellm_call_id": "test-call-id",
        "api_base": "https://api.openai.com",
        "model_id": "test-model-id",
        "model_name": "gpt-5.5",
        "response_cost": 0.0,
        "additional_headers": {},
        "litellm_model_name": "gpt-5.5",
        "unified_batch_id": "litellm_proxy;model_id:test-model-id;llm_batch_id:batch_abc123",
    }

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    # Create a proper OpenAIFileObject for the error file
    error_file_object = OpenAIFileObject(
        id="error-abc123",
        object="file",
        bytes=1234,
        created_at=1714508500,
        filename="error.jsonl",
        purpose="batch_output",
        status="processed",
    )
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}

    # Mock the afile_retrieve to simulate retrieving error file metadata
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            return_value=error_file_object,
        ) as mock_retrieve,
    ):

        user_api_key_dict = UserAPIKeyAuth(user_id="test-user-123")

        response = await proxy_managed_files.async_post_call_success_hook(
            data={},
            user_api_key_dict=user_api_key_dict,
            response=batch,
        )

    # Verify that error_file_id was transformed to a managed file ID
    assert cast(LiteLLMBatch, response).error_file_id is not None
    assert not cast(LiteLLMBatch, response).error_file_id.startswith("error-")
    # Verify it's a base64 encoded managed file ID
    error_file_id = cast(str, cast(LiteLLMBatch, response).error_file_id)
    assert is_base64_encoded_unified_file_id(error_file_id)
    mock_retrieve.assert_awaited_once()
    stored_file_object = managed_file_table.rows[error_file_id].file_object
    assert stored_file_object is not None
    assert stored_file_object.id == error_file_id
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_file_object.model_dump_json()
    )


@pytest.mark.asyncio
async def test_async_post_call_success_hook_twice_assert_no_unique_violation():
    import asyncio

    from openai.types.batch import BatchRequestCounts

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.utils import LiteLLMBatch

    # Use AsyncMock instead of real database connection
    prisma_client = AsyncMock()

    batch = LiteLLMBatch(
        id="bGl0ZWxsbV9wcm94eTttb2RlbF9pZDoxMjM0NTY3OTtsbG1fYmF0Y2hfaWQ6YmF0Y2hfNjg1YzVlNWQ2Mzk4ODE5MGI4NWJkYjIxNDdiYTEzMWQ",
        completion_window="24h",
        created_at=1750883933,
        endpoint="/v1/chat/completions",
        input_file_id="file-8ci8gux8s7oES7GydYvnMG",
        object="batch",
        status="completed",
        metadata={"description": "nightly eval job"},
        request_counts=BatchRequestCounts(completed=1, failed=0, total=1),
        usage=None,
    )

    batch._hidden_params = {
        "model_id": "12345679",
        "response_cost": 0.0,
        "litellm_model_name": "gpt-5.5",
        "unified_batch_id": "litellm_proxy;model_id:12345679;llm_batch_id:batch_685c5e5d63988190b85bdb2147ba131d",
    }

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # first retrieve batch
    tasks = []
    first_create_task = asyncio.create_task
    with patch("asyncio.create_task") as mock_create_task:
        mock_create_task.side_effect = (
            lambda coro: tasks.append(first_create_task(coro)) or tasks[-1]
        )

        response = await proxy_managed_files.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(user_id="default_id"),
            response=batch.copy(),
        )

        if tasks:
            # make sure asyncio(db create) is finished
            await asyncio.sleep(0.02)
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                assert task.exception() is None, f"Error: {task.exception()}"

            assert isinstance(response, LiteLLMBatch)
            assert is_base64_encoded_unified_file_id(response.id)

    # second retrieve batch
    tasks = []
    second_create_task = asyncio.create_task
    with patch("asyncio.create_task") as mock_create_task:
        mock_create_task.side_effect = (
            lambda coro: tasks.append(second_create_task(coro)) or tasks[-1]
        )

        await proxy_managed_files.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(user_id="default_id"),
            response=batch.copy(),
        )

        if tasks:
            await asyncio.sleep(0.01)
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                assert task.exception() is None, f"Error: {task.exception()}"


def test_update_responses_input_with_unified_file_id():
    """
    Test that update_responses_input_with_model_file_ids correctly decodes
    unified file IDs and extracts llm_output_file_id from responses API input.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_input_with_model_file_ids,
    )

    # Create a base64-encoded unified file ID
    # This decodes to: litellm_proxy:application/pdf;unified_id,6c0b5890-8914-48e0-b8f4-0ae5ed3c14a5;target_model_names,gpt-4o;llm_output_file_id,file-ECBPW7ML9g7XHdwGgUPZaM;llm_output_file_model_id,e26453f9e76e7993680d0068d98c1f4cc205bbad0967a33c664893568ca743c2
    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"

    # Test input with unified file ID in content array
    input_data = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": unified_file_id,
                },
                {
                    "type": "input_text",
                    "text": "What is the first dragon in the book?",
                },
            ],
        }
    ]

    # Update the input
    updated_input = update_responses_input_with_model_file_ids(input=input_data)

    # Verify the file_id was updated to the provider-specific file ID
    assert updated_input[0]["content"][0]["type"] == "input_file"
    assert updated_input[0]["content"][0]["file_id"] == "file-ECBPW7ML9g7XHdwGgUPZaM"
    assert updated_input[0]["content"][1]["type"] == "input_text"
    assert (
        updated_input[0]["content"][1]["text"]
        == "What is the first dragon in the book?"
    )


def test_update_responses_input_with_regular_file_id():
    """
    Test that update_responses_input_with_model_file_ids keeps regular
    OpenAI file IDs unchanged.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_input_with_model_file_ids,
    )

    # Regular OpenAI file ID (not a unified file ID)
    regular_file_id = "file-abc123xyz"

    input_data = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": regular_file_id,
                },
                {
                    "type": "input_text",
                    "text": "What is this file?",
                },
            ],
        }
    ]

    # Update the input
    updated_input = update_responses_input_with_model_file_ids(input=input_data)

    # Verify the file_id was kept unchanged (regular OpenAI file ID)
    assert updated_input[0]["content"][0]["type"] == "input_file"
    assert updated_input[0]["content"][0]["file_id"] == regular_file_id
    assert updated_input[0]["content"][1]["type"] == "input_text"


def test_update_responses_input_with_string_input():
    """
    Test that update_responses_input_with_model_file_ids returns string input unchanged.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_input_with_model_file_ids,
    )

    input_data = "What is AI?"

    updated_input = update_responses_input_with_model_file_ids(input=input_data)

    assert updated_input == input_data
    assert isinstance(updated_input, str)


def test_update_responses_input_with_multiple_file_ids():
    """
    Test that update_responses_input_with_model_file_ids handles multiple file IDs
    (both unified and regular) in the same input.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_input_with_model_file_ids,
    )

    # Unified file ID
    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"
    # Regular OpenAI file ID
    regular_file_id = "file-regular123"

    input_data = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": unified_file_id,
                },
                {
                    "type": "input_text",
                    "text": "Compare these files",
                },
                {
                    "type": "input_file",
                    "file_id": regular_file_id,
                },
            ],
        }
    ]

    updated_input = update_responses_input_with_model_file_ids(input=input_data)

    # Verify unified file ID was updated
    assert updated_input[0]["content"][0]["file_id"] == "file-ECBPW7ML9g7XHdwGgUPZaM"
    # Verify regular file ID was kept unchanged
    assert updated_input[0]["content"][2]["file_id"] == regular_file_id
    # Verify text content was preserved
    assert updated_input[0]["content"][1]["text"] == "Compare these files"


def test_update_responses_input_with_model_file_id_mapping():
    """
    Test that update_responses_input_with_model_file_ids correctly uses
    model_file_id_mapping to map managed file IDs to provider-specific file IDs.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_input_with_model_file_ids,
    )

    # Managed file ID (unified)
    managed_file_id = "litellm_proxy_file_123"

    # Model file ID mapping
    model_file_id_mapping = {
        managed_file_id: {
            "model_id_1": "openai_file_abc",
            "model_id_2": "azure_file_xyz",
        }
    }

    input_data = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": managed_file_id,
                },
                {
                    "type": "input_text",
                    "text": "Analyze this file",
                },
            ],
        }
    ]

    # Update input with model_id_1 mapping
    updated_input = update_responses_input_with_model_file_ids(
        input=input_data,
        model_id="model_id_1",
        model_file_id_mapping=model_file_id_mapping,
    )

    # Verify the file_id was mapped to the correct provider-specific file ID
    assert updated_input[0]["content"][0]["file_id"] == "openai_file_abc"

    # Test with different model_id
    updated_input_2 = update_responses_input_with_model_file_ids(
        input=input_data,
        model_id="model_id_2",
        model_file_id_mapping=model_file_id_mapping,
    )

    assert updated_input_2[0]["content"][0]["file_id"] == "azure_file_xyz"


def test_update_responses_tools_with_model_file_id_mapping():
    """
    Test that update_responses_tools_with_model_file_ids correctly maps
    file IDs in code_interpreter tools with container.file_ids.

    This is a regression test for the issue where managed file IDs in
    tools.container.file_ids were not being replaced with provider-specific
    file IDs, causing "string too long" errors from OpenAI.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_tools_with_model_file_ids,
    )

    # Managed file IDs
    managed_file_id_1 = "litellm_proxy_file_123"
    managed_file_id_2 = "litellm_proxy_file_456"

    # Model file ID mapping
    model_file_id_mapping = {
        managed_file_id_1: {
            "model_id_1": "openai_file_abc",
        },
        managed_file_id_2: {
            "model_id_1": "openai_file_def",
        },
    }

    tools = [
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": [managed_file_id_1, managed_file_id_2],
            },
        }
    ]

    # Update tools with model mapping
    updated_tools = update_responses_tools_with_model_file_ids(
        tools=tools,
        model_id="model_id_1",
        model_file_id_mapping=model_file_id_mapping,
    )

    # Verify the file IDs were mapped to provider-specific file IDs
    assert updated_tools[0]["type"] == "code_interpreter"
    assert updated_tools[0]["container"]["file_ids"] == [
        "openai_file_abc",
        "openai_file_def",
    ]


def test_update_responses_tools_without_mapping():
    """
    Test that update_responses_tools_with_model_file_ids keeps file IDs
    unchanged when no mapping is provided.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_tools_with_model_file_ids,
    )

    regular_file_id = "file-abc123"

    tools = [
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": [regular_file_id],
            },
        }
    ]

    # Update tools without mapping
    updated_tools = update_responses_tools_with_model_file_ids(
        tools=tools,
        model_id=None,
        model_file_id_mapping=None,
    )

    # Verify the file ID was kept unchanged
    assert updated_tools[0]["container"]["file_ids"] == [regular_file_id]


def test_update_responses_tools_with_mixed_file_ids():
    """
    Test that update_responses_tools_with_model_file_ids correctly handles
    a mix of managed and regular file IDs.
    """
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_responses_tools_with_model_file_ids,
    )

    managed_file_id = "litellm_proxy_file_123"
    regular_file_id = "file-abc123"

    model_file_id_mapping = {
        managed_file_id: {
            "model_id_1": "openai_file_abc",
        },
    }

    tools = [
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": [managed_file_id, regular_file_id],
            },
        }
    ]

    # Update tools
    updated_tools = update_responses_tools_with_model_file_ids(
        tools=tools,
        model_id="model_id_1",
        model_file_id_mapping=model_file_id_mapping,
    )

    # Verify managed file ID was mapped and regular file ID was kept
    assert updated_tools[0]["container"]["file_ids"] == [
        "openai_file_abc",
        regular_file_id,
    ]


def test_get_file_ids_from_responses_tools():
    """
    Test that get_file_ids_from_responses_tools correctly extracts
    file IDs from the tools parameter.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    tools = [
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": ["file-123", "file-456"],
            },
        }
    ]

    file_ids = proxy_managed_files.get_file_ids_from_responses_tools(tools)

    assert file_ids == ["file-123", "file-456"]


def test_get_file_ids_from_responses_tools_multiple_tools():
    """
    Test that get_file_ids_from_responses_tools handles multiple tools.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    tools = [
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": ["file-123"],
            },
        },
        {
            "type": "file_search",
        },
        {
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": ["file-456", "file-789"],
            },
        },
    ]

    file_ids = proxy_managed_files.get_file_ids_from_responses_tools(tools)

    # Should extract file IDs only from code_interpreter tools
    assert file_ids == ["file-123", "file-456", "file-789"]


def test_get_file_ids_from_responses_tools_empty():
    """
    Test that get_file_ids_from_responses_tools handles empty or None tools.
    """
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    # Test with None
    file_ids = proxy_managed_files.get_file_ids_from_responses_tools(None)
    assert file_ids == []

    # Test with empty list
    file_ids = proxy_managed_files.get_file_ids_from_responses_tools([])
    assert file_ids == []

    # Test with tools without file_ids
    tools = [{"type": "file_search"}]
    file_ids = proxy_managed_files.get_file_ids_from_responses_tools(tools)
    assert file_ids == []


@pytest.mark.asyncio
async def test_check_file_ids_access_with_unified_file_ids():
    """
    Test that check_file_ids_access validates user access to managed file IDs.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    # Create a unified file ID
    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"
    regular_file_id = "file-abc123"

    # Mock the access check to return True
    prisma_client = AsyncMock()
    internal_usage_cache = MagicMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock can_user_call_unified_file_id to return True
    proxy_managed_files.can_user_call_unified_file_id = AsyncMock(return_value=True)

    user_api_key_dict = UserAPIKeyAuth(
        user_id="test_user_123",
        parent_otel_span=MagicMock(),
    )

    # Should not raise an exception for accessible files
    await proxy_managed_files.check_file_ids_access(
        [unified_file_id, regular_file_id],
        user_api_key_dict,
    )

    # Verify can_user_call_unified_file_id was called for the unified file ID
    proxy_managed_files.can_user_call_unified_file_id.assert_called_once_with(
        unified_file_id, user_api_key_dict
    )


@pytest.mark.asyncio
async def test_check_file_ids_access_denied():
    """
    Test that check_file_ids_access raises HTTPException when user doesn't have access.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"

    prisma_client = AsyncMock()
    internal_usage_cache = MagicMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock can_user_call_unified_file_id to return False (access denied)
    proxy_managed_files.can_user_call_unified_file_id = AsyncMock(return_value=False)

    user_api_key_dict = UserAPIKeyAuth(
        user_id="test_user_123",
        parent_otel_span=MagicMock(),
    )

    # Should raise HTTPException with 403 status code
    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.check_file_ids_access(
            [unified_file_id],
            user_api_key_dict,
        )

    assert exc_info.value.status_code == 403
    assert "does not have access to the file" in exc_info.value.detail


@pytest.mark.asyncio
async def test_check_file_ids_access_with_regular_files_only():
    """
    Test that check_file_ids_access doesn't check access for regular (non-unified) file IDs.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    regular_file_id_1 = "file-abc123"
    regular_file_id_2 = "file-xyz789"

    prisma_client = AsyncMock()
    internal_usage_cache = MagicMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock can_user_call_unified_file_id (should not be called for regular files)
    proxy_managed_files.can_user_call_unified_file_id = AsyncMock()

    user_api_key_dict = UserAPIKeyAuth(
        user_id="test_user_123",
        parent_otel_span=MagicMock(),
    )

    # Should not raise exception and should not call can_user_call_unified_file_id
    await proxy_managed_files.check_file_ids_access(
        [regular_file_id_1, regular_file_id_2],
        user_api_key_dict,
    )

    # Verify can_user_call_unified_file_id was NOT called
    proxy_managed_files.can_user_call_unified_file_id.assert_not_called()


@pytest.mark.asyncio
async def test_completion_with_file_access_check():
    """
    Test that completion call type checks file access before processing.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)

    internal_usage_cache = MagicMock()
    internal_usage_cache.async_get_cache = AsyncMock(return_value=None)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock the get_model_file_id_mapping to return empty dict
    proxy_managed_files.get_model_file_id_mapping = AsyncMock(return_value={})

    # Mock access check to allow access
    proxy_managed_files.can_user_call_unified_file_id = AsyncMock(return_value=True)

    user_api_key_dict = UserAPIKeyAuth(
        user_id="test_user_123",
        parent_otel_span=MagicMock(),
    )

    data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this file?"},
                    {
                        "type": "file",
                        "file": {"file_id": unified_file_id},
                    },
                ],
            }
        ],
        "model": "gpt-5.5",
    }

    # Should not raise exception
    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=data,
        call_type="acompletion",
    )

    # Verify access check was called
    proxy_managed_files.can_user_call_unified_file_id.assert_called_once()


@pytest.mark.asyncio
async def test_responses_with_file_access_check():
    """
    Test that responses API checks file access for files in both input and tools.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    unified_file_id_1 = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRfZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFkMDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"
    unified_file_id_2 = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsNzc3Nzc3Nzc7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1fb3V0cHV0X2ZpbGVfaWQsZmlsZS1YWVo7bGxtX291dHB1dF9maWxlX21vZGVsX2lkLG1vZGVsXzEyMw"

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)

    internal_usage_cache = MagicMock()
    internal_usage_cache.async_get_cache = AsyncMock(return_value=None)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock the get_model_file_id_mapping to return empty dict
    proxy_managed_files.get_model_file_id_mapping = AsyncMock(return_value={})

    # Mock access check to allow access
    proxy_managed_files.can_user_call_unified_file_id = AsyncMock(return_value=True)

    user_api_key_dict = UserAPIKeyAuth(
        user_id="test_user_123",
        parent_otel_span=MagicMock(),
    )

    data = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Analyze this"},
                    {"type": "input_file", "file_id": unified_file_id_1},
                ],
            }
        ],
        "tools": [
            {
                "type": "code_interpreter",
                "container": {
                    "type": "auto",
                    "file_ids": [unified_file_id_2],
                },
            }
        ],
        "model": "gpt-5.5",
    }

    # Should not raise exception
    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=DualCache(),
        data=data,
        call_type="aresponses",
    )

    # Verify access check was called for both file IDs
    assert proxy_managed_files.can_user_call_unified_file_id.call_count == 2


@pytest.mark.asyncio
async def test_store_unified_file_id_with_none_file_object():
    """
    Test that store_unified_file_id works when file_object is None
    (e.g., for batch output files that are stored before file metadata is available).
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.upsert = AsyncMock(
        return_value=MagicMock()
    )
    internal_usage_cache = MagicMock()
    internal_usage_cache.async_set_cache = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Store with file_object=None (simulating batch output file storage)
    await proxy_managed_files.store_unified_file_id(
        file_id="test-unified-file-id",
        file_object=None,
        litellm_parent_otel_span=None,
        model_mappings={"model-123": "file-provider-xyz"},
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
    )

    # Verify DB upsert was called idempotently with expected create data (without file_object)
    prisma_client.db.litellm_managedfiletable.upsert.assert_called_once()
    call_args = prisma_client.db.litellm_managedfiletable.upsert.call_args
    assert call_args.kwargs["where"] == {"unified_file_id": "test-unified-file-id"}
    create_data = call_args.kwargs["data"]["create"]
    assert create_data["unified_file_id"] == "test-unified-file-id"
    assert "file_object" not in create_data


@pytest.mark.asyncio
async def test_store_unified_file_id_updates_file_metadata_on_existing_row():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.upsert = AsyncMock(
        return_value=MagicMock()
    )
    internal_usage_cache = MagicMock()
    internal_usage_cache.async_set_cache = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )
    user_api_key_dict = UserAPIKeyAuth(user_id="test-user")

    await proxy_managed_files.store_unified_file_id(
        file_id="test-unified-file-id",
        file_object=None,
        litellm_parent_otel_span=None,
        model_mappings={"model-123": "file-provider-xyz"},
        user_api_key_dict=user_api_key_dict,
    )

    file_object = OpenAIFileObject(
        id="file-provider-xyz",
        object="file",
        bytes=1234,
        created_at=1234567890,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    file_object._hidden_params = {
        "storage_backend": "s3",
        "storage_url": "s3://bucket/output.jsonl",
    }

    await proxy_managed_files.store_unified_file_id(
        file_id="test-unified-file-id",
        file_object=file_object,
        litellm_parent_otel_span=None,
        model_mappings={"model-123": "file-provider-xyz"},
        user_api_key_dict=user_api_key_dict,
    )

    first_update = prisma_client.db.litellm_managedfiletable.upsert.await_args_list[
        0
    ].kwargs["data"]["update"]
    second_update = prisma_client.db.litellm_managedfiletable.upsert.await_args_list[
        1
    ].kwargs["data"]["update"]
    assert "file_object" not in first_update
    assert second_update["file_object"] == file_object.model_dump_json()
    assert second_update["storage_backend"] == "s3"
    assert second_update["storage_url"] == "s3://bucket/output.jsonl"


@pytest.mark.asyncio
async def test_store_batch_output_file_skips_existing_file_object():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    existing_file_object = OpenAIFileObject(
        id="unified-output",
        object="file",
        bytes=1,
        created_at=1,
        filename="output.jsonl",
        purpose="batch_output",
    )
    existing_file_row = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=existing_file_object,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        existing_file_row
    )

    with patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve:
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_not_called()
    assert managed_file_table.find_first_calls == [
        {"unified_file_id": "unified-output"}
    ]
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
async def test_store_batch_output_file_stores_provider_object_with_unified_id():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    provider_file_object = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=123,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
    )
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=[
                HTTPException(status_code=500),
                HTTPException(status_code=500),
                provider_file_object,
            ],
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    assert retrieve.await_count == 3
    assert [call.kwargs["max_retries"] for call in retrieve.call_args_list] == [0, 0, 0]
    assert sleep_calls == [0.5, 1.0]
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.id == "unified-output"
    assert stored_object.bytes == 123
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_object.model_dump_json()
    )
    assert managed_file_table.rows["unified-output"].model_mappings == {
        "model-123": "provider-output"
    }


@pytest.mark.asyncio
async def test_store_batch_output_file_retries_model_name_provider_fetch():
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    provider_file_object = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=123,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
    )
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )
    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        side_effect=[
            HTTPException(status_code=500),
            HTTPException(status_code=500),
            provider_file_object,
        ],
    ) as retrieve:
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id=None,
            model_name="bedrock/model-x",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    assert retrieve.await_count == 3
    assert all(
        call.kwargs["custom_llm_provider"] == "bedrock"
        and call.kwargs["max_retries"] == 0
        for call in retrieve.call_args_list
    )
    assert sleep_calls == [0.5, 1.0]
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.id == "unified-output"
    assert stored_object.bytes == 123
    assert stored_object.litellm_details_fallback is None


@pytest.mark.asyncio
async def test_store_batch_output_file_marks_model_name_fallback_after_four_transient_failures():
    from litellm.proxy._types import UserAPIKeyAuth

    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )
    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        side_effect=[HTTPException(status_code=500) for _ in range(4)],
    ) as retrieve:
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id=None,
            model_name="bedrock/model-x",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=836,
        )

    assert retrieve.await_count == 4
    assert all(
        call.kwargs["custom_llm_provider"] == "bedrock"
        and call.kwargs["max_retries"] == 0
        for call in retrieve.call_args_list
    )
    assert sleep_calls == [0.5, 1.0, 2.0]
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.bytes == 836
    assert stored_object.litellm_details_fallback is True


@pytest.mark.asyncio
async def test_store_batch_output_file_falls_back_when_provider_retrieve_raises():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=RuntimeError("provider unavailable"),
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="s3://bucket/output.jsonl",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=321,
        )

    retrieve.assert_awaited_once()
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.id == "unified-output"
    assert stored_object.filename == "output.jsonl"
    assert stored_object.bytes == 321
    assert stored_object.purpose == "batch_output"
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_object.model_dump_json()
    )
    assert managed_file_table.rows["unified-output"].model_mappings == {
        "model-123": "s3://bucket/output.jsonl"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "model_name"),
    [("model-123", None), (None, "openai/gpt-4o-mini")],
    ids=["deployment-credentials", "provider-from-model-name"],
)
async def test_store_batch_output_file_falls_back_when_provider_retrieve_hangs(
    model_id: str | None, model_name: str | None
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    async def never_answers(**_: object) -> None:
        await asyncio.Event().wait()

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch("litellm.afile_retrieve", side_effect=never_answers),
        patch("litellm_enterprise.proxy.hooks.managed_files.BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS", 0.01),
    ):
        await asyncio.wait_for(
            proxy_managed_files.store_batch_output_file(
                unified_file_id="unified-output",
                provider_file_id="s3://bucket/output.jsonl",
                model_id=model_id,
                model_name=model_name,
                owner=UserAPIKeyAuth(user_id="user-123"),
                litellm_parent_otel_span=None,
                size_bytes=321,
            ),
            timeout=5,
        )

    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert (stored_object.id, stored_object.bytes, stored_object.purpose) == ("unified-output", 321, "batch_output")
    assert stored_object.litellm_details_fallback is True


@pytest.mark.asyncio
async def test_afile_retrieve_returns_marked_fallback_when_refresh_hangs():
    async def never_answers(**_: object) -> None:
        await asyncio.Event().wait()

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(_marked_fallback_file_row())

    with (
        patch("litellm.afile_retrieve", side_effect=never_answers),
        patch("litellm_enterprise.proxy.hooks.managed_files.BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS", 0.01),
    ):
        response = await asyncio.wait_for(
            proxy_managed_files.afile_retrieve(
                file_id="unified-output",
                litellm_parent_otel_span=None,
                llm_router=router,
            ),
            timeout=5,
        )

    assert (response.id, response.bytes) == ("unified-output", 0)
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
async def test_store_batch_output_file_falls_back_without_model_id():
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()

    with patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve:
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-error",
            provider_file_id="error.jsonl",
            model_id=None,
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_not_called()
    stored_object = managed_file_table.rows["unified-error"].file_object
    assert stored_object is not None
    assert stored_object.id == "unified-error"
    assert stored_object.filename == "error.jsonl"
    assert stored_object.bytes == 0
    assert stored_object.purpose == "batch_output"
    assert (
        managed_file_table.upsert_calls[0][1]["create"]["file_object"]
        == stored_object.model_dump_json()
    )
    assert managed_file_table.rows["unified-error"].model_mappings == {}
    assert stored_object.litellm_details_fallback is None
    assert "litellm_details_fallback" not in stored_object.model_dump()


@pytest.mark.asyncio
async def test_listed_batch_saves_basic_output_without_provider_fetch():
    import litellm.proxy.proxy_server as proxy_server_module

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    response: Final = _batch_response_for_output_listing()
    with (
        patch.object(proxy_server_module, "llm_router", None),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
    ):
        resolved: Final = await _resolve_batch_for_output_listing(
            proxy_managed_files, response
        )

    assert resolved is response
    retrieve.assert_not_called()
    stored_file: Final = next(iter(managed_file_table.rows.values()))
    assert stored_file.file_object is not None
    assert stored_file.file_object.bytes == 0
    assert stored_file.file_object.litellm_details_fallback is True
    assert stored_file.model_mappings == {"model-123": "provider-output"}


@pytest.mark.asyncio
async def test_listed_batch_leaves_existing_marked_output_untouched():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, _ = _managed_files_with_fake_prisma()
    unified_file_id: Final = proxy_managed_files.get_unified_output_file_id(
        output_file_id="provider-output",
        model_id="model-123",
        model_name="bedrock/model-x",
    )
    row: Final = _marked_fallback_file_row().model_copy(
        update={"unified_file_id": unified_file_id}
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)
    response: Final = _batch_response_for_output_listing()
    with (
        patch.object(proxy_server_module, "llm_router", None),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
    ):
        resolved: Final = await _resolve_batch_for_output_listing(
            proxy_managed_files, response
        )
        await proxy_managed_files.store_batch_output_file(
            unified_file_id=unified_file_id,
            provider_file_id="provider-output",
            model_id="model-123",
            model_name="bedrock/model-x",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
            fetch_provider_details=False,
        )

    assert resolved is response
    retrieve.assert_not_called()
    assert managed_file_table.rows[unified_file_id] is row
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
async def test_batch_retrieve_registration_fetches_details_by_default():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.openai_files_endpoints.common_utils import (
        ensure_batch_response_managed_file_ids,
    )

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    response: Final = _batch_response_for_output_listing()
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = {
        "api_key": "key",
        "custom_llm_provider": "bedrock",
    }
    provider_file_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            return_value=provider_file_object,
        ) as retrieve,
    ):
        await ensure_batch_response_managed_file_ids(
            response=response,
            managed_files_obj=proxy_managed_files,
            prisma_client=proxy_managed_files.prisma_client,
            verbose_proxy_logger=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_id="user-123"),
            db_batch_object=SimpleNamespace(created_by="user-123", team_id=None),
        )

    retrieve.assert_awaited_once()
    output_file_id: Final = response.output_file_id
    assert output_file_id is not None
    stored_file: Final = managed_file_table.rows[output_file_id]
    assert stored_file.file_object is not None
    assert stored_file.file_object.bytes == 836


@pytest.mark.parametrize(
    ("error_factory", "expected_attempts"),
    [
        pytest.param(lambda: HTTPException(status_code=429), 2, id="429"),
        pytest.param(lambda: HTTPException(status_code=408), 2, id="408"),
        pytest.param(lambda: HTTPException(status_code=503), 2, id="503"),
        pytest.param(
            lambda: httpx.ConnectError(
                "connection failed",
                request=httpx.Request("GET", "https://api.openai.com/v1/files/file-1"),
            ),
            2,
            id="connect-error",
        ),
        pytest.param(
            lambda: APIConnectionError(
                message="connection failed",
                request=httpx.Request("GET", "https://api.openai.com/v1/files/file-1"),
            ),
            2,
            id="openai-api-connection-error",
        ),
        pytest.param(lambda: asyncio.TimeoutError(), 2, id="async-timeout"),
        pytest.param(lambda: HTTPException(status_code=400), 1, id="400"),
        pytest.param(lambda: HTTPException(status_code=403), 1, id="403"),
        pytest.param(lambda: HTTPException(status_code=404), 1, id="404"),
        pytest.param(lambda: ValueError("invalid file"), 1, id="value-error"),
    ],
)
@pytest.mark.asyncio
async def test_batch_file_detail_retry_classification(
    error_factory: Callable[[], Exception],
    expected_attempts: int,
) -> None:
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    sleep_calls: Final[list[float]] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    provider_file_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    retrieve_side_effect: Final = (
        [error_factory(), provider_file_object]
        if expected_attempts == 2
        else error_factory()
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=retrieve_side_effect,
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    assert retrieve.await_count == expected_attempts
    assert [call.kwargs["max_retries"] for call in retrieve.call_args_list] == [
        0
    ] * expected_attempts
    assert sleep_calls == ([0.5] if expected_attempts == 2 else [])
    stored_object: Final = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.bytes == (836 if expected_attempts == 2 else 0)


@pytest.mark.asyncio
async def test_store_batch_output_file_ignores_unmarked_row_with_provider_route():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    existing_file_object: Final = OpenAIFileObject(
        id="unified-output",
        object="file",
        bytes=1,
        created_at=1,
        filename="output.jsonl",
        purpose="batch_output",
    )
    existing_file_row: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=existing_file_object,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        existing_file_row
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_not_called()
    assert managed_file_table.rows["unified-output"].file_object is existing_file_object
    assert managed_file_table.upsert_calls == []


_XAI_API_BASE: Final = "https://api.x.ai"
_XAI_BATCH_ID: Final = "batch_lit9385"
_OPENAI_API_BASE: Final = "https://api.openai.com/v1"
_OPENAI_FILE_ID: Final = "file-lit9385"


def _provider_router(provider: str) -> MagicMock:
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = (
        {"custom_llm_provider": "xai", "api_key": "xai-test-key", "api_base": _XAI_API_BASE}
        if provider == "xai"
        else {"custom_llm_provider": "openai", "api_key": "sk-test-key", "api_base": _OPENAI_API_BASE}
    )
    return router


def _provider_file_id(provider: str) -> str:
    return _XAI_BATCH_ID if provider == "xai" else _OPENAI_FILE_ID


def _xai_completed_batch() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "batch_id": _XAI_BATCH_ID,
            "name": "litellm-batch",
            "create_time": "2026-10-09",
            "expire_time": "2026-10-10",
            "state": {"num_requests": 3, "num_pending": 0, "num_success": 3, "num_error": 0, "num_cancelled": 0},
            "input_file_id": "file_in",
        },
    )


def _provider_file_route(provider: str) -> respx.Route:
    if provider == "xai":
        return respx.get(f"{_XAI_API_BASE}/v1/batches/{_XAI_BATCH_ID}").mock(return_value=_xai_completed_batch())
    return respx.get(f"{_OPENAI_API_BASE}/files/{_OPENAI_FILE_ID}").respond(
        200,
        json={
            "id": _OPENAI_FILE_ID,
            "object": "file",
            "bytes": 836,
            "created_at": 456,
            "filename": "output.jsonl",
            "purpose": "batch_output",
            "status": "processed",
        },
    )


def _batch_output_row(provider: str, *, size_bytes: int, fallback: bool) -> LiteLLM_ManagedFileTable:
    provider_file_id: Final = _provider_file_id(provider)
    return LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=OpenAIFileObject(
            id="unified-output",
            object="file",
            bytes=size_bytes,
            created_at=123,
            filename=provider_file_id,
            purpose="batch_output",
            status="processed",
            litellm_details_fallback=True if fallback else None,
        ),
        model_mappings={"model-123": provider_file_id},
        flat_model_file_ids=[provider_file_id],
        created_by="user-123",
    )


def _size_written_by_batch_job(table: _InMemoryManagedFileTable) -> None:
    stored: Final = table.rows["unified-output"]
    assert stored.file_object is not None
    table.rows["unified-output"] = stored.model_copy(
        update={"file_object": stored.file_object.model_copy(update={"bytes": 2565})}
    )


@pytest.fixture
def _respx_sees_provider_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(("stored_bytes", "expected_bytes"), [(0, 2565), (1, 1)])
@respx.mock
async def test_store_batch_output_file_fills_only_an_unknown_size_on_an_unmarked_row(
    stored_bytes: int, expected_bytes: int
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    row: Final = _batch_output_row("xai", size_bytes=stored_bytes, fallback=False)
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)
    provider_route: Final = _provider_file_route("xai")
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_XAI_BATCH_ID,
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    assert row.file_object is not None
    assert provider_route.call_count == 0
    assert managed_file_table.rows["unified-output"].file_object == row.file_object.model_copy(
        update={"bytes": expected_bytes}
    )
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("provider", "expected_filename", "expected_bytes"),
    [("xai", _XAI_BATCH_ID, 2565), ("openai", "output.jsonl", 836)],
)
@pytest.mark.parametrize("has_marked_row", [False, True])
@respx.mock
async def test_store_batch_output_file_sizes_only_an_unsized_provider_file_from_the_downloaded_results(
    provider: str, expected_filename: str, expected_bytes: int, has_marked_row: bool
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        *([_batch_output_row(provider, size_bytes=0, fallback=True)] if has_marked_row else [])
    )
    provider_route: Final = _provider_file_route(provider)
    with patch.object(proxy_server_module, "llm_router", _provider_router(provider)):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id(provider),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert provider_route.call_count == 1
    assert (stored.filename, stored.bytes, stored.litellm_details_fallback) == (
        expected_filename,
        expected_bytes,
        None,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_store_batch_output_file_keeps_its_measured_size_when_a_read_refreshes_the_row_first():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=0, fallback=True)
    )

    def a_read_refreshes_the_row_then_xai_answers(_request: httpx.Request) -> httpx.Response:
        placeholder: Final = managed_file_table.rows["unified-output"]
        assert placeholder.file_object is not None
        managed_file_table.rows["unified-output"] = placeholder.model_copy(
            update={
                "file_object": placeholder.file_object.model_copy(
                    update={"filename": _XAI_BATCH_ID, "litellm_details_fallback": None}
                )
            }
        )
        return _xai_completed_batch()

    respx.get(f"{_XAI_API_BASE}/v1/batches/{_XAI_BATCH_ID}").mock(side_effect=a_read_refreshes_the_row_then_xai_answers)
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id("xai"),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.filename, stored.bytes, stored.litellm_details_fallback) == (
        _XAI_BATCH_ID,
        2565,
        None,
    )
    assert len(managed_file_table.update_many_calls) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_store_batch_output_file_from_a_batch_read_leaves_a_newer_row_alone_without_rereading_it():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=0, fallback=True)
    )

    def the_batch_job_writes_then_xai_answers(_request: httpx.Request) -> httpx.Response:
        placeholder: Final = managed_file_table.rows["unified-output"]
        assert placeholder.file_object is not None
        managed_file_table.rows["unified-output"] = placeholder.model_copy(
            update={
                "file_object": placeholder.file_object.model_copy(
                    update={
                        "filename": _XAI_BATCH_ID,
                        "bytes": 2565,
                        "litellm_details_fallback": None,
                    }
                )
            }
        )
        return _xai_completed_batch()

    respx.get(f"{_XAI_API_BASE}/v1/batches/{_XAI_BATCH_ID}").mock(side_effect=the_batch_job_writes_then_xai_answers)
    reads_before_store: Final = len(managed_file_table.find_first_calls)
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id("xai"),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.filename, stored.bytes) == (_XAI_BATCH_ID, 2565)
    assert len(managed_file_table.update_many_calls) == 1
    assert len(managed_file_table.find_first_calls) - reads_before_store == 1


class _RefreshLandsBeforeTheFirstWriteTable(_InMemoryManagedFileTable):
    def __init__(self, row: LiteLLM_ManagedFileTable, refreshed_file_object: OpenAIFileObject) -> None:
        super().__init__(row)
        self.pending_refreshes: Final = [refreshed_file_object]

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        if self.pending_refreshes:
            refreshed_row: Final = self.rows["unified-output"]
            self.rows["unified-output"] = refreshed_row.model_copy(
                update={"file_object": self.pending_refreshes.pop()}
            )
        return await super().update_many(where, data)


@pytest.mark.asyncio
@pytest.mark.parametrize(("refreshed_bytes", "expected_bytes"), [(0, 2565), (836, 836)])
async def test_store_batch_output_file_sizes_the_refreshed_details_instead_of_restoring_its_placeholder(
    refreshed_bytes: int, expected_bytes: int
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    placeholder_row: Final = _batch_output_row("xai", size_bytes=0, fallback=True)
    assert placeholder_row.file_object is not None
    recent_placeholder: Final = placeholder_row.file_object.model_copy(update={"created_at": int(time.time())})
    table: Final = _RefreshLandsBeforeTheFirstWriteTable(
        placeholder_row.model_copy(update={"file_object": recent_placeholder}),
        recent_placeholder.model_copy(
            update={
                "filename": _XAI_BATCH_ID,
                "bytes": refreshed_bytes,
                "litellm_details_fallback": None,
            }
        ),
    )
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=_InMemoryManagedFilesPrismaClient(table)
    )
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id("xai"),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.filename, stored.bytes, stored.litellm_details_fallback) == (
        _XAI_BATCH_ID,
        expected_bytes,
        None,
    )


class _LaggingReplicaManagedFileTable:
    def __init__(self, replica: _InMemoryManagedFileTable, writer: _InMemoryManagedFileTable) -> None:
        self.replica: Final = replica
        self.writer: Final = writer

    async def find_first(self, where: Mapping[str, object]) -> LiteLLM_ManagedFileTable | None:
        return await self.replica.find_first(where)

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        return await self.writer.update_many(where, data)


class _LaggingReplicaPrismaClient:
    def __init__(self, replica: _InMemoryManagedFileTable, writer: _InMemoryManagedFileTable) -> None:
        self.db: Final = SimpleNamespace(
            litellm_managedfiletable=_LaggingReplicaManagedFileTable(replica, writer),
            litellm_managedobjecttable=_InMemoryManagedObjectTable(),
        )
        self.writer_db: Final = _InMemoryManagedFilesDatabase(writer)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_store_batch_output_file_rereads_a_lost_row_from_the_writer_not_a_lagging_replica():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    placeholder_row: Final = _batch_output_row("xai", size_bytes=0, fallback=True)
    assert placeholder_row.file_object is not None
    writer: Final = _InMemoryManagedFileTable(
        placeholder_row.model_copy(
            update={
                "file_object": placeholder_row.file_object.model_copy(
                    update={"filename": _XAI_BATCH_ID, "litellm_details_fallback": None}
                )
            }
        )
    )
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(
        DualCache(),
        prisma_client=_LaggingReplicaPrismaClient(_InMemoryManagedFileTable(placeholder_row), writer),
    )
    _provider_file_route("xai")
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id("xai"),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = writer.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.filename, stored.bytes) == (_XAI_BATCH_ID, 2565)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize("stored_bytes", [0, 2565])
@respx.mock
async def test_afile_retrieve_refresh_keeps_the_registration_time_of_an_xai_placeholder(stored_bytes: int):
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=stored_bytes, fallback=True)
    )
    _provider_file_route("xai")

    response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router("xai"),
    )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (response.created_at, stored.created_at, stored.filename) == (
        123,
        123,
        _XAI_BATCH_ID,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_store_batch_output_file_keeps_the_registration_time_of_an_xai_placeholder():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=0, fallback=True)
    )
    _provider_file_route("xai")
    with patch.object(proxy_server_module, "llm_router", _provider_router("xai")):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=_provider_file_id("xai"),
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.created_at, stored.bytes, stored.filename) == (123, 2565, _XAI_BATCH_ID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_afile_retrieve_refresh_keeps_the_known_size_when_the_provider_reports_none():
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=2565, fallback=True)
    )
    _provider_file_route("xai")

    response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router("xai"),
    )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (response.id, response.filename, response.bytes) == (
        "unified-output",
        _XAI_BATCH_ID,
        2565,
    )
    assert (stored.filename, stored.bytes, stored.litellm_details_fallback) == (
        _XAI_BATCH_ID,
        2565,
        None,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_afile_retrieve_refresh_keeps_a_size_the_batch_job_writes_while_it_runs():
    placeholder_row: Final = _batch_output_row("xai", size_bytes=0, fallback=True)
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(placeholder_row)
    await proxy_managed_files.internal_usage_cache.async_set_cache(
        key="unified-output", value=placeholder_row.model_dump(), litellm_parent_otel_span=None
    )

    def batch_job_writes_then_xai_answers(_request: httpx.Request) -> httpx.Response:
        _size_written_by_batch_job(managed_file_table)
        return _xai_completed_batch()

    respx.get(f"{_XAI_API_BASE}/v1/batches/{_XAI_BATCH_ID}").mock(side_effect=batch_job_writes_then_xai_answers)

    raced_response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router("xai"),
    )
    raced_row: Final = managed_file_table.rows["unified-output"].file_object
    assert raced_row is not None
    assert (raced_response.filename, raced_row.bytes, raced_row.filename) == (
        _XAI_BATCH_ID,
        2565,
        _XAI_BATCH_ID,
    )

    next_response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router("xai"),
    )
    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (next_response.bytes, stored.bytes, stored.filename, stored.litellm_details_fallback) == (
        2565,
        2565,
        _XAI_BATCH_ID,
        None,
    )
    assert len(managed_file_table.update_many_calls) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_afile_retrieve_refresh_that_loses_its_write_still_answers_with_the_known_size():
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _batch_output_row("xai", size_bytes=2565, fallback=True)
    )
    read_row: Final = managed_file_table.rows["unified-output"]
    assert read_row.file_object is not None
    newer_file_object: Final = read_row.file_object.model_copy(update={"created_at": 456})

    def another_write_lands_then_xai_answers(_request: httpx.Request) -> httpx.Response:
        managed_file_table.rows["unified-output"] = read_row.model_copy(update={"file_object": newer_file_object})
        return _xai_completed_batch()

    respx.get(f"{_XAI_API_BASE}/v1/batches/{_XAI_BATCH_ID}").mock(side_effect=another_write_lands_then_xai_answers)

    response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router("xai"),
    )

    assert (response.bytes, response.created_at, response.filename) == (
        2565,
        123,
        _XAI_BATCH_ID,
    )
    assert managed_file_table.rows["unified-output"].file_object == newer_file_object


_NON_XAI_BATCH_OUTPUTS: Final = pytest.mark.parametrize(
    ("provider", "provider_file_id"),
    [("openai", _OPENAI_FILE_ID), ("openai", _XAI_BATCH_ID), ("xai", "file_lit9385")],
    ids=["openai-file", "openai-batch-shaped-id", "xai-input-file"],
)


def _non_xai_batch_output_row(
    provider_file_id: str, *, size_bytes: int, fallback: bool
) -> LiteLLM_ManagedFileTable:
    return _batch_output_row("xai", size_bytes=size_bytes, fallback=fallback).model_copy(
        update={"model_mappings": {"model-123": provider_file_id}, "flat_model_file_ids": [provider_file_id]}
    )


def _provider_file_details_route(provider_file_id: str, *, size_bytes: int) -> respx.Route:
    return respx.get(url__regex=rf".*/files/{provider_file_id}$").respond(
        200,
        json={
            "id": provider_file_id,
            "object": "file",
            "bytes": size_bytes,
            "created_at": 456,
            "filename": "output.jsonl",
            "purpose": "batch_output",
            "status": "processed",
        },
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@_NON_XAI_BATCH_OUTPUTS
@respx.mock
async def test_store_batch_output_file_leaves_an_unsized_non_xai_row_alone(provider: str, provider_file_id: str):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    row: Final = _non_xai_batch_output_row(provider_file_id, size_bytes=0, fallback=False)
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)
    provider_route: Final = _provider_file_details_route(provider_file_id, size_bytes=836)
    with patch.object(proxy_server_module, "llm_router", _provider_router(provider)):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=provider_file_id,
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    assert (provider_route.call_count, managed_file_table.update_many_calls, managed_file_table.upsert_calls) == (
        0,
        [],
        [],
    )
    assert managed_file_table.rows["unified-output"].file_object == row.file_object


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@_NON_XAI_BATCH_OUTPUTS
@respx.mock
async def test_store_batch_output_file_saves_non_xai_provider_details_unguarded_and_as_reported(
    provider: str, provider_file_id: str
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _non_xai_batch_output_row(provider_file_id, size_bytes=0, fallback=True)
    )
    _provider_file_details_route(provider_file_id, size_bytes=0)
    with patch.object(proxy_server_module, "llm_router", _provider_router(provider)):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=provider_file_id,
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.bytes, stored.created_at, stored.filename) == (0, 456, "output.jsonl")
    assert managed_file_table.update_many_calls == [
        ({"unified_file_id": "unified-output"}, {"file_object": stored.model_dump_json()})
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@_NON_XAI_BATCH_OUTPUTS
@respx.mock
async def test_store_batch_output_file_registers_non_xai_provider_details_without_the_measured_size(
    provider: str, provider_file_id: str
):
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    _provider_file_details_route(provider_file_id, size_bytes=0)
    with patch.object(proxy_server_module, "llm_router", _provider_router(provider)):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id=provider_file_id,
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
            size_bytes=2565,
        )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (stored.bytes, stored.created_at, stored.filename) == (0, 456, "output.jsonl")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@_NON_XAI_BATCH_OUTPUTS
@respx.mock
async def test_afile_retrieve_refresh_of_a_non_xai_row_answers_and_saves_the_provider_details_as_reported(
    provider: str, provider_file_id: str
):
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _non_xai_batch_output_row(provider_file_id, size_bytes=2565, fallback=True)
    )
    _provider_file_details_route(provider_file_id, size_bytes=0)

    response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router(provider),
    )
    next_response: Final = await proxy_managed_files.afile_retrieve(
        file_id="unified-output",
        litellm_parent_otel_span=None,
        llm_router=_provider_router(provider),
    )

    stored: Final = managed_file_table.rows["unified-output"].file_object
    assert stored is not None
    assert (response.bytes, response.created_at, response.filename) == (0, 456, "output.jsonl")
    assert next_response.model_dump() == response.model_dump()
    assert (stored.bytes, stored.created_at) == (0, 456)
    assert managed_file_table.update_many_calls == [
        ({"unified_file_id": "unified-output"}, {"file_object": stored.model_dump_json()})
    ]


@pytest.mark.asyncio
async def test_store_batch_output_file_rejects_non_provider_model_prefix():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    with (
        patch.object(proxy_server_module, "llm_router", None),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            model_name="my-team/gpt-4o",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_not_called()
    stored_object: Final = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.litellm_details_fallback is None


@pytest.mark.asyncio
async def test_store_batch_output_file_marks_fallback_after_four_transient_failures():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=[HTTPException(status_code=500) for _ in range(4)],
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
            size_bytes=836,
        )

    assert retrieve.await_count == 4
    assert [call.kwargs["max_retries"] for call in retrieve.call_args_list] == [0, 0, 0, 0]
    assert sleep_calls == [0.5, 1.0, 2.0]
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.litellm_details_fallback is True
    stored_file_object_json: Final = managed_file_table.upsert_calls[0][1]["create"]["file_object"]
    assert isinstance(stored_file_object_json, str)
    assert json.loads(stored_file_object_json)["litellm_details_fallback"] is True


@pytest.mark.asyncio
async def test_store_batch_output_file_skips_lookup_for_fallback_written_moments_ago():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _marked_fallback_file_row(created_at=int(time.time()))
    )

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
            size_bytes=836,
        )

    retrieve.assert_not_awaited()
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert (stored_object.bytes, stored_object.litellm_details_fallback) == (836, True)
    assert managed_file_table.upsert_calls == []
    assert managed_file_table.update_many_calls[0][0] == {
        "unified_file_id": "unified-output"
    }
    assert set(managed_file_table.update_many_calls[0][1]) == {"file_object"}


@pytest.mark.asyncio
async def test_store_batch_output_file_does_not_retry_not_found():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        sleep=record_sleep
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=404),
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_awaited_once()
    assert sleep_calls == []
    stored_object = managed_file_table.rows["unified-output"].file_object
    assert stored_object is not None
    assert stored_object.litellm_details_fallback is True


@pytest.mark.asyncio
async def test_store_batch_output_file_refreshes_marked_fallback_on_later_write():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import OpenAIFileObject

    row = _marked_fallback_file_row()
    provider_object = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch("litellm.afile_retrieve", new_callable=AsyncMock, return_value=provider_object) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_awaited_once()
    refreshed = managed_file_table.rows["unified-output"].file_object
    assert refreshed is not None
    assert refreshed.id == "unified-output"
    assert refreshed.bytes == 836
    assert refreshed.litellm_details_fallback is None
    assert managed_file_table.update_many_calls == [
        ({"unified_file_id": "unified-output"}, {"file_object": refreshed.model_dump_json()})
    ]
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
async def test_store_batch_output_file_does_not_recreate_deleted_row_after_refresh():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    provider_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}

    async def delete_then_return_file(**_kwargs: object) -> OpenAIFileObject:
        await managed_file_table.delete(where={"unified_file_id": "unified-output"})
        return provider_object

    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=delete_then_return_file,
        ),
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123"),
            litellm_parent_otel_span=None,
        )

    assert "unified-output" not in managed_file_table.rows
    assert managed_file_table.upsert_calls == []
    assert len(managed_file_table.update_many_calls) == 1
    saved_file_object_json: Final = cast(
        str, managed_file_table.update_many_calls[0][1]["file_object"]
    )
    saved_file_object: Final = json.loads(saved_file_object_json)
    assert saved_file_object["id"] == "unified-output"
    assert (
        await proxy_managed_files.internal_usage_cache.async_get_cache(
            key="unified-output",
            litellm_parent_otel_span=None,
        )
        is None
    )


@pytest.mark.asyncio
async def test_store_batch_output_file_keeps_marked_fallback_when_retryable_details_still_fail():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=404),
        ) as retrieve,
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
        )

    retrieve.assert_awaited_once()
    assert managed_file_table.upsert_calls == []
    assert managed_file_table.rows["unified-output"].file_object.created_at == 123


@pytest.mark.asyncio
async def test_store_batch_output_file_updates_only_size_for_failed_marked_fallback():
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import UserAPIKeyAuth

    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )
    with (
        patch.object(proxy_server_module, "llm_router", router),
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=404),
        ),
    ):
        await proxy_managed_files.store_batch_output_file(
            unified_file_id="unified-output",
            provider_file_id="provider-output",
            model_id="model-123",
            owner=UserAPIKeyAuth(user_id="user-123", team_id="team-123"),
            litellm_parent_otel_span=None,
            size_bytes=836,
        )

    updated = managed_file_table.rows["unified-output"].file_object
    assert updated is not None
    assert updated.bytes == 836
    assert updated.created_at == 123
    assert updated.litellm_details_fallback is True


@pytest.mark.asyncio
async def test_afile_delete_returns_provider_response_when_stored_file_object_none():
    """
    Test that afile_delete returns the provider's delete response when the
    stored file_object is None (e.g., for batch output files).
    """
    from litellm.types.llms.openai import OpenAIFileObject

    unified_file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsdGVzdC1pZDt0YXJnZXRfbW9kZWxfbmFtZXMsZ3B0LTRvO2xsbV9vdXRwdXRfZmlsZV9pZCxmaWxlLXByb3ZpZGVyLXh5ejtsbG1fb3V0cHV0X2ZpbGVfbW9kZWxfaWQsbW9kZWwtMTIz"

    prisma_client = AsyncMock()
    db_record = MagicMock()
    db_record.model_mappings = '{"model-123": "file-provider-xyz"}'
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(
        return_value=db_record
    )
    prisma_client.db.litellm_managedfiletable.delete = AsyncMock()

    internal_usage_cache = MagicMock()
    internal_usage_cache.async_get_cache = AsyncMock(
        return_value={
            "unified_file_id": unified_file_id,
            "model_mappings": {"model-123": "file-provider-xyz"},
            "flat_model_file_ids": ["file-provider-xyz"],
            "file_object": None,
            "created_by": "test-user",
            "updated_by": "test-user",
        }
    )
    internal_usage_cache.async_set_cache = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache,
        prisma_client=prisma_client,
    )

    # Mock the delete_unified_file_id to return None (simulating file_object=None)
    proxy_managed_files.delete_unified_file_id = AsyncMock(return_value=None)

    # Mock router response
    provider_delete_response = OpenAIFileObject(
        id="file-provider-xyz",
        object="file",
        bytes=1234,
        created_at=1234567890,
        filename="test.jsonl",
        purpose="batch",
    )

    mock_router = MagicMock()
    mock_router.afile_delete = AsyncMock(return_value=provider_delete_response)

    result = await proxy_managed_files.afile_delete(
        file_id=unified_file_id,
        litellm_parent_otel_span=None,
        llm_router=mock_router,
    )

    # Should return the provider response with the unified file ID
    assert result is not None
    assert result.id == unified_file_id


@pytest.mark.asyncio
async def test_afile_retrieve_fetches_from_provider_when_file_object_none():
    """
    Test that afile_retrieve fetches from the provider when the stored
    file_object is None (e.g., for batch output files).
    """
    from litellm.types.llms.openai import OpenAIFileObject

    stored_file = LiteLLM_ManagedFileTable(
        unified_file_id="test-unified-file-id",
        file_object=None,
        model_mappings={"model-123": "file-provider-xyz"},
        flat_model_file_ids=["file-provider-xyz"],
        created_by="user-123",
    )
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        stored_file, sleep=record_sleep
    )

    # Mock the router and provider response
    provider_file_response = OpenAIFileObject(
        id="file-provider-xyz",
        object="file",
        bytes=5678,
        created_at=1234567890,
        filename="output.jsonl",
        purpose="batch_output",
    )

    mock_router = MagicMock()
    mock_router.registry.return_value.credentials = MagicMock(
        return_value={
            "api_key": "test-key",
            "api_base": "https://api.openai.com",
        }
    )

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        side_effect=[HTTPException(status_code=500), provider_file_response],
    ) as mock_afile_retrieve:
        mock_afile_retrieve.return_value = provider_file_response

        unified_file_id = "test-unified-file-id"
        result = await proxy_managed_files.afile_retrieve(
            file_id=unified_file_id,
            litellm_parent_otel_span=None,
            llm_router=mock_router,
        )

        # Should return the provider response with the unified file ID
        assert result is not None
        assert result.id == unified_file_id
        assert mock_afile_retrieve.await_count == 2
        assert [call.kwargs["max_retries"] for call in mock_afile_retrieve.call_args_list] == [0, 0]
        assert sleep_calls == [0.5]
        assert managed_file_table.upsert_calls == []


TEAM_BUCKET_FILE_ID: Final = "s3://team-a-bucket/litellm-batch-outputs/job-1/input.jsonl.out"


def _managed_files_holding_a_team_bucket_file() -> PROXY_LiteLLMManagedFiles:
    internal_usage_cache: Final = MagicMock()
    internal_usage_cache.async_get_cache = AsyncMock(
        return_value={
            "unified_file_id": _managed_output_file_id(TEAM_BUCKET_FILE_ID),
            "model_mappings": {"model-1": TEAM_BUCKET_FILE_ID},
            "flat_model_file_ids": [TEAM_BUCKET_FILE_ID],
            "file_object": None,
            "created_by": "user-a",
            "updated_by": "user-a",
        }
    )
    internal_usage_cache.async_set_cache = AsyncMock()
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)
    managed_files: Final = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=internal_usage_cache, prisma_client=prisma_client
    )
    managed_files.delete_unified_file_id = AsyncMock(return_value=None)
    return managed_files


@pytest.mark.asyncio
async def test_deleting_a_managed_file_in_a_team_bucket_names_that_bucket_to_the_provider():
    router: Final = MagicMock()
    router.afile_delete = AsyncMock(return_value=MagicMock())

    await _managed_files_holding_a_team_bucket_file().afile_delete(
        file_id=_managed_output_file_id(TEAM_BUCKET_FILE_ID), litellm_parent_otel_span=None, llm_router=router
    )

    assert router.afile_delete.call_args.kwargs["file_id"] == TEAM_BUCKET_FILE_ID
    assert router.afile_delete.call_args.kwargs["stored_s3_bucket_name"] == "team-a-bucket"


@pytest.mark.asyncio
async def test_reading_a_managed_file_in_a_team_bucket_names_that_bucket_to_the_provider():
    router: Final = MagicMock()
    router.afile_content = AsyncMock(return_value=MagicMock())

    await _managed_files_holding_a_team_bucket_file().afile_content(
        file_id=_managed_output_file_id(TEAM_BUCKET_FILE_ID), litellm_parent_otel_span=None, llm_router=router
    )

    assert router.afile_content.call_args.kwargs["file_id"] == TEAM_BUCKET_FILE_ID
    assert router.afile_content.call_args.kwargs["stored_s3_bucket_name"] == "team-a-bucket"


@pytest.mark.asyncio
async def test_refreshing_a_managed_file_in_a_team_bucket_names_that_bucket_to_the_provider():
    from litellm.types.llms.openai import OpenAIFileObject

    stored_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-team-file",
        file_object=None,
        model_mappings={"model-1": TEAM_BUCKET_FILE_ID},
        flat_model_file_ids=[TEAM_BUCKET_FILE_ID],
        created_by="user-a",
    )
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)
    router: Final = MagicMock()
    router.registry.return_value.credentials = MagicMock(
        return_value={"custom_llm_provider": "bedrock", "s3_bucket_name": "model-bucket"}
    )
    provider_file: Final = OpenAIFileObject(
        id=TEAM_BUCKET_FILE_ID, object="file", bytes=1, created_at=1, filename="input.jsonl.out", purpose="batch_output"
    )

    with patch("litellm.afile_retrieve", new_callable=AsyncMock, return_value=provider_file) as provider_retrieve:
        refreshed: Final = await proxy_managed_files.afile_retrieve(
            file_id="unified-team-file", litellm_parent_otel_span=None, llm_router=router
        )

    assert (refreshed.id, refreshed.filename) == ("unified-team-file", "input.jsonl.out")
    assert provider_retrieve.call_args.kwargs["file_id"] == TEAM_BUCKET_FILE_ID
    assert provider_retrieve.call_args.kwargs["stored_s3_bucket_name"] == "team-a-bucket"


@pytest.mark.asyncio
async def test_afile_retrieve_raises_error_when_no_router_and_file_object_none():
    """
    Test that afile_retrieve raises an appropriate error when file_object is None
    and no llm_router is provided to fetch from the provider.
    """
    stored_file = LiteLLM_ManagedFileTable(
        unified_file_id="test-unified-file-id",
        file_object=None,
        model_mappings={"model-123": "file-provider-xyz"},
        flat_model_file_ids=["file-provider-xyz"],
        created_by="user-123",
    )
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)

    unified_file_id = "test-unified-file-id"

    with pytest.raises(Exception, match='LiteLLM Managed File object with id=test-unified-file-id') as exc_info:
        await proxy_managed_files.afile_retrieve(
            file_id=unified_file_id,
            litellm_parent_otel_span=None,
            llm_router=None,
        )

    assert "no provider route to fetch it" in str(exc_info.value)


@pytest.mark.asyncio
async def test_afile_retrieve_returns_stored_file_object_when_exists():
    """
    Test that afile_retrieve returns the stored file_object directly when it exists
    (the normal case for user-uploaded files).
    """
    from litellm.types.llms.openai import OpenAIFileObject

    stored_file_object = OpenAIFileObject(
        id="test-unified-file-id",
        object="file",
        bytes=1234,
        created_at=1234567890,
        filename="input.jsonl",
        purpose="batch",
    )
    stored_file = LiteLLM_ManagedFileTable(
        unified_file_id="test-unified-file-id",
        file_object=stored_file_object,
        model_mappings={"model-123": "provider-file-id"},
        flat_model_file_ids=["provider-file-id"],
        created_by="user-123",
    )
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)
    router = MagicMock()

    with patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve:
        result = await proxy_managed_files.afile_retrieve(
            file_id="test-unified-file-id",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert result == stored_file_object
    retrieve.assert_not_called()


@pytest.mark.asyncio
async def test_afile_retrieve_refreshes_marked_fallback_and_preserves_ownership():
    from litellm.types.llms.openai import OpenAIFileObject

    row = _marked_fallback_file_row()
    provider_object = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}

    with patch("litellm.afile_retrieve", new_callable=AsyncMock, return_value=provider_object) as retrieve:
        response = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert response == provider_object.model_copy(update={"id": "unified-output"})
    assert "litellm_details_fallback" not in response.model_dump()
    retrieve.assert_awaited_once()
    updated_row = managed_file_table.rows["unified-output"]
    assert updated_row.file_object == response
    assert updated_row.created_by == "user-123"
    assert updated_row.team_id == "team-123"
    assert managed_file_table.update_many_calls[0][1] == {
        "file_object": response.model_dump_json()
    }
    assert managed_file_table.upsert_calls == []
    cached_row = await proxy_managed_files.internal_usage_cache.async_get_cache(
        key="unified-output",
        litellm_parent_otel_span=None,
    )
    assert cached_row["file_object"]["bytes"] == 836


@pytest.mark.asyncio
async def test_afile_retrieve_refreshes_marked_fallback_without_router_from_model_name():
    row: Final = _marked_fallback_file_row().model_copy(
        update={"model_mappings": {"bedrock/model-x": "provider-output"}}
    )
    provider_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        return_value=provider_object,
    ) as retrieve:
        response: Final = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=None,
        )

    assert response.bytes == 836
    assert response.id == "unified-output"
    assert response.litellm_details_fallback is None
    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["custom_llm_provider"] == "bedrock"
    assert retrieve.await_args.kwargs["max_retries"] == 0
    updated_row: Final = managed_file_table.rows["unified-output"]
    assert updated_row.file_object == response
    assert updated_row.model_mappings == {"bedrock/model-x": "provider-output"}
    assert updated_row.created_by == "user-123"
    assert updated_row.team_id == "team-123"


@pytest.mark.asyncio
async def test_afile_retrieve_uses_model_name_when_router_does_not_know_deployment():
    row: Final = _marked_fallback_file_row().model_copy(
        update={"model_mappings": {"bedrock/model-x": "provider-output"}}
    )
    provider_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = None
    proxy_managed_files, _ = _managed_files_with_fake_prisma(row)

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        return_value=provider_object,
    ) as retrieve:
        response: Final = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert response.bytes == 836
    retrieve.assert_awaited_once()
    router.registry.return_value.credentials.assert_called_once_with(
        "bedrock/model-x", form="with_provider"
    )
    assert retrieve.await_args.kwargs["custom_llm_provider"] == "bedrock"
    assert retrieve.await_args.kwargs["max_retries"] == 0


@pytest.mark.asyncio
async def test_afile_retrieve_does_not_recreate_deleted_row_after_refresh():
    row: Final = _marked_fallback_file_row()
    provider_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(row)

    async def delete_row_then_return_file(
        *, file_id: str, **_options: object
    ) -> OpenAIFileObject:
        assert file_id == "provider-output"
        deleted_row: Final = await managed_file_table.delete(
            where={"unified_file_id": "unified-output"}
        )
        assert deleted_row is not None
        return provider_object

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        side_effect=delete_row_then_return_file,
    ):
        response: Final = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert response.bytes == 836
    assert "unified-output" not in managed_file_table.rows
    assert managed_file_table.upsert_calls == []
    cached_row: Final = await proxy_managed_files.internal_usage_cache.async_get_cache(
        key="unified-output",
        litellm_parent_otel_span=None,
    )
    assert cached_row is None


@pytest.mark.asyncio
async def test_afile_retrieve_case3_includes_provider_error_text():
    stored_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=None,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = None
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)

    with (
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=HTTPException(
                status_code=404,
                detail="provider file is missing",
            ),
        ),
        pytest.raises(
            Exception,
            match="Failed to retrieve file unified-output from provider",
        ) as error,
    ):
        await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert type(error.value) is Exception
    assert str(error.value) == (
        "Failed to retrieve file unified-output from provider: "
        "404: provider file is missing"
    )


@pytest.mark.asyncio
async def test_afile_retrieve_case3_uses_default_provider_for_unknown_router_deployment():
    stored_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=None,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = None
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)
    provider_file_object: Final = OpenAIFileObject(
        id="provider-output",
        object="file",
        bytes=836,
        created_at=456,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        return_value=provider_file_object,
    ) as retrieve:
        response: Final = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert response.bytes == 836
    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["file_id"] == "provider-output"
    assert retrieve.await_args.kwargs["max_retries"] == 0
    assert "custom_llm_provider" not in retrieve.await_args.kwargs


@pytest.mark.asyncio
async def test_afile_retrieve_case3_times_out_on_default_provider_route():
    stored_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=None,
        model_mappings={"model-123": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    router: Final = MagicMock()
    router.registry.return_value.credentials.return_value = None
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)

    async def never_answers(**_options: object) -> None:
        await asyncio.Event().wait()

    with (
        patch(
            "litellm.afile_retrieve",
            new_callable=AsyncMock,
            side_effect=never_answers,
        ) as retrieve,
        patch(
            "litellm_enterprise.proxy.hooks.managed_files.BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS",
            0.01,
        ),
        pytest.raises(Exception, match="Provider file retrieve timed out"),
    ):
        await asyncio.wait_for(
            proxy_managed_files.afile_retrieve(
                file_id="unified-output",
                litellm_parent_otel_span=None,
                llm_router=router,
            ),
            timeout=1,
        )

    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["file_id"] == "provider-output"
    assert retrieve.await_args.kwargs["max_retries"] == 0
    assert "custom_llm_provider" not in retrieve.await_args.kwargs


@pytest.mark.asyncio
async def test_afile_retrieve_case3_without_route_raises_accurate_error():
    import litellm.proxy.proxy_server as proxy_server_module

    stored_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id="unified-output",
        file_object=None,
        model_mappings={"my-team/gpt-4o": "provider-output"},
        flat_model_file_ids=["provider-output"],
        created_by="user-123",
    )
    proxy_managed_files, _ = _managed_files_with_fake_prisma(stored_file)
    with (
        patch.object(proxy_server_module, "llm_router", None),
        patch("litellm.afile_retrieve", new_callable=AsyncMock) as retrieve,
        pytest.raises(Exception, match="no provider route to fetch it"),
    ):
        await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=None,
        )

    retrieve.assert_not_called()


@pytest.mark.asyncio
async def test_afile_retrieve_returns_marked_fallback_without_marker_when_refresh_fails():
    router = MagicMock()
    router.registry.return_value.credentials.return_value = {"api_key": "key"}
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )

    with patch(
        "litellm.afile_retrieve",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=404),
    ) as retrieve:
        response = await proxy_managed_files.afile_retrieve(
            file_id="unified-output",
            litellm_parent_otel_span=None,
            llm_router=router,
        )

    assert response.bytes == 0
    assert response.id == "unified-output"
    assert "litellm_details_fallback" not in response.model_dump()
    retrieve.assert_awaited_once()
    assert managed_file_table.upsert_calls == []


@pytest.mark.asyncio
async def test_afile_retrieve_raises_error_for_non_managed_file():
    """
    Test that afile_retrieve raises an error when the file_id is not found
    in the managed files table.
    """
    proxy_managed_files, _ = _managed_files_with_fake_prisma()

    with pytest.raises(Exception, match='LiteLLM Managed File object with id=non-existent-file-id') as exc_info:
        await proxy_managed_files.afile_retrieve(
            file_id="non-existent-file-id",
            litellm_parent_otel_span=None,
        )

    assert "not found" in str(exc_info.value)


@pytest.mark.asyncio
async def test_list_batches_from_managed_objects_table():

    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    batch_record_1 = MagicMock()
    batch_record_1.unified_object_id = "unified-batch-id-1"
    batch_record_1.file_object = json.dumps(
        {
            "id": "batch_abc123",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1234567890,
            "input_file_id": "file-input-1",
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
        }
    )

    batch_record_2 = MagicMock()
    batch_record_2.unified_object_id = "unified-batch-id-2"
    batch_record_2.file_object = json.dumps(
        {
            "id": "batch_xyz789",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "in_progress",
            "created_at": 1234567891,
            "input_file_id": "file-input-2",
            "request_counts": {"total": 5, "completed": 2, "failed": 0},
        }
    )

    prisma_client.db.litellm_managedobjecttable.find_many.return_value = [
        batch_record_1,
        batch_record_2,
    ]

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=10,
    )

    assert result["object"] == "list"
    assert len(result["data"]) == 2
    assert result["data"][0].id == "unified-batch-id-1"
    assert result["data"][1].id == "unified-batch-id-2"
    assert result["first_id"] == "unified-batch-id-1"
    assert result["last_id"] == "unified-batch-id-2"

    # Should filter by user_id (created_by)
    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_once_with(
        where={"file_purpose": "batch", "created_by": "test-user"},
        take=11,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
    )


@pytest.mark.asyncio
async def test_list_batches_from_managed_objects_table_empty_list():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = []

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
    )

    assert result["object"] == "list"
    assert len(result["data"]) == 0
    assert result["first_id"] is None
    assert result["last_id"] is None
    assert result["has_more"] is False

    # Verify where clause includes created_by filter
    # Default take is 20 when no limit is provided
    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_once_with(
        where={"file_purpose": "batch", "created_by": "test-user"},
        take=21,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
    )


def _create_unified_batch_id(model_id: str, batch_id: str) -> str:
    import base64

    unified_str = f"litellm_proxy;model_id:{model_id};llm_batch_id:{batch_id}"
    return base64.urlsafe_b64encode(unified_str.encode()).decode().rstrip("=")


def _decode_unified_id(b64_id: str) -> str:
    return base64.urlsafe_b64decode(b64_id + "=" * (-len(b64_id) % 4)).decode()


def _terminal_batch_record(
    unified_batch_uid: str,
    raw_input_file_id: str,
    raw_output_file_id: str,
    raw_error_file_id: str,
):
    record = MagicMock()
    record.unified_object_id = unified_batch_uid
    record.created_by = "owner-user"
    record.team_id = "owner-team"
    record.status = "cancelled"
    record.file_object = json.dumps(
        {
            "id": "batch-raw-456",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "cancelled",
            "created_at": 1234567890,
            "input_file_id": raw_input_file_id,
            "output_file_id": raw_output_file_id,
            "error_file_id": raw_error_file_id,
        }
    )
    return record


@pytest.mark.asyncio
async def test_list_batches_registers_and_returns_unified_output_file_ids():
    """A stored batch blob with raw provider file IDs (e.g. persisted by the cost
    poller for a cancelled batch) must be listed with unified managed IDs, and the
    output/error files must be registered in the managed file table so GET
    /files/{id}/content can route them."""
    from litellm.proxy._types import UserAPIKeyAuth

    unified_batch_uid = _create_unified_batch_id("model-123", "batch-456")
    raw_input_file_id = "file-list-in-1"
    raw_output_file_id = "file-list-out-1"
    raw_error_file_id = "file-list-err-1"
    unified_input_file_id = base64.urlsafe_b64encode(
        b"litellm_proxy:application/octet-stream;unified_id,in-1;target_model_names,gpt-5-batch"
    ).decode()

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = [
        _terminal_batch_record(
            unified_batch_uid, raw_input_file_id, raw_output_file_id, raw_error_file_id
        )
    ]

    input_file_row = MagicMock()
    input_file_row.unified_file_id = unified_input_file_id
    input_file_row.flat_model_file_ids = [raw_input_file_id]

    prisma_client.db.litellm_managedfiletable.find_many = AsyncMock(
        return_value=[input_file_row]
    )
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="owner-user"),
        limit=10,
    )

    listed = result["data"][0]
    assert listed.id == unified_batch_uid
    assert listed.input_file_id == unified_input_file_id

    bulk_lookup = prisma_client.db.litellm_managedfiletable.find_many.await_args
    assert set(bulk_lookup.kwargs["where"]["flat_model_file_ids"]["hasSome"]) == {
        raw_input_file_id,
        raw_output_file_id,
        raw_error_file_id,
    }

    decoded_output = _decode_unified_id(listed.output_file_id)
    assert decoded_output.startswith("litellm_proxy")
    assert f"llm_output_file_id,{raw_output_file_id}" in decoded_output
    assert "llm_output_file_model_id,model-123" in decoded_output
    assert "target_model_names,gpt-5-batch" in decoded_output

    decoded_error = _decode_unified_id(listed.error_file_id)
    assert f"llm_output_file_id,{raw_error_file_id}" in decoded_error

    upsert_calls = prisma_client.db.litellm_managedfiletable.upsert.await_args_list
    stored_raw_ids = {
        c.kwargs["data"]["create"]["flat_model_file_ids"][0] for c in upsert_calls
    }
    assert stored_raw_ids == {raw_output_file_id, raw_error_file_id}
    for c in upsert_calls:
        assert c.kwargs["data"]["create"]["created_by"] == "owner-user"
        assert c.kwargs["data"]["create"]["team_id"] == "owner-team"


@pytest.mark.asyncio
async def test_afile_list_returns_persisted_batch_output_file():
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, _ = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )

    result = await proxy_managed_files.afile_list(
        purpose="batch_output",
        user_api_key_dict=UserAPIKeyAuth(user_id="owner-user"),
        litellm_parent_otel_span=None,
        limit=10,
    )

    listed = result.data[0]
    assert listed.id == "unified-output"
    assert listed.filename == "output.jsonl"
    assert listed.bytes == 0
    assert listed.purpose == "batch_output"
    assert "litellm_details_fallback" not in listed.model_dump()


@pytest.mark.asyncio
async def test_get_user_created_file_ids_strips_fallback_marker():
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_managed_files, _ = _managed_files_with_fake_prisma(
        _marked_fallback_file_row()
    )

    files = await proxy_managed_files.get_user_created_file_ids(
        UserAPIKeyAuth(user_id="user-123"),
        ["provider-output"],
    )

    assert len(files) == 1
    assert files[0].id == "unified-output"
    assert "litellm_details_fallback" not in files[0].model_dump()


@pytest.mark.asyncio
async def test_list_batches_resolves_existing_managed_rows_without_minting():
    """When the raw provider file IDs already have managed file rows, listing must
    swap in the existing unified IDs via one bulk lookup for the whole page, with
    no per-row queries and no duplicate upserts."""
    from litellm.proxy._types import UserAPIKeyAuth

    unified_input_file_id = base64.urlsafe_b64encode(
        b"litellm_proxy:application/octet-stream;unified_id,in-9;target_model_names,gpt-5-batch"
    ).decode()
    raw_output_file_ids = ["file-list-out-existing-1", "file-list-out-existing-2"]
    existing_unified_output_ids = [
        base64.urlsafe_b64encode(
            f"litellm_proxy:application/json;unified_id,u-{i};llm_output_file_id,{raw_id}".encode()
        ).decode()
        for i, raw_id in enumerate(raw_output_file_ids)
    ]

    records = [
        _terminal_batch_record(
            _create_unified_batch_id("model-123", f"batch-{i}"),
            unified_input_file_id,
            raw_id,
            "",
        )
        for i, raw_id in enumerate(raw_output_file_ids)
    ]

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = records

    existing_rows = [
        MagicMock(unified_file_id=unified_id, flat_model_file_ids=[raw_id])
        for raw_id, unified_id in zip(raw_output_file_ids, existing_unified_output_ids)
    ]

    prisma_client.db.litellm_managedfiletable.find_many = AsyncMock(
        return_value=existing_rows
    )
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="owner-user"),
        limit=10,
    )

    assert [b.output_file_id for b in result["data"]] == existing_unified_output_ids
    prisma_client.db.litellm_managedfiletable.find_many.assert_awaited_once()
    prisma_client.db.litellm_managedfiletable.find_first.assert_not_awaited()
    prisma_client.db.litellm_managedfiletable.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_batches_caps_page_size_at_100():
    """The list page size must be capped at 100 rows (matching OpenAI's limit)
    even when the caller asks for more, so one request cannot fan out into an
    unbounded scan."""
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = []

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="owner-user"),
        limit=100000,
    )

    assert (
        prisma_client.db.litellm_managedobjecttable.find_many.await_args.kwargs["take"]
        == 101
    )
    assert result["data"] == []


@pytest.mark.asyncio
async def test_list_batches_from_managed_objects_table_provider_filter_raises_exception():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # Filtering by provider should raise Exception
    with pytest.raises(Exception, match="Filtering by 'provider' is not supported when using managed") as exc_info:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            limit=10,
            provider="openai",
        )

    assert str(exc_info.value) == (
        "Filtering by 'provider' is not supported when using managed batches."
    )

    # Verify find_many was NOT called since exception is raised before database query
    prisma_client.db.litellm_managedobjecttable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_list_batches_from_managed_objects_table_target_model_name_filter_raises_exception():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # Filtering by provider should raise Exception
    with pytest.raises(Exception, match="Filtering by 'target_model_names' is not supported when") as exc_info:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            limit=10,
            target_model_names="gpt-5.5,gpt-3.5",
        )

    assert str(exc_info.value) == (
        "Filtering by 'target_model_names' is not supported when using managed batches."
    )

    # Verify find_many was NOT called since exception is raised before database query
    prisma_client.db.litellm_managedobjecttable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_list_batches_from_managed_objects_table_filters_by_created_by():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Create batch for user1
    batch_user1 = MagicMock()
    batch_user1.unified_object_id = "unified-batch-user1"
    batch_user1.file_object = json.dumps(
        {
            "id": "batch_user1_abc",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1234567890,
            "input_file_id": "file-input-user1",
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
        }
    )

    # Create batch for user2
    batch_user2 = MagicMock()
    batch_user2.unified_object_id = "unified-batch-user2"
    batch_user2.file_object = json.dumps(
        {
            "id": "batch_user2_xyz",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1234567891,
            "input_file_id": "file-input-user2",
            "request_counts": {"total": 2, "completed": 2, "failed": 0},
        }
    )

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # Query with user1's API key - should only return user1's batch
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = [batch_user1]
    result_user1 = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="user1"),
        limit=10,
    )

    assert len(result_user1["data"]) == 1
    assert result_user1["data"][0].id == "unified-batch-user1"
    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_with(
        where={"file_purpose": "batch", "created_by": "user1"},
        take=11,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
    )

    # Query with user2's API key - should only return user2's batch
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = [batch_user2]
    result_user2 = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="user2"),
        limit=10,
    )

    assert len(result_user2["data"]) == 1
    assert result_user2["data"][0].id == "unified-batch-user2"
    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_with(
        where={"file_purpose": "batch", "created_by": "user2"},
        take=11,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
    )


@pytest.mark.asyncio
async def test_list_batches_pagination_uses_unified_object_id_cursor():
    """Regression for LIT-4678.

    The ``after`` cursor a client sends back is a batch's ``unified_object_id``
    (that is what is returned as ``.id`` / ``last_id``). Paginating must use a
    Prisma cursor on the unique ``unified_object_id`` column, not a
    ``where id > after`` filter against the random-uuid primary key.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = MagicMock()
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = []

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=5,
        after="unified-batch-id-7",
    )

    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_once_with(
        where={"file_purpose": "batch", "created_by": "test-user"},
        take=6,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
        cursor={"unified_object_id": "unified-batch-id-7"},
        skip=1,
    )

    _, call_kwargs = prisma_client.db.litellm_managedobjecttable.find_many.call_args
    assert "id" not in call_kwargs["where"]


@pytest.mark.asyncio
async def test_list_batches_pagination_walks_all_pages_without_loops_or_gaps():
    """Regression for LIT-4678.

    Simulates the managed-objects table (random-uuid ``id`` primary key,
    base64 ``unified_object_id``, reverse-chronological ``created_at``) and
    walks every page the way a client would, feeding ``last_id`` back as
    ``after``. With the old ``where id > after`` cursor this loops and drops
    batches; the fixed cursor returns each batch exactly once, newest first.
    """
    import uuid as _uuid

    from litellm.proxy._types import UserAPIKeyAuth

    def _unified_id(i: int) -> str:
        raw = f"litellm_proxy;model_id:gpt-4o-batch;llm_batch_id:batch_{i:03d}"
        return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")

    total = 10
    rows = []
    for i in range(total):
        row = MagicMock()
        row.id = str(_uuid.uuid4())
        row.unified_object_id = _unified_id(i)
        row.created_at = 1_000_000 + i
        row.file_object = json.dumps(
            {
                "id": f"batch_provider_{i:03d}",
                "object": "batch",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "status": "completed",
                "created_at": 1_000_000 + i,
                "input_file_id": f"file-input-{i:03d}",
                "request_counts": {"total": 1, "completed": 1, "failed": 0},
            }
        )
        rows.append(row)

    async def fake_find_many(where, take, order, cursor=None, skip=0):
        result = list(rows)
        id_filter = where.get("id")
        if isinstance(id_filter, dict) and "gt" in id_filter:
            result = [r for r in result if r.id > id_filter["gt"]]
        order_keys = order if isinstance(order, list) else [order]
        for clause in reversed(order_keys):
            (order_field, direction), = clause.items()
            result.sort(
                key=lambda r: getattr(r, order_field), reverse=(direction == "desc")
            )
        if cursor is not None:
            (cur_field, cur_val), = cursor.items()
            idx = next(
                (i for i, r in enumerate(result) if getattr(r, cur_field) == cur_val),
                None,
            )
            if idx is None:
                return []
            result = result[idx + skip:]
        return result[:take]

    async def fake_find_first(where):
        return next(
            (r for r in rows if r.unified_object_id == where.get("unified_object_id")),
            None,
        )

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many = AsyncMock(
        side_effect=fake_find_many
    )
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(
        side_effect=fake_find_first
    )

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )
    user = UserAPIKeyAuth(user_id="test-user")

    seen: list = []
    after = None
    for _ in range(total + 5):
        resp = await proxy_managed_files.list_user_batches(
            user_api_key_dict=user, limit=3, after=after
        )
        page_ids = [b.id for b in resp["data"]]
        seen.extend(page_ids)
        if not resp["has_more"]:
            break
        assert page_ids, "has_more was true but the page was empty"
        assert resp["last_id"] != after, "cursor did not advance (pagination loop)"
        after = resp["last_id"]

    expected = [_unified_id(i) for i in reversed(range(total))]
    assert seen == expected
    assert len(seen) == len(set(seen))


@pytest.mark.asyncio
async def test_list_batches_pagination_stable_when_created_at_ties():
    """Regression for LIT-4678.

    Cursor pagination is only well-defined when the ``order`` fully determines
    row order. If listing ordered by non-unique ``created_at`` alone, batches
    sharing a timestamp come back in an arbitrary order that can shift between
    page requests, so a cursor row's neighbours change and batches get skipped
    or duplicated. Listing must add the unique ``unified_object_id`` as a
    tie-breaker so the order is total and pagination is stable.
    """
    import itertools
    import uuid as _uuid

    from litellm.proxy._types import UserAPIKeyAuth

    def _unified_id(i: int) -> str:
        raw = f"litellm_proxy;model_id:gpt-4o-batch;llm_batch_id:batch_{i:03d}"
        return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")

    total = 6
    shared_created_at = 1_000_000
    rows = []
    for i in range(total):
        row = MagicMock()
        row.id = str(_uuid.uuid4())
        row.unified_object_id = _unified_id(i)
        row.created_at = shared_created_at
        row.file_object = json.dumps(
            {
                "id": f"batch_provider_{i:03d}",
                "object": "batch",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "status": "completed",
                "created_at": shared_created_at,
                "input_file_id": f"file-input-{i:03d}",
                "request_counts": {"total": 1, "completed": 1, "failed": 0},
            }
        )
        rows.append(row)

    call_counter = itertools.count()

    async def fake_find_many(where, take, order, cursor=None, skip=0):
        call = next(call_counter)
        order_keys = order if isinstance(order, list) else [order]
        fields = [next(iter(clause)) for clause in order_keys]
        result = list(rows)
        for clause in reversed(order_keys):
            field, direction = next(iter(clause.items()))
            result.sort(
                key=lambda r: getattr(r, field), reverse=(direction == "desc")
            )

        def order_key(r):
            return tuple(getattr(r, f) for f in fields)

        stabilized = []
        i = 0
        while i < len(result):
            j = i
            while j < len(result) and order_key(result[j]) == order_key(result[i]):
                j += 1
            group = result[i:j]
            if len(group) > 1:
                rot = call % len(group)
                group = group[rot:] + group[:rot]
            stabilized.extend(group)
            i = j
        result = stabilized

        if cursor is not None:
            cur_field, cur_val = next(iter(cursor.items()))
            idx = next(
                (k for k, r in enumerate(result) if getattr(r, cur_field) == cur_val),
                None,
            )
            if idx is None:
                return []
            result = result[idx + skip:]
        return result[:take]

    async def fake_find_first(where):
        return next(
            (r for r in rows if r.unified_object_id == where.get("unified_object_id")),
            None,
        )

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_many = AsyncMock(
        side_effect=fake_find_many
    )
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(
        side_effect=fake_find_first
    )

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )
    user = UserAPIKeyAuth(user_id="test-user")

    seen: list = []
    after = None
    for _ in range(total + 5):
        resp = await proxy_managed_files.list_user_batches(
            user_api_key_dict=user, limit=2, after=after
        )
        page_ids = [b.id for b in resp["data"]]
        seen.extend(page_ids)
        if not resp["has_more"]:
            break
        assert page_ids, "has_more was true but the page was empty"
        assert resp["last_id"] != after, "cursor did not advance (pagination loop)"
        after = resp["last_id"]

    assert sorted(seen) == sorted(_unified_id(i) for i in range(total))
    assert len(seen) == len(set(seen)), "a tied batch was returned more than once"


def _managed_batch_row(index, file_object=None):
    row = MagicMock()
    row.id = f"pk-{index:03d}"
    row.team_id = None
    raw = f"litellm_proxy;model_id:gpt-4o-batch;llm_batch_id:batch_{index:03d}"
    row.unified_object_id = base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")
    row.created_at = 1_000_000 + index
    row.file_object = (
        file_object
        if file_object is not None
        else json.dumps(
            {
                "id": f"batch_provider_{index:03d}",
                "object": "batch",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "status": "completed",
                "created_at": 1_000_000 + index,
                "input_file_id": f"file-input-{index:03d}",
                "request_counts": {"total": 1, "completed": 1, "failed": 0},
            }
        )
    )
    return row


def _fake_managed_object_table(rows):
    async def find_many(where, take, order, cursor=None, skip=0):
        excluded = tuple(clause["unified_object_id"]["startswith"] for clause in where.get("NOT", []))
        result = sorted(
            (r for r in rows if not r.unified_object_id.startswith(excluded)),
            key=lambda r: (r.created_at, r.unified_object_id),
            reverse=True,
        )
        if cursor is not None:
            (cur_field, cur_val), = cursor.items()
            idx = next(
                (i for i, r in enumerate(result) if getattr(r, cur_field) == cur_val),
                None,
            )
            if idx is None:
                return []
            result = result[idx + skip:]
        prisma_client.rows_read += len(result[:take])
        return result[:take]

    async def find_first(where):
        return next(
            (r for r in rows if r.unified_object_id == where.get("unified_object_id")),
            None,
        )

    prisma_client = AsyncMock()
    prisma_client.rows_read = 0
    prisma_client.db.litellm_managedobjecttable.find_many = AsyncMock(
        side_effect=find_many
    )
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(
        side_effect=find_first
    )
    return prisma_client


async def _walk_batch_pages(proxy_managed_files, user, limit, max_pages=20):
    pages = []
    after = None
    for _ in range(max_pages):
        resp = await proxy_managed_files.list_user_batches(
            user_api_key_dict=user, limit=limit, after=after
        )
        pages.append(resp)
        if not resp["has_more"]:
            break
        assert resp["last_id"] is not None, "has_more was true but there is no cursor"
        after = resp["last_id"]
    return pages


def _managed_batch_row_on(index, model_id):
    row = _managed_batch_row(index)
    raw = f"litellm_proxy;model_id:{model_id};llm_batch_id:batch_{index:03d}"
    row.unified_object_id = base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")
    return row


@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_lists_only_that_provider_s_batches():
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "fw-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment"},
            },
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment"},
            },
        ]
    )
    rows = [
        _managed_batch_row_on(0, "openai-deployment"),
        _managed_batch_row_on(1, "fw-deployment"),
        _managed_batch_row_on(2, "openai-deployment"),
        _managed_batch_row_on(3, "fw-deployment"),
        _managed_batch_row_on(4, "removed-deployment"),
    ]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=_fake_managed_object_table(rows)
    )

    seen = []
    after = None
    for _ in range(5):
        page = await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            limit=1,
            after=after,
            provider="fireworks_ai",
            llm_router=router,
        )
        seen.extend(batch.id for batch in page["data"])
        if not page["has_more"]:
            break
        after = page["last_id"]

    assert seen == [rows[3].unified_object_id, rows[1].unified_object_id]


@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_reads_only_that_provider_s_rows():
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "fw-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment"},
            },
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "fw"},
            },
        ]
    )
    fireworks_rows = [_managed_batch_row_on(0, "fw-deployment"), _managed_batch_row_on(1, "fw-deployment")]
    openai_rows = [_managed_batch_row_on(index, "fw") for index in range(2, 602)]
    prisma_client = _fake_managed_object_table(fireworks_rows + openai_rows)
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=prisma_client)

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=20,
        provider="fireworks_ai",
        llm_router=router,
    )

    assert [batch.id for batch in page["data"]] == [row.unified_object_id for row in reversed(fireworks_rows)]
    assert page["has_more"] is False
    assert prisma_client.rows_read == len(fireworks_rows)


@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_keeps_batches_from_an_edited_deployment():
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "fw-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment-after-edit"},
            },
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment-after-edit"},
            },
        ]
    )

    def row_before_edit(index, model_name):
        row = _managed_batch_row_on(index, f"{model_name}-before-edit")
        stored = json.loads(row.file_object)
        row.file_object = json.dumps({**stored, "model": model_name})
        return row

    rows = [row_before_edit(0, "fw-model"), row_before_edit(1, "openai-model")]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table(rows))

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=20,
        provider="fireworks_ai",
        llm_router=router,
    )

    assert [batch.id for batch in page["data"]] == [rows[0].unified_object_id]


@pytest.mark.parametrize(
    ("wildcard", "fireworks_model", "batch_model"),
    [
        ("fireworks_ai/*", "fireworks_ai/*", "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"),
        ("fw-routers/*", "fireworks_ai/accounts/fireworks/routers/*", "fw-routers/deepseek-v4p1-flash-us"),
    ],
    ids=["provider wildcard", "aliased wildcard"],
)
@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_lists_a_batch_run_on_a_wildcard_deployment(
    wildcard, fireworks_model, batch_model
):
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {"model_name": wildcard, "litellm_params": {"model": fireworks_model}, "model_info": {"id": "fw-wildcard"}},
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment"},
            },
        ]
    )
    wildcard_row = _managed_batch_row_on(0, batch_model)
    wildcard_row.file_object = json.dumps({**json.loads(wildcard_row.file_object), "model": batch_model})
    rows = [wildcard_row, _managed_batch_row_on(1, "openai-deployment")]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table(rows))

    pages = {
        provider: await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"), limit=20, provider=provider, llm_router=router
        )
        for provider in ("fireworks_ai", "openai")
    }

    assert [batch.id for batch in pages["fireworks_ai"]["data"]] == [wildcard_row.unified_object_id]
    assert [batch.id for batch in pages["openai"]["data"]] == [rows[1].unified_object_id]


@pytest.mark.parametrize(
    "proxy_wide_routes",
    [
        (),
        (
            {
                "model_name": "fw/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "proxy-wide-wildcard"},
            },
        ),
    ],
    ids=["team-only wildcard", "team wildcard over a proxy-wide one"],
)
@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_reads_a_team_wildcard_batch_by_its_team_s_route(proxy_wide_routes):
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "model_name_team-a_fw",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/*"},
                "model_info": {"id": "team-a-wildcard", "team_id": "team-a", "team_public_model_name": "fw/*"},
            },
            *proxy_wide_routes,
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment"},
            },
        ]
    )
    team_row = _managed_batch_row_on(0, "fw/deepseek-v4p1-flash")
    team_row.file_object = json.dumps({**json.loads(team_row.file_object), "model": "fw/deepseek-v4p1-flash"})
    team_row.team_id = "team-a"
    rows = [team_row, _managed_batch_row_on(1, "openai-deployment")]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table(rows))

    pages = {
        provider: await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", team_id="team-a"),
            limit=20,
            provider=provider,
            llm_router=router,
        )
        for provider in ("fireworks_ai", "openai")
    }

    assert [batch.id for batch in pages["fireworks_ai"]["data"]] == [team_row.unified_object_id]
    assert [batch.id for batch in pages["openai"]["data"]] == [rows[1].unified_object_id]


@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_rejects_an_after_cursor_from_another_provider():
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "fw-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment"},
            },
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment"},
            },
        ]
    )
    rows = [_managed_batch_row_on(0, "fw-deployment"), _managed_batch_row_on(1, "openai-deployment")]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table(rows))

    with pytest.raises(HTTPException) as raised:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            limit=20,
            after=rows[1].unified_object_id,
            provider="fireworks_ai",
            llm_router=router,
        )

    assert raised.value.status_code == 400


@pytest.mark.parametrize("provider", ["fireworks_ai", "openai"])
@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_skips_an_edited_batch_whose_model_name_spans_providers(provider):
    from litellm.proxy._types import UserAPIKeyAuth

    router = Router(
        model_list=[
            {
                "model_name": "mixed-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment-after-edit"},
            },
            {
                "model_name": "mixed-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment-after-edit"},
            },
        ]
    )
    row = _managed_batch_row_on(0, "deployment-before-edit")
    row.file_object = json.dumps({**json.loads(row.file_object), "model": "mixed-model"})
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table([row]))

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=20,
        provider=provider,
        llm_router=router,
    )

    assert page["data"] == []


def _provider_route_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "fw-model",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"},
                "model_info": {"id": "fw-deployment"},
            },
            {
                "model_name": "openai-model",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "openai-deployment"},
            },
        ]
    )


@pytest.mark.parametrize(("provider", "listed"), [("openai", True), ("fireworks_ai", False)])
@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_places_a_batch_by_the_model_in_its_encoded_id(provider, listed):
    from litellm.proxy._types import UserAPIKeyAuth

    row = _managed_batch_row(0)
    row.unified_object_id = encode_file_id_with_model("batch_raw000", "openai-model", id_type="batch")
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table([row]))

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=20,
        provider=provider,
        llm_router=_provider_route_router(),
    )

    assert [batch.id for batch in page["data"]] == ([row.unified_object_id] if listed else [])


@pytest.mark.parametrize("provider", ["openai", "fireworks_ai"])
@pytest.mark.asyncio
async def test_list_batches_on_a_provider_route_keeps_a_raw_provider_batch_it_cannot_place(provider):
    from litellm.proxy._types import UserAPIKeyAuth

    row = _managed_batch_row(0)
    row.unified_object_id = "batch_6b35451f0c2a4e8a9d1f3b7c"
    row.file_object = json.dumps({**json.loads(row.file_object), "model": None})
    proxy_managed_files = PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_fake_managed_object_table([row]))

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
        limit=20,
        provider=provider,
        llm_router=_provider_route_router(),
    )

    assert [batch.id for batch in page["data"]] == [row.unified_object_id]


@pytest.mark.asyncio
async def test_list_batches_rejects_unknown_after_cursor():
    """An ``after`` that does not resolve to a batch the caller can see is a
    client error, not an empty page.

    Returning ``[]`` for an unresolvable cursor is indistinguishable from
    "you have reached the end of the list", so a client walking pages with a
    stale or malformed cursor silently sees a truncated batch list instead of
    an error it can act on.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(
        return_value=None
    )
    prisma_client.db.litellm_managedobjecttable.find_many = AsyncMock(return_value=[])

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user"),
            limit=3,
            after="does-not-exist-xyz",
        )

    assert exc_info.value.status_code == 400
    assert "does-not-exist-xyz" in str(exc_info.value.detail)
    prisma_client.db.litellm_managedobjecttable.find_many.assert_not_called()
    prisma_client.db.litellm_managedobjecttable.find_first.assert_called_once_with(
        where={
            "file_purpose": "batch",
            "created_by": "test-user",
            "unified_object_id": "does-not-exist-xyz",
        }
    )


@pytest.mark.asyncio
async def test_list_batches_treats_empty_after_as_no_cursor():
    """``?after=`` means "start from the beginning", as it always has.

    Only a cursor the client actually sent is validated, so an SDK that always
    emits the query parameter does not get a 400 on its first page.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(i) for i in range(2)]
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"), limit=2, after=""
    )

    assert [batch.id for batch in page["data"]] == [
        rows[1].unified_object_id,
        rows[0].unified_object_id,
    ]
    prisma_client.db.litellm_managedobjecttable.find_first.assert_not_called()
    _, call_kwargs = prisma_client.db.litellm_managedobjecttable.find_many.call_args
    assert "cursor" not in call_kwargs


@pytest.mark.asyncio
async def test_list_batches_rejects_after_cursor_owned_by_another_user():
    """The cursor lookup must be scoped to the rows the caller can list.

    A Prisma cursor resolves by unique column regardless of the ``where``
    filter, so an unscoped cursor would let one user anchor their page window
    to another user's batch and learn when it was created.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    other_users_batch = _managed_batch_row(0)

    async def find_first(where):
        if where.get("created_by") != "user-b":
            return None
        return other_users_batch

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(
        side_effect=find_first
    )
    prisma_client.db.litellm_managedobjecttable.find_many = AsyncMock(return_value=[])

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="user-a"),
            limit=3,
            after=other_users_batch.unified_object_id,
        )

    assert exc_info.value.status_code == 400
    prisma_client.db.litellm_managedobjecttable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_list_batches_has_more_false_on_exactly_full_final_page():
    """``has_more`` must mean "another row exists", not "this page is full".

    With a batch count that is an exact multiple of ``limit``, reporting
    ``has_more`` off page fullness makes every client fetch one extra empty
    page before it can stop.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(i) for i in range(4)]
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    pages = await _walk_batch_pages(
        proxy_managed_files, UserAPIKeyAuth(user_id="test-user"), limit=2
    )

    seen = [batch.id for page in pages for batch in page["data"]]
    assert seen == [r.unified_object_id for r in reversed(rows)]
    assert [page["has_more"] for page in pages] == [True, False]
    assert prisma_client.db.litellm_managedobjecttable.find_many.call_count == 2


@pytest.mark.asyncio
async def test_list_batches_unparseable_row_does_not_truncate_pagination():
    """A row that fails to parse must not end pagination early.

    Skipping a corrupt row shortens the page, so deriving ``has_more`` from
    the number of returned batches reports "no more results" while older
    batches are still unread, silently hiding them from the caller.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(i) for i in range(4)]
    rows[2].file_object = "{ not valid json"
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    pages = await _walk_batch_pages(
        proxy_managed_files, UserAPIKeyAuth(user_id="test-user"), limit=2
    )

    seen = [batch.id for page in pages for batch in page["data"]]
    assert seen == [rows[3].unified_object_id, rows[1].unified_object_id, rows[0].unified_object_id]
    assert len(seen) == len(set(seen))


@pytest.mark.asyncio
async def test_list_batches_fills_a_page_past_a_full_page_of_unparseable_rows():
    """A page whose rows all fail to parse must still let the caller advance.

    ``has_more`` came from the raw fetch while ``last_id`` came from the parsed
    survivors, so a full page of corrupt rows answered ``data: []``,
    ``last_id: None``, ``has_more: True``, and a client following ``last_id``
    could not move past them.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(i) for i in range(5)]
    for corrupt_row in rows[2:4]:
        corrupt_row.file_object = "{ not valid json"
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    pages = await _walk_batch_pages(
        proxy_managed_files, UserAPIKeyAuth(user_id="test-user"), limit=1
    )

    assert [[batch.id for batch in page["data"]] for page in pages] == [
        [rows[4].unified_object_id],
        [rows[1].unified_object_id],
        [rows[0].unified_object_id],
    ]
    assert [page["has_more"] for page in pages] == [True, True, False]


_DEEP_BATCH_SCAN_ROW_COUNT = 2000
_DEEP_BATCH_SCAN_QUERY_BUDGET = 10


@pytest.mark.asyncio
async def test_list_batches_bounds_the_queries_a_deep_unparseable_run_costs():
    """A tiny limit behind thousands of corrupt rows must not turn one request into thousands of queries."""
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(0)] + [
        _managed_batch_row(index, file_object="{ not valid json")
        for index in range(1, _DEEP_BATCH_SCAN_ROW_COUNT + 1)
    ]
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"), limit=1
    )

    assert [batch.id for batch in page["data"]] == [rows[0].unified_object_id]
    assert page["has_more"] is False
    assert (
        prisma_client.db.litellm_managedobjecttable.find_many.call_count
        <= _DEEP_BATCH_SCAN_QUERY_BUDGET
    )


@pytest.mark.asyncio
async def test_list_batches_reads_one_chunk_when_the_first_one_fills_the_page():
    """The widened chunk must stay off the common path, where the newest rows already fill the page."""
    from litellm.proxy._types import UserAPIKeyAuth

    rows = [_managed_batch_row(index) for index in range(_DEEP_BATCH_SCAN_ROW_COUNT)]
    prisma_client = _fake_managed_object_table(rows)

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    page = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="test-user"), limit=2
    )

    assert [batch.id for batch in page["data"]] == [
        rows[-1].unified_object_id,
        rows[-2].unified_object_id,
    ]
    assert page["has_more"] is True
    assert prisma_client.db.litellm_managedobjecttable.find_many.call_count == 1


@pytest.mark.asyncio
async def test_return_unified_file_id_includes_expires_at():
    from litellm.types.llms.openai import OpenAIFileObject

    # Create a mock file object with expires_at set
    file_object = OpenAIFileObject(
        id="file-abc123",
        object="file",
        bytes=1234,
        created_at=1234567890,
        filename="test.jsonl",
        purpose="batch",
        status="uploaded",
        expires_at=1234657890,
    )
    file_object._hidden_params = {"model_id": "test-model-id"}

    create_file_request = {
        "file": ("test.jsonl", b"test content", "application/jsonl"),
        "purpose": "batch",
    }

    internal_usage_cache = MagicMock()

    result = await PROXY_LiteLLMManagedFiles.return_unified_file_id(
        file_objects=[file_object],
        create_file_request=create_file_request,
        internal_usage_cache=internal_usage_cache,
        litellm_parent_otel_span=None,
        target_model_names_list=["gpt-5.5"],
    )

    # Verify expires_at is passed through
    assert result.expires_at == 1234657890
    assert result.purpose == "batch"
    assert result.filename == "test.jsonl"
    assert result.bytes == 1234
    assert result.created_at == 1234567890
    assert is_base64_encoded_unified_file_id(result.id)


# ============================================================================
# Permission Tests - Cross-User Batch Access
# ============================================================================
# These tests verify that batches and files created by one user
# cannot be accessed, modified, or cancelled by a different user.
# Reference: https://github.com/BerriAI/litellm/pull/17401/files


@pytest.mark.asyncio
async def test_user_b_cannot_retrieve_user_a_batch():
    """
    Test that User B cannot retrieve a batch created by User A.

    This verifies batch isolation between users at the database/hook level.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    batch_record = MagicMock()
    batch_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = batch_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # User B tries to retrieve User A's batch
    unified_batch_id = (
        "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDpteS1tb2RlbDtsbG1fYmF0Y2hfaWQ6YmF0Y2hfYWJjMTIz"
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b_id", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"batch_id": unified_batch_id},
            call_type="aretrieve_batch",
        )

    # Should raise 403 Permission Denied
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_user_b_cannot_cancel_user_a_batch():
    """
    Test that User B cannot cancel a batch created by User A.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    batch_record = MagicMock()
    batch_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = batch_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # User B tries to cancel User A's batch
    unified_batch_id = (
        "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDpteS1tb2RlbDtsbG1fYmF0Y2hfaWQ6YmF0Y2hfYWJjMTIz"
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b_id", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"batch_id": unified_batch_id},
            call_type="acancel_batch",
        )

    # Should raise 403 Permission Denied
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_user_a_can_retrieve_own_batch():
    """
    Test that User A can successfully retrieve their own batch.

    This is a positive test case to ensure permission checks don't block
    legitimate access.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    batch_record = MagicMock()
    batch_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = batch_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # User A retrieves their own batch
    unified_batch_id = (
        "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDpteS1tb2RlbDtsbG1fYmF0Y2hfaWQ6YmF0Y2hfYWJjMTIz"
    )

    # Should not raise an exception
    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a_id", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"batch_id": unified_batch_id},
        call_type="aretrieve_batch",
    )

    # Should successfully return the decoded batch_id
    assert "batch_id" in result
    assert result["model"] == "my-model"


@pytest.mark.asyncio
async def test_user_b_cannot_retrieve_user_a_file():
    """
    Test that User B cannot retrieve a file created by User A.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    file_record = MagicMock()
    file_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedfiletable.find_first.return_value = file_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )

    # User B tries to retrieve User A's file
    unified_file_id = (
        "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsZmlsZS1hYmMxMjM"
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b_id", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"file_id": unified_file_id},
            call_type="afile_retrieve",
        )

    # Should raise 403 Permission Denied
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_user_b_cannot_download_user_a_file_content():
    """
    Test that User B cannot download file content for User A's file.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    file_record = MagicMock()
    file_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedfiletable.find_first.return_value = file_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )

    # User B tries to download User A's file content
    unified_file_id = (
        "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsZmlsZS1hYmMxMjM"
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b_id", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"file_id": unified_file_id},
            call_type="afile_content",
        )

    # Should raise 403 Permission Denied
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_user_b_cannot_delete_user_a_file():
    """
    Test that User B cannot delete a file created by User A.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    file_record = MagicMock()
    file_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedfiletable.find_first.return_value = file_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )

    # User B tries to delete User A's file
    unified_file_id = (
        "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsZmlsZS1hYmMxMjM"
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b_id", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"file_id": unified_file_id},
            call_type="afile_delete",
        )

    # Should raise 403 Permission Denied
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_user_a_can_retrieve_own_file():
    """
    Test that User A can successfully retrieve their own file.

    Positive test case to ensure permission checks work correctly for the owner.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return User A as the creator
    file_record = MagicMock()
    file_record.created_by = "user_a_id"
    file_record.model_mappings = '{"model-123": "file-abc123"}'
    file_record.file_object = json.dumps(
        {
            "id": "file-abc123",
            "object": "file",
            "bytes": 1234,
            "created_at": 1234567890,
            "filename": "test.jsonl",
            "purpose": "batch",
        }
    )
    prisma_client.db.litellm_managedfiletable.find_first.return_value = file_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )

    # User A retrieves their own file
    unified_file_id = (
        "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9qc29uO3VuaWZpZWRfaWQsZmlsZS1hYmMxMjM"
    )

    # Should not raise an exception
    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a_id", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"file_id": unified_file_id},
        call_type="afile_retrieve",
    )

    # Should successfully return the decoded file_id
    assert "file_id" in result


@pytest.mark.asyncio
async def test_list_batches_only_returns_user_own_batches():
    """
    Test that list_user_batches only returns batches created by the requesting user.

    This ensures users cannot see other users' batches in list operations.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Create batches for User A
    batch_user_a = MagicMock()
    batch_user_a.unified_object_id = "batch-user-a"
    batch_user_a.file_object = json.dumps(
        {
            "id": "batch_a",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1234567890,
            "input_file_id": "file-a",
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
        }
    )

    # Mock database to only return User A's batches
    prisma_client.db.litellm_managedobjecttable.find_many.return_value = [batch_user_a]

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    # User A requests their batches
    result = await proxy_managed_files.list_user_batches(
        user_api_key_dict=UserAPIKeyAuth(user_id="user_a_id"),
        limit=10,
    )

    # Should only return User A's batches
    assert len(result["data"]) == 1
    assert result["data"][0].id == "batch-user-a"

    # Verify the database query filtered by user_id
    prisma_client.db.litellm_managedobjecttable.find_many.assert_called_once_with(
        where={"file_purpose": "batch", "created_by": "user_a_id"},
        take=11,
        order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
    )


@pytest.mark.asyncio
async def test_same_user_different_keys_can_access_batch():
    """
    Test that different API keys for the same user can access the same batch.

    This verifies that permission checks are based on user_id, not API key,
    allowing users to have multiple keys that can all access their resources.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()

    # Mock database to return the user_id as creator
    batch_record = MagicMock()
    batch_record.created_by = "user_a_id"
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = batch_record

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    unified_batch_id = (
        "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDpteS1tb2RlbDtsbG1fYmF0Y2hfaWQ6YmF0Y2hfYWJjMTIz"
    )

    # First API key for User A retrieves the batch
    result1 = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a_id", api_key="key-1", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"batch_id": unified_batch_id},
        call_type="aretrieve_batch",
    )

    assert "batch_id" in result1

    # Second API key for the same User A retrieves the batch
    result2 = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a_id", api_key="key-2", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"batch_id": unified_batch_id},
        call_type="aretrieve_batch",
    )

    assert "batch_id" in result2
    # Both keys should get the same result
    assert result1["batch_id"] == result2["batch_id"]


MODEL_ENCODED_BATCH_ID = encode_file_id_with_model(
    "batch_provider123", "gpt-4o-team-alias", id_type="batch"
)
MODEL_ENCODED_OUTPUT_FILE_ID = encode_file_id_with_model(
    "file-output456", "gpt-4o-team-alias", id_type="file"
)
RAW_PROVIDER_BATCH_ID = "batch_provider123"
RAW_PROVIDER_FILE_ID = "file-output456"


def _owned_record(created_by, team_id):
    record = MagicMock()
    record.created_by = created_by
    record.team_id = team_id
    return record


def _batch_response(batch_id, output_file_id=None, is_create=False, status="completed"):
    from litellm.types.utils import LiteLLMBatch

    batch = LiteLLMBatch(
        id=batch_id,
        completion_window="24h",
        created_at=1700000000,
        endpoint="/v1/chat/completions",
        input_file_id="file-input789",
        object="batch",
        status=status,
        output_file_id=output_file_id,
    )
    if is_create:
        batch._hidden_params[BATCH_CREATE_HIDDEN_PARAM] = True
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["aretrieve_batch", "acancel_batch"])
@pytest.mark.parametrize(
    "batch_id", [MODEL_ENCODED_BATCH_ID, RAW_PROVIDER_BATCH_ID]
)
async def test_team_b_cannot_access_team_a_provider_format_batch(
    call_type, batch_id
):
    """
    Cross-team retrieve/cancel of a model-encoded or raw provider batch id
    must 403 when an ownership row exists for another team.

    Regression test: before this check only unified (litellm_proxy-prefixed)
    batch ids were enforced, so any key could read any model-encoded or raw
    provider batch.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = (
        _owned_record(created_by="user_a", team_id="team_a")
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()
            ),
            cache=MagicMock(),
            data={"batch_id": batch_id},
            call_type=call_type,
        )

    assert exc_info.value.status_code == 403
    prisma_client.db.litellm_managedobjecttable.find_first.assert_awaited_once_with(
        where={"OR": [{"unified_object_id": batch_id}, {"model_object_id": batch_id}]}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_kwargs",
    [
        {"user_id": "user_a", "team_id": "team_a"},
        {"user_id": "teammate_of_a", "team_id": "team_a"},
        {"user_id": "admin_user", "user_role": "proxy_admin"},
    ],
)
async def test_authorized_callers_can_access_provider_format_batch(caller_kwargs):
    """
    The creator, a same-team member, and a proxy admin can all retrieve a
    model-encoded batch owned by team_a. Data must pass through unmodified so
    the endpoint's own routing still applies.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = (
        _owned_record(created_by="user_a", team_id="team_a")
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            parent_otel_span=MagicMock(), **caller_kwargs
        ),
        cache=MagicMock(),
        data={"batch_id": MODEL_ENCODED_BATCH_ID},
        call_type="aretrieve_batch",
    )

    assert result["batch_id"] == MODEL_ENCODED_BATCH_ID
    assert "model" not in result


@pytest.mark.asyncio
async def test_provider_format_batch_without_ownership_row_stays_accessible():
    """
    A provider-format batch id with no ownership row (created before ownership
    tracking, or directly on the provider account) must stay retrievable.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = None
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"batch_id": RAW_PROVIDER_BATCH_ID},
        call_type="aretrieve_batch",
    )

    assert result["batch_id"] == RAW_PROVIDER_BATCH_ID


@pytest.mark.asyncio
async def test_fine_tuning_provider_format_id_not_enforced():
    """
    Provider-format fine-tuning job ids are deliberately out of scope for
    ownership enforcement; only unified fine-tuning ids are checked.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = (
        _owned_record(created_by="user_a", team_id="team_a")
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"fine_tuning_job_id": "ftjob-abc123"},
        call_type="aretrieve_fine_tuning_job",
    )

    assert result["fine_tuning_job_id"] == "ftjob-abc123"
    prisma_client.db.litellm_managedobjecttable.find_first.assert_not_awaited()


def _team_a_output_row() -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id="file-encoded-team-a-output",
        file_object=OpenAIFileObject(
            id="file-encoded-team-a-output",
            object="file",
            bytes=0,
            created_at=1,
            filename="output.jsonl",
            purpose="batch_output",
            status="processed",
        ),
        model_mappings={"gpt-4o-team-alias": RAW_PROVIDER_FILE_ID},
        flat_model_file_ids=[RAW_PROVIDER_FILE_ID],
        created_by="user_a",
        team_id="team_a",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["afile_content", "afile_retrieve", "afile_delete"])
@pytest.mark.parametrize("file_id", [MODEL_ENCODED_OUTPUT_FILE_ID, RAW_PROVIDER_FILE_ID])
async def test_team_b_cannot_access_team_a_provider_format_file(call_type: str, file_id: str):
    proxy_managed_files, _ = _managed_files_with_fake_prisma(_team_a_output_row())

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data={"file_id": file_id},
            call_type=call_type,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_same_team_can_access_provider_format_file():
    proxy_managed_files, _ = _managed_files_with_fake_prisma(_team_a_output_row())

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="teammate_of_a", team_id="team_a", parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data={"file_id": MODEL_ENCODED_OUTPUT_FILE_ID},
        call_type="afile_content",
    )

    assert result["file_id"] == MODEL_ENCODED_OUTPUT_FILE_ID


@pytest.mark.asyncio
async def test_provider_format_file_without_ownership_row_stays_accessible():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_first.return_value = None
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(), prisma_client=prisma_client
    )

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()
        ),
        cache=MagicMock(),
        data={"file_id": RAW_PROVIDER_FILE_ID},
        call_type="afile_content",
    )

    assert result["file_id"] == RAW_PROVIDER_FILE_ID


_DIRECT_S3_MODEL: Final = "bedrock/concrete-model"
_DIRECT_S3_URI: Final = "s3://team-bucket/litellm-bedrock-files/input.jsonl"
_DIRECT_S3_ID: Final = encode_file_id_with_model(_DIRECT_S3_URI, _DIRECT_S3_MODEL)


def _direct_file_ownership_row(file_id: str, mappings: dict[str, str]) -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id=file_id,
        model_mappings=mappings,
        flat_model_file_ids=list(mappings.values()),
        created_by="file-owner",
        team_id="file-team",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("afile_retrieve", "afile_content", "afile_delete"))
@pytest.mark.parametrize("warm_cache", (False, True))
@pytest.mark.parametrize(
    ("provider_id", "stored_bucket"),
    (
        (_DIRECT_S3_URI, "team-bucket"),
        ("s3://output-bucket/team-prefix/litellm-batch-outputs/job/input.jsonl.out", "output-bucket/team-prefix"),
    ),
)
async def test_direct_s3_file_uses_recorded_bucket_without_changing_routing(
    call_type: CallTypesLiteral, warm_cache: bool, provider_id: str, stored_bucket: str
) -> None:
    file_id: Final = encode_file_id_with_model(provider_id, _DIRECT_S3_MODEL)
    row: Final = _direct_file_ownership_row(file_id, {_DIRECT_S3_MODEL: provider_id})
    hook, table = _managed_files_with_fake_prisma(row)
    if warm_cache:
        await hook.internal_usage_cache.async_set_cache(key=file_id, value=row.model_dump())
    original: Final = {
        "file_id": file_id,
        "model": "existing-model-context",
        "aws_access_key_id": "test-access-key",
        "aws_secret_access_key": "test-secret-key",
        "aws_region_name": "test-region",
        "s3_bucket_name": "configured-input",
        "s3_output_bucket_name": "configured-output",
        "s3_endpoint_url": "https://storage.example",
        "metadata": {"keep": "unchanged"},
    }
    data: Final = dict(original)
    result: Final = await hook.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="file-owner", team_id="file-team"),
        cache=DualCache(), data=data, call_type=call_type,
    )
    restored: Final = TypeAdapter(dict[str, object]).validate_python(result)
    assert restored == {**original, "stored_s3_bucket_name": stored_bucket}
    assert data == original
    credentials: Final = {"model": "bedrock/resolved-model", "aws_access_key_id": "current-deployment-key"}
    prepare_data_with_credentials(data=restored, credentials=credentials, file_id=provider_id)
    assert restored == {
        **original, **credentials, "file_id": provider_id, "stored_s3_bucket_name": stored_bucket,
    }
    assert table.rows == {file_id: row}


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("afile_retrieve", "afile_content", "afile_delete"))
@pytest.mark.parametrize(
    ("file_id", "mappings"),
    (
        pytest.param(_DIRECT_S3_ID, None, id="missing-row"),
        pytest.param(_DIRECT_S3_ID, {"other-model": _DIRECT_S3_URI}, id="wrong-model"),
        pytest.param(_DIRECT_S3_ID, {_DIRECT_S3_MODEL: "s3://other-bucket/input.jsonl"}, id="wrong-uri"),
        pytest.param(
            encode_file_id_with_model("file-provider", _DIRECT_S3_MODEL),
            {_DIRECT_S3_MODEL: "file-provider"}, id="non-s3",
        ),
        pytest.param(_DIRECT_S3_URI, {_DIRECT_S3_MODEL: _DIRECT_S3_URI}, id="raw-s3-id"),
    ),
)
async def test_direct_s3_file_without_matching_record_keeps_existing_context(
    call_type: CallTypesLiteral, file_id: str, mappings: dict[str, str] | None
) -> None:
    rows: Final = () if mappings is None else (_direct_file_ownership_row(file_id, mappings),)
    hook, table = _managed_files_with_fake_prisma(*rows)
    original: Final = {"file_id": file_id, "model": "existing-model-context", "s3_bucket_name": "configured-input"}
    data: Final = dict(original)
    result: Final = await hook.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="file-owner", team_id="file-team"),
        cache=DualCache(), data=data, call_type=call_type,
    )
    assert result == original
    assert data == original
    assert table.rows == {row.unified_file_id: row for row in rows}


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("afile_retrieve", "afile_content", "afile_delete"))
async def test_direct_s3_file_rejects_foreign_owner_before_restoring_bucket(call_type: CallTypesLiteral) -> None:
    row: Final = _direct_file_ownership_row(_DIRECT_S3_ID, {_DIRECT_S3_MODEL: _DIRECT_S3_URI})
    hook, table = _managed_files_with_fake_prisma(row)
    await hook.internal_usage_cache.async_set_cache(key=_DIRECT_S3_ID, value=row.model_dump())
    original: Final = {"file_id": _DIRECT_S3_ID, "model": "existing-model-context"}
    data: Final = dict(original)
    with pytest.raises(HTTPException) as rejection:
        await hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="stranger", team_id="other-team"),
            cache=DualCache(), data=data, call_type=call_type,
        )
    assert rejection.value.status_code == 403
    assert data == original
    assert table.rows == {_DIRECT_S3_ID: row}


def _managed_output_file_id(provider_file_id: str) -> str:
    unified: Final = (
        "litellm_proxy:application/json;unified_id,u-1;target_model_names,claude-batch;"
        f"llm_output_file_id,{provider_file_id};llm_output_file_model_id,model-1"
    )
    return base64.urlsafe_b64encode(unified.encode()).decode().rstrip("=")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_file_id,stored_bucket",
    [("s3://team-a-bucket/litellm-batch-outputs/job-1/input.jsonl.out", "team-a-bucket"), ("file-openai-1", None)],
)
async def test_owned_managed_file_content_is_read_from_the_bucket_litellm_recorded(
    provider_file_id: str, stored_bucket: str | None
):
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_first.return_value = _owned_record(
        created_by="user_a", team_id="team_a"
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(MagicMock(), prisma_client=prisma_client)

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data={"file_id": _managed_output_file_id(provider_file_id)},
        call_type="afile_content",
    )

    assert (result["model"], result["file_id"], result.get("stored_s3_bucket_name")) == (
        "model-1",
        provider_file_id,
        stored_bucket,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_id", [MODEL_ENCODED_BATCH_ID, RAW_PROVIDER_BATCH_ID])
async def test_post_call_batch_create_stores_ownership_row(batch_id):
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(async_set_cache=AsyncMock()), prisma_client=prisma_client
    )

    await proxy_managed_files.async_post_call_success_hook(
        data={
            "input_file_id": "file-input789",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()
        ),
        response=_batch_response(batch_id, is_create=True),
    )

    upsert_call = prisma_client.db.litellm_managedobjecttable.upsert.await_args
    assert upsert_call.kwargs["where"] == {"unified_object_id": batch_id}
    create_data = upsert_call.kwargs["data"]["create"]
    assert create_data["created_by"] == "user_a"
    assert create_data["team_id"] == "team_a"
    prisma_client.db.litellm_managedobjecttable.update_many.assert_not_awaited()


_OTHER_API_BASE: Final = "https://other-provider.example.com/v1"
_BATCH_DEPLOYMENT_ID: Final = "batch-deployment-123"
_UNSAVED_BATCH_DB_ERROR: Final = "simulated DB write failure on LiteLLM_ManagedObjectTable"


_ENV_OPENAI_KEY: Final = "env-openai-key-placeholder"
_REQUEST_OPENAI_KEY: Final = "request-openai-key-placeholder"
_STORED_OPENAI_KEY: Final = "stored-openai-key-placeholder"
_TEAM_OPENAI_KEY: Final = "team-openai-key-placeholder"
_TEAM_B_OPENAI_KEY: Final = "team-b-openai-key-placeholder"
_DEPLOYMENT_OPENAI_KEY: Final = "deployment-openai-key-placeholder"
_OTHER_DEPLOYMENT_OPENAI_KEY: Final = "other-deployment-openai-key-placeholder"


def _two_deployment_batch_router():
    from litellm import Router

    return Router(
        model_list=[
            {
                "model_name": "gpt-4o-team-alias",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": _DEPLOYMENT_OPENAI_KEY, "api_base": _OPENAI_API_BASE},
                "model_info": {"id": _BATCH_DEPLOYMENT_ID},
            },
            {
                "model_name": "other-batch-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": _OTHER_DEPLOYMENT_OPENAI_KEY, "api_base": _OTHER_API_BASE},
                "model_info": {"id": "other-deployment-456"},
            },
        ],
    )


def _batch_write_error(message: str = _UNSAVED_BATCH_DB_ERROR) -> Exception:
    from prisma.errors import DataError

    return DataError(data={"user_facing_error": {"message": message}})


def _managed_files_whose_batch_writes_fail(
    db_error: Exception | None = None, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
) -> PROXY_LiteLLMManagedFiles:
    prisma_client: Final = AsyncMock()
    write_error: Final = db_error or _batch_write_error()
    prisma_client.db.litellm_managedobjecttable.upsert.side_effect = write_error
    prisma_client.db.litellm_managedobjecttable.update_many.side_effect = write_error
    return PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=prisma_client, sleep=sleep)


def _created_batch(batch_id: str, hidden_params: Mapping[str, object]) -> "LiteLLMBatch":
    batch: Final = _batch_response(batch_id, is_create=True)
    batch._hidden_params.update(hidden_params)
    return batch


_CANCEL_ERRORS: Final = MappingProxyType(
    {
        409: "Batch state changed while cancelling, please retry",
        400: "Batch cannot be cancelled",
        504: "Gateway timeout",
    }
)


def _cancel_answer(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=(
            {
                "id": RAW_PROVIDER_BATCH_ID,
                "object": "batch",
                "endpoint": "/v1/chat/completions",
                "input_file_id": "file-input789",
                "completion_window": "24h",
                "status": "cancelling",
                "created_at": 1700000000,
            }
            if status_code == 200
            else {"error": {"message": _CANCEL_ERRORS[status_code], "type": "invalid_request_error"}}
        ),
    )


def _provider_batch_cancel_route(
    status_code: int, batch_id: str = RAW_PROVIDER_BATCH_ID, api_base: str = _OPENAI_API_BASE
) -> respx.Route:
    return respx.post(f"{api_base}/batches/{batch_id}/cancel").mock(side_effect=lambda _: _cancel_answer(status_code))


_BATCH_CREATE_REQUEST: Final = MappingProxyType(
    {"input_file_id": "file-input789", "endpoint": "/v1/chat/completions", "completion_window": "24h"}
)


async def _create_batch_through_hook(
    llm_router: object,
    batch_id: str,
    hidden_params: Mapping[str, object],
    request: Mapping[str, object] = _BATCH_CREATE_REQUEST,
    managed_files: PROXY_LiteLLMManagedFiles | None = None,
) -> object:
    import litellm.proxy.proxy_server as proxy_server_module

    with patch.object(proxy_server_module, "llm_router", llm_router):
        return await (managed_files or _managed_files_whose_batch_writes_fail()).async_post_call_success_hook(
            data=dict(request),
            user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a"),
            response=_created_batch(batch_id, hidden_params),
        )


async def _client_error_of_unsaved_batch_create(
    llm_router: object,
    batch_id: str,
    hidden_params: Mapping[str, object],
    request: Mapping[str, object] = _BATCH_CREATE_REQUEST,
    managed_files: PROXY_LiteLLMManagedFiles | None = None,
) -> ProxyException:
    from litellm.proxy.common_utils.openai_error_payload import with_notice_when_the_file_or_batch_create_may_exist
    from litellm.proxy.utils import handle_exception_on_proxy

    with pytest.raises(Exception, match="LiteLLM could not save the batch") as raised:
        await _create_batch_through_hook(llm_router, batch_id, hidden_params, request, managed_files)
    return with_notice_when_the_file_or_batch_create_may_exist(
        handle_exception_on_proxy(raised.value), raised.value, "batch", object(), UserAPIKeyAuth(user_id="user_a")
    )


_NOT_CANCELLED_FOR_A_USER: Final = (
    "LiteLLM could not save the batch and could not cancel it at the provider, so it may still run and bill.\n\n"
    "The provider may already have created this batch, but LiteLLM has no record of it, "
    "so it will not show in your batch list and you cannot cancel it here. "
    "Ask your LiteLLM admin to look for it at the provider before you send it again, "
    "since a second send may run it twice"
)

_MANAGED_INPUT_FILE_BATCH: Final = MappingProxyType(
    {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID}
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("batch_id", "hidden_params"),
    [
        (RAW_PROVIDER_BATCH_ID, {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID}),
        (MODEL_ENCODED_BATCH_ID, {BATCH_CREATE_MODEL_HIDDEN_PARAM: "gpt-4o-team-alias"}),
    ],
    ids=["managed-input-file", "model-encoded-id"],
)
@respx.mock
async def test_post_call_batch_create_cancels_the_provider_batch_when_its_row_cannot_be_saved(
    batch_id: str, hidden_params: Mapping[str, object]
):
    cancel_route: Final = _provider_batch_cancel_route(200)

    client_error: Final = await _client_error_of_unsaved_batch_create(_two_deployment_batch_router(), batch_id, hidden_params)

    assert cancel_route.call_count == 1
    assert (client_error.code, client_error.message, client_error.headers.get("x-should-retry")) == (
        "500",
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
        None,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("cancel_answers", "expected_message"),
    [
        (
            (409, 200),
            "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
        ),
        (
            (504, 200),
            "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
        ),
        ((409, 409), _NOT_CANCELLED_FOR_A_USER),
    ],
    ids=["conflict-then-cancelled", "gateway-timeout-then-cancelled", "conflict-twice"],
)
@respx.mock
async def test_post_call_batch_create_sends_the_cancel_once_more_when_the_provider_answers_a_transient_error(
    cancel_answers: tuple[int, int], expected_message: str
):
    pauses: Final[list[float]] = []  # mutable-ok: records the injected sleep calls
    cancel_route: Final = respx.post(f"{_OPENAI_API_BASE}/batches/{RAW_PROVIDER_BATCH_ID}/cancel").mock(
        side_effect=[_cancel_answer(status) for status in cancel_answers]
    )

    async def _record_pause(seconds: float) -> None:
        pauses.append(seconds)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(),
        RAW_PROVIDER_BATCH_ID,
        _MANAGED_INPUT_FILE_BATCH,
        managed_files=_managed_files_whose_batch_writes_fail(sleep=_record_pause),
    )

    assert (cancel_route.call_count, len(pauses), client_error.message) == (2, 1, expected_message)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_cancels_a_batch_on_the_creating_teams_own_deployment():
    cancel_route: Final = _provider_batch_cancel_route(200, api_base=_OTHER_API_BASE)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _team_openai_router(),
        RAW_PROVIDER_BATCH_ID,
        {"unified_file_id": "managed-input-file", "model_id": "team-a-openai-deployment"},
    )

    assert (cancel_route.call_count, client_error.message) == (
        1,
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_sends_a_failing_provider_cancel_exactly_twice(monkeypatch: pytest.MonkeyPatch):
    async def _no_pause(_: float) -> None:
        return None

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    cancel_route: Final = _provider_batch_cancel_route(504)

    await _client_error_of_unsaved_batch_create(
        None,
        RAW_PROVIDER_BATCH_ID,
        {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai"},
        managed_files=_managed_files_whose_batch_writes_fail(sleep=_no_pause),
    )

    assert cancel_route.call_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_cancels_a_provider_only_batch_with_the_stored_credential_it_named(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm
    from litellm.types.utils import CredentialItem

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    cancel_route: Final = _provider_batch_cancel_route(200)
    stored: Final = CredentialItem(
        credential_name="stored-openai", credential_info={}, credential_values={"api_key": _STORED_OPENAI_KEY}
    )

    with patch.object(litellm, "credential_list", [stored]):
        client_error: Final = await _client_error_of_unsaved_batch_create(
            None,
            RAW_PROVIDER_BATCH_ID,
            {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai"},
            {**_BATCH_CREATE_REQUEST, "litellm_credential_name": "stored-openai"},
        )

    assert client_error.message == (
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
    )
    assert [call.request.headers["authorization"] for call in cancel_route.calls] == [f"Bearer {_STORED_OPENAI_KEY}"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_sends_the_cancel_once_more_after_a_dropped_connection(
    monkeypatch: pytest.MonkeyPatch,
):
    async def _no_pause(_: float) -> None:
        return None

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    cancel_route: Final = respx.post(f"{_OPENAI_API_BASE}/batches/{RAW_PROVIDER_BATCH_ID}/cancel").mock(
        side_effect=[httpx.ConnectError("connection dropped"), _cancel_answer(200)]
    )

    client_error: Final = await _client_error_of_unsaved_batch_create(
        None,
        RAW_PROVIDER_BATCH_ID,
        {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai"},
        managed_files=_managed_files_whose_batch_writes_fail(sleep=_no_pause),
    )

    assert (cancel_route.call_count, client_error.message) == (
        2,
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_does_not_ask_for_a_retry_when_the_batch_finished_before_the_cancel():
    finished: Final = {**_cancel_answer(200).json(), "status": "completed"}
    cancel_route: Final = respx.post(f"{_OPENAI_API_BASE}/batches/{RAW_PROVIDER_BATCH_ID}/cancel").respond(200, json=finished)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(), RAW_PROVIDER_BATCH_ID, _MANAGED_INPUT_FILE_BATCH
    )

    assert cancel_route.call_count == 1
    assert (client_error.message, client_error.headers.get("x-should-retry")) == (_NOT_CANCELLED_FOR_A_USER, "false")


class _RouterWhoseCancelAnswers:
    def __init__(self, *answers: Exception | None) -> None:
        self._answers: Final = iter(answers)
        self.cancel_calls: int = 0

    async def acancel_batch(self, **_: object) -> None:
        self.cancel_calls += 1
        answer: Final = next(self._answers)
        if answer is not None:
            raise answer


def _bedrock_conflict() -> Exception:
    from botocore.exceptions import ClientError

    return ClientError(
        {
            "Error": {"Code": "ConflictException", "Message": "The job is not in a state that can be stopped"},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "StopModelInvocationJob",
    )


@pytest.mark.asyncio
async def test_post_call_batch_create_sends_the_cancel_once_more_when_bedrock_answers_a_conflict():
    async def _no_pause(_: float) -> None:
        return None

    router: Final = _RouterWhoseCancelAnswers(_bedrock_conflict(), None)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        router,
        RAW_PROVIDER_BATCH_ID,
        _MANAGED_INPUT_FILE_BATCH,
        managed_files=_managed_files_whose_batch_writes_fail(sleep=_no_pause),
    )

    assert (router.cancel_calls, client_error.message) == (
        2,
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_cancelled_after_a_dropped_db_connection_does_not_warn_of_a_double_run():
    cancel_route: Final = _provider_batch_cancel_route(200)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(),
        RAW_PROVIDER_BATCH_ID,
        _MANAGED_INPUT_FILE_BATCH,
        managed_files=_managed_files_whose_batch_writes_fail(httpx.ReadTimeout("db connection dropped")),
    )

    assert (cancel_route.call_count, client_error.message, client_error.headers.get("x-should-retry")) == (
        1,
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request.",
        None,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_on_a_read_only_database_recreates_the_db_writer():
    _provider_batch_cancel_route(200)
    managed_files: Final = _managed_files_whose_batch_writes_fail(
        _batch_write_error('PostgresError { code: "25006", message: "cannot execute INSERT in a read-only transaction" }')
    )

    await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(), RAW_PROVIDER_BATCH_ID, _MANAGED_INPUT_FILE_BATCH, managed_files=managed_files
    )
    await asyncio.sleep(0)

    cast(AsyncMock, managed_files.prisma_client.recreate_read_only_writer).assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    "encoded_model",
    ["model-only-the-downstream-proxy-knows", "other-batch-model"],
    ids=["model-unknown-here", "model-of-another-deployment"],
)
@respx.mock
async def test_post_call_batch_create_cancels_an_encoded_provider_batch_id_on_the_deployment_that_created_it(
    encoded_model: str,
):
    provider_batch_id: Final = encode_file_id_with_model(RAW_PROVIDER_BATCH_ID, encoded_model, id_type="batch")
    cancel_route: Final = _provider_batch_cancel_route(200, batch_id=provider_batch_id)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(),
        provider_batch_id,
        {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID},
        )

    assert cancel_route.call_count == 1
    assert cancel_route.calls.last.request.headers["authorization"] == f"Bearer {_DEPLOYMENT_OPENAI_KEY}"
    assert client_error.message == (
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
    )


def _team_openai_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "team-a-openai",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": _TEAM_OPENAI_KEY, "api_base": _OTHER_API_BASE},
                "model_info": {"id": "team-a-openai-deployment", "team_id": "team_a"},
            },
        ],
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("llm_router", "request_credentials", "api_base", "authorization"),
    [
        (None, {"api_key": _REQUEST_OPENAI_KEY, "api_base": _OPENAI_API_BASE}, _OPENAI_API_BASE, f"Bearer {_REQUEST_OPENAI_KEY}"),
        (_team_openai_router(), {}, _OTHER_API_BASE, f"Bearer {_TEAM_OPENAI_KEY}"),
        (None, {"api_base": _OTHER_API_BASE}, _OTHER_API_BASE, f"Bearer {_ENV_OPENAI_KEY}"),
    ],
    ids=["request-credentials", "team-deployment-credentials", "request-api-base-with-env-key"],
)
@respx.mock
async def test_post_call_batch_create_cancels_a_provider_only_batch_with_the_credentials_it_was_created_with(
    llm_router: Router | None,
    request_credentials: Mapping[str, str],
    api_base: str,
    authorization: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    cancel_route: Final = _provider_batch_cancel_route(200, api_base=api_base)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        llm_router,
        RAW_PROVIDER_BATCH_ID,
        {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai"},
        {**_BATCH_CREATE_REQUEST, **request_credentials},
        )

    assert cancel_route.call_count == 1
    assert cancel_route.calls.last.request.headers["authorization"] == authorization
    assert client_error.message == (
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
    )


def _router_with_another_teams_openai_deployment() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "team-b-openai",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": _TEAM_B_OPENAI_KEY, "api_base": _OTHER_API_BASE},
                "model_info": {"id": "team-b-openai-deployment", "team_id": "team_b"},
            },
        ],
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_cancels_a_provider_only_batch_at_its_provider_whatever_model_id_the_request_set():
    provider_cancel: Final = _provider_batch_cancel_route(200)
    deployment_cancel: Final = _provider_batch_cancel_route(200, api_base=_OTHER_API_BASE)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _router_with_another_teams_openai_deployment(),
        RAW_PROVIDER_BATCH_ID,
        {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai", "model_id": "team-b-openai-deployment"},
        {**_BATCH_CREATE_REQUEST, "api_key": _REQUEST_OPENAI_KEY, "api_base": _OPENAI_API_BASE},
        )

    assert (provider_cancel.call_count, deployment_cancel.call_count) == (1, 0)
    assert provider_cancel.calls.last.request.headers["authorization"] == f"Bearer {_REQUEST_OPENAI_KEY}"
    assert client_error.message == (
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("has_router", "hidden_params", "expected_cancel_calls"),
    [
        (True, {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID}, 1),
        (True, {}, 0),
        (True, {BATCH_CREATE_MODEL_HIDDEN_PARAM: "model-not-on-this-proxy"}, 0),
        (False, {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID}, 0),
    ],
    ids=["provider-rejects-cancel", "no-deployment-for-batch", "no-deployment-for-model", "no-router"],
)
@respx.mock
async def test_post_call_batch_create_says_the_batch_may_still_run_when_it_cannot_be_cancelled(
    has_router: bool, hidden_params: Mapping[str, object], expected_cancel_calls: int
):
    cancel_route: Final = _provider_batch_cancel_route(400)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router() if has_router else None, RAW_PROVIDER_BATCH_ID, hidden_params
        )

    assert cancel_route.call_count == expected_cancel_calls
    assert (client_error.code, client_error.message, client_error.headers.get("x-should-retry")) == (
        "500",
        _NOT_CANCELLED_FOR_A_USER,
        "false",
    )


_REQUEST_OPENAI_SETTINGS: Final = MappingProxyType(
    {"organization": "org-request", "extra_headers": {"OpenAI-Project": "proj_request"}}
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize(
    ("batch_id", "hidden_params"),
    [
        (RAW_PROVIDER_BATCH_ID, {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID}),
        (MODEL_ENCODED_BATCH_ID, {BATCH_CREATE_MODEL_HIDDEN_PARAM: "gpt-4o-team-alias"}),
        (RAW_PROVIDER_BATCH_ID, {BATCH_CREATE_PROVIDER_HIDDEN_PARAM: "openai"}),
    ],
    ids=["managed-input-file", "model-encoded-id", "provider-fallback"],
)
@respx.mock
async def test_post_call_batch_create_cancels_in_the_organization_and_project_the_create_used(
    batch_id: str, hidden_params: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    cancel_route: Final = _provider_batch_cancel_route(200)

    client_error: Final = await _client_error_of_unsaved_batch_create(
        _two_deployment_batch_router(), batch_id, hidden_params, {**_BATCH_CREATE_REQUEST, **_REQUEST_OPENAI_SETTINGS}
    )

    cancel_headers: Final = cancel_route.calls.last.request.headers
    assert (cancel_headers["openai-organization"], cancel_headers["openai-project"]) == ("org-request", "proj_request")
    assert client_error.message == (
        "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
    )


class _FailureEventCounter(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_events: int = 0

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failure_events += 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_create_save_failure_logs_no_failed_call_and_alerts_with_the_batch_and_db_error():
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import AlertType
    from litellm.proxy.utils import ProxyLogging

    _provider_batch_cancel_route(400)
    with pytest.raises(Exception, match="LiteLLM could not save the batch") as raised:
        await _create_batch_through_hook(
            _two_deployment_batch_router(),
            RAW_PROVIDER_BATCH_ID,
            {"unified_file_id": "managed-input-file", "model_id": _BATCH_DEPLOYMENT_ID},
        )
    failure_events: Final = _FailureEventCounter()
    logging_obj: Final = Logging(
        model="",
        messages=[],
        stream=False,
        call_type="acreate_batch",
        start_time=datetime.now(),
        litellm_call_id="batch-create-call",
        function_id="batch-create",
        dynamic_async_failure_callbacks=[failure_events],
    )
    logging_obj.update_environment_variables(model="", user="", optional_params={}, litellm_params={"metadata": {}})
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.alert_types = [AlertType.llm_exceptions]
    alerting_handler: Final = AsyncMock()

    with (
        patch.object(proxy_logging, "update_request_status", new=AsyncMock()),
        patch.object(proxy_logging, "alerting_handler", new=alerting_handler),
    ):
        await proxy_logging.post_call_failure_hook(
            request_data={
                **_BATCH_CREATE_REQUEST,
                "litellm_logging_obj": logging_obj,
                "litellm_call_id": "batch-create-call",
            },
            original_exception=raised.value,
            user_api_key_dict=UserAPIKeyAuth(request_route="/v1/batches", api_key=_DEPLOYMENT_OPENAI_KEY),
        )
        await asyncio.sleep(0)

    alert: Final = alerting_handler.call_args.kwargs["message"]
    assert failure_events.failure_events == 0
    assert (RAW_PROVIDER_BATCH_ID in alert, _UNSAVED_BATCH_DB_ERROR in alert) == (True, True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_post_call_batch_retrieve_write_failure_propagates_without_cancelling():
    import litellm.proxy.proxy_server as proxy_server_module
    from prisma.errors import DataError

    cancel_route: Final = _provider_batch_cancel_route(200)
    retrieved_batch: Final = _batch_response(RAW_PROVIDER_BATCH_ID)
    retrieved_batch._hidden_params.update({"unified_batch_id": "managed-batch", "model_id": _BATCH_DEPLOYMENT_ID})

    with (
        patch.object(proxy_server_module, "llm_router", _two_deployment_batch_router()),
        pytest.raises(DataError, match=_UNSAVED_BATCH_DB_ERROR),
    ):
        await _managed_files_whose_batch_writes_fail().async_post_call_success_hook(
            data={"batch_id": "managed-batch"},
            user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a"),
            response=retrieved_batch,
        )

    assert cancel_route.call_count == 0


@pytest.mark.asyncio
async def test_post_call_batch_sync_does_not_claim_ownership():
    """
    Retrieve/cancel of a batch with no ownership row must NOT create one:
    otherwise the first foreign key to touch a legacy batch would become its
    owner and lock out the real creator once enforcement is on.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update_many.return_value = 0
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(async_get_cache=AsyncMock(return_value=None), async_set_cache=AsyncMock()),
        prisma_client=prisma_client,
    )
    prisma_client.db.litellm_managedfiletable.find_first.return_value = None

    await proxy_managed_files.async_post_call_success_hook(
        data={"batch_id": MODEL_ENCODED_BATCH_ID},
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()
        ),
        response=_batch_response(MODEL_ENCODED_BATCH_ID),
    )

    prisma_client.db.litellm_managedobjecttable.upsert.assert_not_awaited()
    prisma_client.db.litellm_managedobjecttable.update_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_post_call_batch_sync_updates_existing_row():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update_many.return_value = 1
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = (
        _owned_record(created_by="user_a", team_id="team_a")
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(MagicMock(async_set_cache=AsyncMock()), prisma_client=prisma_client)

    await proxy_managed_files.async_post_call_success_hook(
        data={"batch_id": MODEL_ENCODED_BATCH_ID},
        user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
        response=_batch_response(MODEL_ENCODED_BATCH_ID),
    )

    update_call = prisma_client.db.litellm_managedobjecttable.update_many.await_args
    assert update_call.kwargs["where"] == {"unified_object_id": MODEL_ENCODED_BATCH_ID}
    assert update_call.kwargs["data"]["status"] == "completed"
    prisma_client.db.litellm_managedobjecttable.upsert.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("billed_by_cost_poller", "reported_status", "stored_statuses"),
    (
        (True, "cancelled", []),
        (True, "expired", []),
        (True, "failed", []),
        (True, "completed", ["completed"]),
        (False, "cancelled", ["cancelled"]),
    ),
    ids=(
        "cancelled_stays_for_the_poller",
        "expired_stays_for_the_poller",
        "failed_stays_for_the_poller",
        "completed_is_stored",
        "cancelled_is_stored_when_the_retrieve_bills_it",
    ),
)
async def test_a_retrieve_never_hides_an_unmanaged_batch_from_the_cost_poller_that_bills_it(
    billed_by_cost_poller: bool, reported_status: str, stored_statuses: list[str]
):
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update_many.return_value = 1
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = _owned_record(
        created_by="user_a", team_id="team_a"
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(MagicMock(async_set_cache=AsyncMock()), prisma_client=prisma_client)

    await proxy_managed_files.async_post_call_success_hook(
        data={
            "batch_id": RAW_PROVIDER_BATCH_ID,
            "litellm_metadata": {UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY: billed_by_cost_poller},
        },
        user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_a", parent_otel_span=MagicMock()),
        response=_batch_response(RAW_PROVIDER_BATCH_ID, status=reported_status),
    )

    row_writes: Final = [
        call.kwargs["data"]
        for call in prisma_client.db.litellm_managedobjecttable.update_many.await_args_list
        if "file_object" in call.kwargs["data"]
    ]
    assert [write["status"] for write in row_writes if "status" in write] == stored_statuses
    assert [json.loads(write["file_object"])["status"] for write in row_writes] == [reported_status]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("poller_owns", "reported_status", "stored_statuses"),
    (
        (True, "cancelled", []),
        (True, "expired", []),
        (True, "failed", []),
        (True, "completed", ["completed"]),
        (False, "cancelled", ["cancelled"]),
    ),
    ids=(
        "managed_cancelled_stays_for_the_poller",
        "managed_expired_stays_for_the_poller",
        "managed_failed_stays_for_the_poller",
        "managed_completed_is_stored",
        "managed_cancelled_is_stored_without_poller",
    ),
)
async def test_a_retrieve_never_hides_a_managed_batch_from_the_cost_poller_that_bills_it(
    poller_owns: bool, reported_status: str, stored_statuses: list[str]
):
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update_many.return_value = 1
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = _owned_record(
        created_by="user_a", team_id="team_a"
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(MagicMock(async_set_cache=AsyncMock()), prisma_client=prisma_client)
    unified_batch_id = proxy_managed_files.get_unified_batch_id(batch_id=RAW_PROVIDER_BATCH_ID, model_id="model-123")
    response = _batch_response(unified_batch_id, status=reported_status)

    await proxy_managed_files.async_post_call_success_hook(
        data={
            "batch_id": unified_batch_id,
            "litellm_metadata": {"batch_ignore_default_logging": True} if poller_owns else {},
        },
        user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_a", parent_otel_span=MagicMock()),
        response=response,
    )

    row_writes: Final = [
        call.kwargs["data"]
        for call in prisma_client.db.litellm_managedobjecttable.update_many.await_args_list
        if "file_object" in call.kwargs["data"]
    ]
    assert [write["status"] for write in row_writes if "status" in write] == stored_statuses
    assert [json.loads(write["file_object"])["status"] for write in row_writes] == [reported_status]


@pytest.mark.asyncio
async def test_post_call_batch_sync_stores_output_file_ownership_from_batch_row():
    """
    When a synced batch reports a provider-format output file id, an
    ownership row for that file must be written with the BATCH row's
    created_by/team_id, not the caller's identity.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update_many.return_value = 1
    prisma_client.db.litellm_managedobjecttable.find_first.return_value = (
        _owned_record(created_by="user_a", team_id="team_a")
    )
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(async_get_cache=AsyncMock(return_value=None), async_set_cache=AsyncMock()),
        prisma_client=prisma_client,
    )
    prisma_client.db.litellm_managedfiletable.find_first.return_value = None

    await proxy_managed_files.async_post_call_success_hook(
        data={"batch_id": MODEL_ENCODED_BATCH_ID},
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin_user",
            user_role="proxy_admin",
            parent_otel_span=MagicMock(),
        ),
        response=_batch_response(
            MODEL_ENCODED_BATCH_ID, output_file_id=MODEL_ENCODED_OUTPUT_FILE_ID
        ),
    )

    file_upsert = prisma_client.db.litellm_managedfiletable.upsert.await_args
    assert file_upsert.kwargs["where"] == {
        "unified_file_id": MODEL_ENCODED_OUTPUT_FILE_ID
    }
    create_data = file_upsert.kwargs["data"]["create"]
    assert create_data["created_by"] == "user_a"
    assert create_data["team_id"] == "team_a"
    assert create_data["flat_model_file_ids"] == ["file-output456"]


@pytest.mark.asyncio
async def test_post_call_batch_create_does_not_store_output_file_ownership():
    from litellm.proxy._types import UserAPIKeyAuth

    prisma_client = AsyncMock()
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        MagicMock(async_set_cache=AsyncMock()), prisma_client=prisma_client
    )

    await proxy_managed_files.async_post_call_success_hook(
        data={
            "input_file_id": "file-input789",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
        user_api_key_dict=UserAPIKeyAuth(
            user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()
        ),
        response=_batch_response(
            MODEL_ENCODED_BATCH_ID,
            output_file_id=MODEL_ENCODED_OUTPUT_FILE_ID,
            is_create=True,
        ),
    )

    prisma_client.db.litellm_managedfiletable.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_file_list_cursors_are_scoped_to_the_caller():
    """A non-owner must not learn other callers' file ids through the page cursors."""
    from openai.pagination import AsyncCursorPage
    from openai.types import FileObject

    from litellm.proxy._types import UserAPIKeyAuth

    owner_file = FileObject(
        id="file-owner-1",
        bytes=100,
        created_at=1,
        filename="owner.jsonl",
        object="file",
        purpose="batch",
        status="processed",
    )
    upstream_page = AsyncCursorPage[FileObject].construct(
        data=[owner_file],
        has_more=True,
        first_id=owner_file.id,
        last_id=owner_file.id,
        object="list",
    )

    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_many.return_value = []
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    response = await proxy_managed_files.async_post_call_success_hook(
        data={},
        user_api_key_dict=UserAPIKeyAuth(
            user_id="other-user", team_id="other-team", parent_otel_span=MagicMock()
        ),
        response=upstream_page,
    )

    assert response.data == []
    assert response.first_id is None
    assert response.last_id is None
    assert response.has_more is False


@pytest.mark.asyncio
async def test_file_list_cursors_follow_the_owner_scoped_page():
    from openai.pagination import AsyncCursorPage
    from openai.types import FileObject

    from litellm.proxy._types import UserAPIKeyAuth

    def _raw_file(file_id: str) -> FileObject:
        return FileObject(
            id=file_id,
            bytes=100,
            created_at=1,
            filename=f"{file_id}.jsonl",
            object="file",
            purpose="batch",
            status="processed",
        )

    upstream_page = AsyncCursorPage[FileObject].construct(
        data=[_raw_file("file-someone-else"), _raw_file("file-mine")],
        has_more=True,
        first_id="file-someone-else",
        last_id="file-mine",
        object="list",
    )

    managed_row = MagicMock()
    managed_row.unified_file_id = "litellm_proxy:mine"
    managed_row.file_object = {
        "id": "file-mine",
        "bytes": 100,
        "created_at": 1,
        "filename": "mine.jsonl",
        "object": "file",
        "purpose": "batch",
        "status": "processed",
    }
    prisma_client = AsyncMock()
    prisma_client.db.litellm_managedfiletable.find_many.return_value = [managed_row]
    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=prisma_client
    )

    response = await proxy_managed_files.async_post_call_success_hook(
        data={},
        user_api_key_dict=UserAPIKeyAuth(
            user_id="mine-user", parent_otel_span=MagicMock()
        ),
        response=upstream_page,
    )

    assert [file_object.id for file_object in response.data] == ["litellm_proxy:mine"]
    assert response.first_id == "litellm_proxy:mine"
    assert response.last_id == "litellm_proxy:mine"
    assert response.has_more is False


@pytest.mark.asyncio
async def test_list_user_batches_provider_filter_rejected_with_400():
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    with pytest.raises(ProxyException) as exc:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="123"),
            provider="openai",
        )

    assert exc.value.code == "400"
    assert exc.value.type == "invalid_request_error"
    assert exc.value.param == "provider"
    assert exc.value.message == "Filtering by 'provider' is not supported when using managed batches."


@pytest.mark.asyncio
async def test_list_user_batches_target_model_names_filter_rejected_with_400():
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    proxy_managed_files = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=MagicMock()
    )

    with pytest.raises(ProxyException) as exc:
        await proxy_managed_files.list_user_batches(
            user_api_key_dict=UserAPIKeyAuth(user_id="123"),
            target_model_names="gpt-4o",
        )

    assert exc.value.code == "400"
    assert exc.value.type == "invalid_request_error"
    assert exc.value.param == "target_model_names"
    assert exc.value.message == "Filtering by 'target_model_names' is not supported when using managed batches."


def _tenant_a_input_file_id() -> str:
    raw: Final = (
        "litellm_proxy:application/octet-stream;unified_id,7d1c4b0e-5a7f-4a43-9a0e-3f8e2a1b6c11;"
        "target_model_names,gpt-4o-mini;llm_output_file_id,file-tenant-a;llm_output_file_model_id,model-a"
    )
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _tenant_a_input_file_row(unified_file_id: str) -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id=unified_file_id,
        file_object=None,
        model_mappings={"model-a": "file-tenant-a"},
        flat_model_file_ids=["file-tenant-a"],
        created_by="user_a",
        team_id="team_a",
    )


_INPUT_FILE_CREATE_CALLS: Final = (
    ("acreate_batch", "input_file_id"),
    ("acreate_fine_tuning_job", "training_file"),
    ("acreate_fine_tuning_job", "validation_file"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "file_field"), _INPUT_FILE_CREATE_CALLS)
async def test_create_from_another_tenants_managed_file_is_denied(call_type: str, file_field: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    unified_file_id: Final = _tenant_a_input_file_id()
    managed_files, _ = _managed_files_with_fake_prisma(_tenant_a_input_file_row(unified_file_id))

    with pytest.raises(HTTPException) as exc_info:
        await managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data={"model": "gpt-4o-mini", "training_file": "file-own-training", file_field: unified_file_id},
            call_type=call_type,
        )

    assert exc_info.value.status_code == 403, f"{call_type}.{file_field} let tenant B use tenant A's file"


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "file_field"), _INPUT_FILE_CREATE_CALLS)
async def test_create_from_managed_file_id_with_no_db_row_is_404(call_type: str, file_field: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    managed_files, _ = _managed_files_with_fake_prisma()

    with pytest.raises(HTTPException) as exc_info:
        await managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data={"model": "gpt-4o-mini", file_field: _tenant_a_input_file_id()},
            call_type=call_type,
        )

    assert exc_info.value.status_code == 404, f"{call_type}.{file_field} dispatched a managed id with no owner row"


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "file_field"), _INPUT_FILE_CREATE_CALLS)
@pytest.mark.parametrize(
    "caller_kwargs",
    [
        {"user_id": "user_a", "team_id": "team_a"},
        {"user_id": "teammate_of_a", "team_id": "team_a"},
        {"user_id": "admin", "team_id": "team_b", "user_role": "proxy_admin"},
    ],
    ids=["owner", "same_team", "proxy_admin"],
)
async def test_create_from_accessible_managed_file_is_allowed(
    call_type: str, file_field: str, caller_kwargs: dict[str, str]
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    unified_file_id: Final = _tenant_a_input_file_id()
    managed_files, _ = _managed_files_with_fake_prisma(_tenant_a_input_file_row(unified_file_id))

    result: Final = await managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(**caller_kwargs, parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data={"model": "gpt-4o-mini", file_field: unified_file_id},
        call_type=call_type,
    )

    assert isinstance(result, dict) and result[file_field] == unified_file_id, result


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "file_field"), _INPUT_FILE_CREATE_CALLS)
async def test_create_from_raw_provider_file_id_skips_managed_ownership_lookup(call_type: str, file_field: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    managed_files, table = _managed_files_with_fake_prisma()

    result: Final = await managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data={"model": "gpt-4o-mini", file_field: "file-raw-provider-id"},
        call_type=call_type,
    )

    assert isinstance(result, dict) and result[file_field] == "file-raw-provider-id", result
    assert not any("unified_file_id" in where for where in table.find_first_calls), table.find_first_calls


def _owned_managed_file(unified_uuid: str, model_mappings: Mapping[str, str]) -> tuple[str, LiteLLM_ManagedFileTable]:
    raw: Final = f"litellm_proxy:application/jsonl;unified_id,{unified_uuid};target_model_names,gpt-4o-mini"
    unified_file_id: Final = base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")
    return unified_file_id, LiteLLM_ManagedFileTable(
        unified_file_id=unified_file_id,
        file_object=None,
        model_mappings=dict(model_mappings),
        flat_model_file_ids=list(model_mappings.values()),
        created_by="user_a",
        team_id="team_a",
    )


async def _provider_kwargs(
    managed_files: PROXY_LiteLLMManagedFiles, call_type: str, request: Mapping[str, str], deployment_id: str
) -> Mapping[str, object]:
    prepared: Final = await managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data=dict(request),
        call_type=call_type,
    )
    assert isinstance(prepared, dict), prepared
    sent: Final = await managed_files.async_pre_call_deployment_hook(
        kwargs={**prepared, "litellm_metadata": {"model_info": {"id": deployment_id}}}, call_type=CallTypes(call_type)
    )
    assert sent is not None
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "file_field"), _INPUT_FILE_CREATE_CALLS)
@pytest.mark.parametrize(("deployment_id", "provider_file_id"), [("model-a", "file-a"), ("model-b", "file-b")])
async def test_create_from_managed_file_sends_the_routed_deployments_provider_file_id(
    call_type: str, file_field: str, deployment_id: str, provider_file_id: str
) -> None:
    unified_file_id, row = _owned_managed_file(
        "0b6f2c1e-9a4d-4c3e-8f71-2d5a6b7c8d90", {"model-a": "file-a", "model-b": "file-b"}
    )
    managed_files, _ = _managed_files_with_fake_prisma(row)

    sent: Final = await _provider_kwargs(
        managed_files, call_type, {"model": "gpt-4o-mini", file_field: unified_file_id}, deployment_id
    )

    assert sent[file_field] == provider_file_id, sent


@pytest.mark.asyncio
async def test_fine_tuning_create_swaps_managed_training_and_validation_files_independently() -> None:
    training_file, training_row = _owned_managed_file("5c1d9e0a-3b7f-4e2a-9c6d-1f8e7a6b5c40", {"model-a": "file-train"})
    validation_file, validation_row = _owned_managed_file(
        "8e2f4a6c-1d3b-4f5e-a7c9-0b2d4f6a8c10", {"model-a": "file-validate"}
    )
    managed_files, _ = _managed_files_with_fake_prisma(training_row, validation_row)

    sent: Final = await _provider_kwargs(
        managed_files,
        "acreate_fine_tuning_job",
        {"model": "gpt-4o-mini", "training_file": training_file, "validation_file": validation_file},
        "model-a",
    )

    assert (sent["training_file"], sent["validation_file"]) == ("file-train", "file-validate"), sent


@pytest.mark.asyncio
async def test_fine_tuning_create_keeps_a_raw_validation_file_next_to_a_managed_training_file() -> None:
    training_file, training_row = _owned_managed_file("5c1d9e0a-3b7f-4e2a-9c6d-1f8e7a6b5c40", {"model-a": "file-train"})
    managed_files, _ = _managed_files_with_fake_prisma(training_row)

    sent: Final = await _provider_kwargs(
        managed_files,
        "acreate_fine_tuning_job",
        {"model": "gpt-4o-mini", "training_file": training_file, "validation_file": "file-raw-validate"},
        "model-a",
    )

    assert (sent["training_file"], sent["validation_file"]) == ("file-train", "file-raw-validate"), sent


_REQUEST_KWARGS: Final = TypeAdapter(dict[str, object])
_DEPLOYMENTS: Final = TypeAdapter(list[dict[str, dict[str, str]]])


async def _routable_deployment_ids(
    managed_files: PROXY_LiteLLMManagedFiles, call_type: str, request: Mapping[str, str]
) -> tuple[str, ...]:
    prepared: Final = _REQUEST_KWARGS.validate_python(
        await managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data=dict(request),
            call_type=call_type,
        )
    )
    routable: Final = _DEPLOYMENTS.validate_python(
        await managed_files.async_filter_deployments(
            model="gpt-4o-mini",
            healthy_deployments=[{"model_info": {"id": model_id}} for model_id in ("model-a", "model-b", "model-c")],
            messages=None,
            request_kwargs=prepared,
        )
    )
    return tuple(deployment["model_info"]["id"] for deployment in routable)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "files", "expected"),
    [
        pytest.param(
            "acreate_fine_tuning_job",
            {"training_file": {"model-a": "f-1", "model-b": "f-2"}, "validation_file": {"model-b": "f-3"}},
            ("model-b",),
            id="fine-tune-routes-to-the-deployment-holding-both-files",
        ),
        pytest.param(
            "acreate_fine_tuning_job",
            {"training_file": {"model-a": "f-1", "model-b": "f-2"}, "validation_file": "file-raw-validate"},
            ("model-a", "model-b"),
            id="fine-tune-raw-validation-file-does-not-narrow",
        ),
        pytest.param(
            "acreate_fine_tuning_job",
            {"training_file": {"model-a": "f-1"}, "validation_file": {"model-b": "f-3"}},
            ("model-a", "model-b", "model-c"),
            id="fine-tune-files-on-disjoint-deployments-keep-every-deployment",
        ),
        pytest.param(
            "acreate_fine_tuning_job",
            {"training_file": {"model-z": "f-5"}},
            ("model-a", "model-b", "model-c"),
            id="fine-tune-file-of-another-model-group-keeps-every-deployment",
        ),
        pytest.param("acreate_batch", {"input_file_id": {"model-c": "f-4"}}, ("model-c",), id="batch-input-file"),
        pytest.param(
            "acreate_batch", {"input_file_id": {"model-z": "f-6"}}, (), id="batch-input-file-of-another-model-group"
        ),
    ],
)
async def test_create_from_managed_files_routes_only_to_deployments_holding_every_file(
    call_type: str, files: Mapping[str, Mapping[str, str] | str], expected: tuple[str, ...]
) -> None:
    owned: Final = {
        field: _owned_managed_file(str(uuid.uuid5(uuid.NAMESPACE_URL, field)), mappings)
        for field, mappings in files.items()
        if not isinstance(mappings, str)
    }
    managed_files, _ = _managed_files_with_fake_prisma(*(row for _, row in owned.values()))
    request: Final = {
        "model": "gpt-4o-mini",
        **{field: owned[field][0] if field in owned else str(mappings) for field, mappings in files.items()},
    }

    assert await _routable_deployment_ids(managed_files, call_type, request) == expected


_MANAGED_READ_SALT_KEY: Final = "managed-read-unit-test-salt-key"


def _proxy_issued_response_id(encrypted: bool) -> str:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
    from litellm.responses.utils import ResponsesAPIRequestUtils
    from litellm.types.llms.openai import ResponsesAPIResponse

    routed_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        "openai", "deployment-1", "resp_provider_job"
    )
    if not encrypted:
        return routed_id
    issuer: Final = ResponsesIDSecurity(
        general_settings_reader=lambda: {}, signing_key_reader=lambda: _MANAGED_READ_SALT_KEY
    )
    return issuer._encrypt_response_id(
        ResponsesAPIResponse(id=routed_id, created_at=1, output=[], status="queued"),
        UserAPIKeyAuth(user_id="alice"),
    ).id


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["aget_responses", "acancel_responses"])
@pytest.mark.parametrize("encrypted", [False, True], ids=["after_id_security", "before_id_security"])
async def test_a_read_of_a_proxy_issued_response_id_is_marked_managed(
    call_type: str, encrypted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cost poll bills a background response the proxy issued, so a client read of that id is
    marked managed and priced at zero, whichever order the ID security hook runs in."""
    from litellm.constants import MANAGED_BACKGROUND_RESPONSE_METADATA_KEY
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setenv("LITELLM_SALT_KEY", _MANAGED_READ_SALT_KEY)
    addressed_id: Final = _proxy_issued_response_id(encrypted)

    result: Final = await PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=MagicMock()).async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="alice"),
        cache=MagicMock(),
        data={"response_id": addressed_id, "litellm_metadata": {"user_api_key_user_id": "alice"}},
        call_type=call_type,
    )

    assert result == {
        "response_id": addressed_id,
        "litellm_metadata": {"user_api_key_user_id": "alice", MANAGED_BACKGROUND_RESPONSE_METADATA_KEY: True},
    }


@pytest.mark.asyncio
async def test_a_read_of_a_raw_provider_response_id_is_not_marked_managed() -> None:
    """A raw provider id names no deployment, so the proxy never stored that response and its read
    keeps pricing normally."""
    from litellm.constants import MANAGED_BACKGROUND_RESPONSE_METADATA_KEY
    from litellm.proxy._types import UserAPIKeyAuth

    result: Final = await PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=MagicMock()).async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="alice"),
        cache=MagicMock(),
        data={"response_id": "resp_raw_provider_job", "metadata": {}},
        call_type="aget_responses",
    )

    assert isinstance(result, dict)
    assert MANAGED_BACKGROUND_RESPONSE_METADATA_KEY not in result["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "create_fields, marked",
    [
        ({"stream": True, "background": True}, True),
        ({"stream": True, "extra_body": {"background": True}}, True),
        ({"stream": False, "background": True}, False),
        ({"stream": True}, False),
    ],
    ids=["streamed_background", "streamed_background_in_extra_body", "not_streamed", "not_background"],
)
async def test_only_a_streamed_background_create_is_marked_for_the_managed_bill(
    create_fields: Mapping[str, object], marked: bool
) -> None:
    """A streamed background create is billed once through its managed row when its stream ends,
    so only that create is marked free, and only in litellm_metadata, which never reaches the
    provider."""
    from litellm.constants import MANAGED_BACKGROUND_RESPONSE_METADATA_KEY
    from litellm.proxy._types import UserAPIKeyAuth

    result: Final = await PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=MagicMock()).async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="alice"),
        cache=MagicMock(),
        data={"model": "gpt-5.6", "input": "hello", "metadata": {"run": "nightly"}, "litellm_metadata": {}, **create_fields},
        call_type="aresponses",
    )

    assert isinstance(result, dict)
    assert (MANAGED_BACKGROUND_RESPONSE_METADATA_KEY in result["litellm_metadata"]) is marked
    assert result["metadata"] == {"run": "nightly"}


_TEAM_DEPLOYMENT_API_BASE: Final = "https://team-openai.example/v1"
_TEAM_DEPLOYMENT: Final = TeamProviderDeployment(
    deployment_id="team-a-openai", public_model_name="openai/*", credentials={}
)


def _team_openai_wildcard_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "model_name_team-a_openai",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "team-openai-key",
                    "api_base": _TEAM_DEPLOYMENT_API_BASE,
                },
                "model_info": {"id": "team-a-openai", "team_id": "team-a", "team_public_model_name": "openai/*"},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_register_provider_file_stores_a_managed_file_its_owner_can_call() -> None:
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    provider_retrieve: Final = respx.get(f"{_TEAM_DEPLOYMENT_API_BASE}/files/file-ingested").respond(
        200,
        json={
            "id": "file-ingested",
            "object": "file",
            "bytes": 12,
            "created_at": 456,
            "filename": "sample.txt",
            "purpose": "assistants",
            "status": "processed",
        },
    )
    owner: Final = UserAPIKeyAuth(user_id="viewer", team_id="team-a")

    managed_file_id: Final = await proxy_managed_files.register_provider_file(
        provider_file_id="file-ingested",
        content_type="text/plain",
        deployment=_TEAM_DEPLOYMENT,
        owner=owner,
        llm_router=_team_openai_wildcard_router(),
    )

    assert managed_file_id is not None
    assert is_base64_encoded_unified_file_id(managed_file_id)
    assert get_format_from_file_id(managed_file_id) == "text/plain"
    assert get_models_from_unified_file_id(convert_b64_uid_to_unified_uid(managed_file_id)) == ["openai/*"]
    assert provider_file_id_from_managed_id(managed_file_id) == "file-ingested"
    assert provider_retrieve.calls.last.request.headers["authorization"] == "Bearer team-openai-key"
    stored: Final = managed_file_table.rows[managed_file_id]
    assert stored.model_mappings == {"team-a-openai": "file-ingested"}
    assert stored.file_object is not None
    assert stored.file_object.id == managed_file_id
    assert stored.file_object.filename == "sample.txt"
    assert await proxy_managed_files.can_user_call_unified_file_id(managed_file_id, owner) is True
    assert (
        await proxy_managed_files.can_user_call_unified_file_id(
            managed_file_id, UserAPIKeyAuth(user_id="outsider", team_id="team-b")
        )
        is False
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_register_provider_file_returns_none_when_the_provider_cannot_find_the_file() -> None:
    proxy_managed_files, managed_file_table = _managed_files_with_fake_prisma()
    respx.get(f"{_TEAM_DEPLOYMENT_API_BASE}/files/file-ingested").respond(
        404, json={"error": {"message": "No such File object: file-ingested", "type": "invalid_request_error"}}
    )

    managed_file_id: Final = await proxy_managed_files.register_provider_file(
        provider_file_id="file-ingested",
        content_type="text/plain",
        deployment=_TEAM_DEPLOYMENT,
        owner=UserAPIKeyAuth(user_id="viewer", team_id="team-a"),
        llm_router=_team_openai_wildcard_router(),
    )

    assert managed_file_id is None
    assert managed_file_table.rows == {}


class _UnwritableManagedFileTable(_InMemoryManagedFileTable):
    async def upsert(
        self,
        where: Mapping[str, object],
        data: Mapping[str, Mapping[str, object]],
    ) -> LiteLLM_ManagedFileTable:
        raise RuntimeError("database unavailable")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_register_provider_file_returns_none_when_the_managed_row_cannot_be_written() -> None:
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(
        DualCache(), prisma_client=_InMemoryManagedFilesPrismaClient(_UnwritableManagedFileTable())
    )
    respx.get(f"{_TEAM_DEPLOYMENT_API_BASE}/files/file-ingested").respond(
        200,
        json={
            "id": "file-ingested",
            "object": "file",
            "bytes": 12,
            "created_at": 456,
            "filename": "sample.txt",
            "purpose": "assistants",
        },
    )

    managed_file_id: Final = await proxy_managed_files.register_provider_file(
        provider_file_id="file-ingested",
        content_type="text/plain",
        deployment=_TEAM_DEPLOYMENT,
        owner=UserAPIKeyAuth(user_id="viewer", team_id="team-a"),
        llm_router=_team_openai_wildcard_router(),
    )

    assert managed_file_id is None


_GEMINI_OUTPUT_SPELLINGS: Final = (
    "files/batch-out1",
    "files%2Fbatch-out1",
    "batch-out1/",
    "https://generativelanguage.googleapis.com/v1beta/files/batch-out1",
    "HTTPS://generativelanguage.googleapis.com/v1beta/files/batch-out1",
    "x://h/files/batch-out1",
    "https://example.invalid/batch-out1",
    "http://example.invalid/batch-out1?alt=media#download",
    "https%3A%2F%2Fexample.invalid%2Fbatch-out1",
    "https://example.invalid/%23/files/batch-out1",
    "https://example.invalid/%3F/files/batch-out1",
    "https://generativelanguage.googleapis.com/%23/files/batch-out1",
    "https://generativelanguage.googleapis.com/%3F/files/batch-out1",
    "https://x%23/batch-out1",
    "https://x%3F/batch-out1",
    "https://x%2Ffiles%2F/batch-out1",
)


def _gemini_batch_output_row() -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id="file-encoded-gemini-output",
        file_object=OpenAIFileObject(
            id="file-encoded-gemini-output",
            object="file",
            bytes=0,
            created_at=1,
            filename="output.jsonl",
            purpose="batch_output",
            status="processed",
        ),
        model_mappings={"model-gemini": "batch-out1"},
        flat_model_file_ids=["batch-out1"],
        created_by="owner",
        team_id="team-owner",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v1beta"])
@pytest.mark.parametrize(
    ("role", "media"),
    [
        ("user", "file"),
        ("user", "image"),
        ("user", "video"),
        ("system", "file"),
        ("system", "image"),
        ("assistant", "video"),
        ("assistant-image-string", "image"),
        ("assistant", "file"),
        ("assistant", "image"),
        ("assistant-images", "image"),
        ("tool", "file"),
        ("tool", "image"),
        ("responses-tool", "file"),
        ("responses-tool", "image"),
    ],
)
@pytest.mark.parametrize("has_access", [True, False], ids=["owner", "different-key"])
async def test_chat_file_references_use_managed_file_access(
    version: str, role: str, media: str, has_access: bool
) -> None:
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    caller: Final = (
        UserAPIKeyAuth(user_id="owner", team_id="team-owner")
        if has_access
        else UserAPIKeyAuth(user_id="other", team_id="team-other")
    )
    uri: Final = f"https://generativelanguage.googleapis.com/{version}/files/batch-out1"
    file: Final = {"file_id": uri, "format": "application/pdf"}
    image_url: Final = {"url": uri, "format": "image/png"}
    model: Final = "gemini/gemini-4-argon"
    call_type: Final = "aresponses" if role == "responses-tool" else "acompletion"
    if role == "responses-tool":
        output_part: Final = (
            {"type": "input_file", **file} if media == "file" else {"type": "input_image", "image_url": image_url}
        )
        request: Final[dict[str, object]] = {
            "model": model,
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": [output_part]}],
        }
    elif role == "assistant-image-string":
        request = {"model": model, "messages": [{"role": "assistant", "images": [{"image_url": uri}]}]}
    elif role == "assistant-images":
        request = {"model": model, "messages": [{"role": "assistant", "images": [{"image_url": image_url}]}]}
    else:
        part: Final = (
            {"type": "file", "file": file}
            if media == "file"
            else {"type": "video_url", "video_url": {"url": uri, "format": "video/mp4"}}
            if media == "video"
            else {"type": "image_url", "image_url": image_url}
        )
        request = {"model": model, "messages": [{"role": role, "content": [part]}]}
    if has_access:
        result: Final = await managed_files.async_pre_call_hook(caller, DualCache(), request, call_type)
        assert result == request
    else:
        with pytest.raises(HTTPException) as denied:
            await managed_files.async_pre_call_hook(caller, DualCache(), request, call_type)
        assert denied.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "message-content"])
async def test_responses_input_checks_managed_file_access(nested: bool) -> None:
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    caller: Final = UserAPIKeyAuth(user_id="other", team_id="team-other")
    file: Final = {"type": "input_file", "file_id": "https://generativelanguage.googleapis.com/v1/files/batch-out1"}
    item: Final = {"role": "user", "content": [file]} if nested else file
    request: Final = {"model": "gemini/gemini-4-argon", "input": [item]}

    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(caller, DualCache(), request, "aresponses")

    assert denied.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("part_type", ["input_file", "input_video_reference", "input_image"])
async def test_responses_content_part_with_another_users_managed_file_is_denied(part_type: str) -> None:
    unified_file_id: Final = (
        base64.urlsafe_b64encode(
            b"litellm_proxy:video/mp4;unified_id,owned-by-user-a;target_model_names,gpt-6.3-astra"
            b";llm_output_file_id,file-provider;llm_output_file_model_id,model-123"
        )
        .decode()
        .rstrip("=")
    )
    row: Final = _team_a_output_row().model_copy(update={"unified_file_id": unified_file_id, "created_by": "user-a"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    request: Final = {
        "model": "gpt-6.3-astra",
        "input": [{"role": "user", "content": [{"type": part_type, "file_id": unified_file_id}]}],
    }

    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(UserAPIKeyAuth(user_id="user-b"), DualCache(), request, "aresponses")

    assert denied.value.status_code == 403


def _audio_file_owned_by_user_a() -> LiteLLM_ManagedFileTable:
    unified_file_id: Final = (
        base64.urlsafe_b64encode(
            b"litellm_proxy:audio/wav;unified_id,owned-by-user-a;target_model_names,gpt-6.3-astra"
            b";llm_output_file_id,file-provider;llm_output_file_model_id,model-123"
        )
        .decode()
        .rstrip("=")
    )
    return _team_a_output_row().model_copy(
        update={
            "unified_file_id": unified_file_id,
            "created_by": "user-a",
            "model_mappings": {"model-123": "file-provider"},
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("output_item_type", ["function_call_output", "custom_tool_call_output"])
async def test_responses_tool_output_part_with_another_users_managed_file_is_denied(output_item_type: str) -> None:
    row: Final = _audio_file_owned_by_user_a()
    managed_files, _ = _managed_files_with_fake_prisma(row)
    request: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": output_item_type,
                "call_id": "call_1",
                "output": [{"type": "input_audio", "file_id": row.unified_file_id}],
            }
        ],
    }

    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(UserAPIKeyAuth(user_id="user-b"), DualCache(), request, "aresponses")

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_responses_computer_call_screenshot_with_another_users_managed_file_is_denied() -> None:
    row: Final = _audio_file_owned_by_user_a()
    managed_files, _ = _managed_files_with_fake_prisma(row)
    request: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "file_id": row.unified_file_id},
            }
        ],
    }

    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(UserAPIKeyAuth(user_id="user-b"), DualCache(), request, "aresponses")

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_responses_computer_call_screenshot_with_the_callers_managed_file_gets_its_model_mapping() -> None:
    row: Final = _audio_file_owned_by_user_a()
    managed_files, _ = _managed_files_with_fake_prisma(row)
    request: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "file_id": row.unified_file_id},
            }
        ],
    }

    result: Final = await managed_files.async_pre_call_hook(
        UserAPIKeyAuth(user_id="user-a"), DualCache(), request, "aresponses"
    )

    assert isinstance(result, dict), result
    assert result["model_file_id_mapping"] == {row.unified_file_id: {"model-123": "file-provider"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("output_item_type", ["function_call_output", "custom_tool_call_output"])
async def test_responses_tool_output_part_with_the_callers_managed_file_gets_its_model_mapping(
    output_item_type: str,
) -> None:
    row: Final = _audio_file_owned_by_user_a()
    managed_files, _ = _managed_files_with_fake_prisma(row)
    request: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": output_item_type,
                "call_id": "call_1",
                "output": [{"type": "input_audio", "file_id": row.unified_file_id}],
            }
        ],
    }

    result: Final = await managed_files.async_pre_call_hook(
        UserAPIKeyAuth(user_id="user-a"), DualCache(), request, "aresponses"
    )

    assert isinstance(result, dict), result
    assert result["model_file_id_mapping"] == {row.unified_file_id: {"model-123": "file-provider"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v1beta"])
@pytest.mark.parametrize(("media_type", "field"), [("input_image", "image_url"), ("input_file", "file_url")])
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "message-content"])
async def test_responses_media_urls_check_file_ownership(
    version: str, media_type: str, field: str, nested: bool
) -> None:
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    owner: Final = UserAPIKeyAuth(user_id="owner", team_id="team-owner")
    other: Final = UserAPIKeyAuth(user_id="other", team_id="team-other")
    uri: Final = f"https://generativelanguage.googleapis.com/{version}/files/batch-out1"
    media: Final = {"type": media_type, field: uri}
    item: Final = {"role": "user", "content": [media]} if nested else media
    request: Final = {"model": "gemini/gemini-4-argon", "input": [item]}

    result: Final = await managed_files.async_pre_call_hook(owner, DualCache(), request, "aresponses")

    assert isinstance(result, dict) and result["input"] == request["input"]
    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(other, DualCache(), request, "aresponses")
    assert denied.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", _GEMINI_OUTPUT_SPELLINGS)
async def test_enforce_provider_file_access_denies_every_spelling_of_another_keys_output_file(spelling: str):
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    stranger: Final = UserAPIKeyAuth(user_id="stranger", team_id="team-stranger")

    with pytest.raises(HTTPException) as denied:
        await managed_files.enforce_provider_file_access(spelling, stranger)

    assert denied.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", (*_GEMINI_OUTPUT_SPELLINGS, "batch-out1"))
async def test_enforce_provider_file_access_lets_the_owner_read_any_spelling(spelling: str):
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())

    owner: Final = UserAPIKeyAuth(user_id="owner", team_id="team-owner")
    teammate: Final = UserAPIKeyAuth(user_id="teammate", team_id="team-owner")

    assert await managed_files.enforce_provider_file_access(spelling, owner) is None
    assert await managed_files.enforce_provider_file_access(spelling, teammate) is None


@pytest.mark.asyncio
async def test_enforce_provider_file_access_checks_every_matching_provider_file_row():
    row_for_a: Final = _gemini_batch_output_row().model_copy(
        update={
            "unified_file_id": "file-encoded-gemini-a",
            "model_mappings": {"model-gemini": "A"},
            "flat_model_file_ids": ["A"],
            "created_by": "owner-a",
            "team_id": "team-a",
        }
    )
    row_for_v: Final = _gemini_batch_output_row().model_copy(
        update={
            "unified_file_id": "file-encoded-gemini-v",
            "model_mappings": {"model-gemini": "V"},
            "flat_model_file_ids": ["V"],
            "created_by": "owner-v",
            "team_id": "team-v",
        }
    )
    managed_files, _ = _managed_files_with_fake_prisma(row_for_a, row_for_v)
    owner_of_a: Final = UserAPIKeyAuth(user_id="owner-a", team_id="team-a")

    with pytest.raises(HTTPException) as denied:
        await managed_files.enforce_provider_file_access(
            "https://x%2Ffiles%2FA%23/V", owner_of_a
        )

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_enforce_provider_file_access_allows_multiple_rows_the_caller_owns():
    row_for_v: Final = _gemini_batch_output_row()
    row_for_a: Final = row_for_v.model_copy(
        update={
            "unified_file_id": "file-encoded-gemini-a",
            "model_mappings": {"model-gemini": "A"},
            "flat_model_file_ids": ["A"],
        }
    )
    managed_files, _ = _managed_files_with_fake_prisma(row_for_a, row_for_v)
    owner: Final = UserAPIKeyAuth(user_id="owner", team_id="team-owner")

    assert await managed_files.enforce_provider_file_access(
        "https://x%2Ffiles%2FA%23/batch-out1", owner
    ) is None


@pytest.mark.asyncio
async def test_enforce_provider_file_access_still_passes_a_file_nobody_registered():
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())

    stranger: Final = UserAPIKeyAuth(user_id="stranger")

    assert await managed_files.enforce_provider_file_access("files/batch-other", stranger) is None


@pytest.mark.asyncio
async def test_provider_file_ids_denied_to_names_only_the_spellings_of_another_keys_file():
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    stranger: Final = UserAPIKeyAuth(user_id="stranger", team_id="team-stranger")
    asked: Final = (*_GEMINI_OUTPUT_SPELLINGS, "files/batch-other", "files/nobody-registered")

    assert await managed_files.provider_file_ids_denied_to(asked, stranger) == _GEMINI_OUTPUT_SPELLINGS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        UserAPIKeyAuth(user_id="owner", team_id="team-owner"),
        UserAPIKeyAuth(user_id="teammate", team_id="team-owner"),
        UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    ],
    ids=["owner", "teammate", "admin"],
)
async def test_provider_file_ids_denied_to_denies_nothing_to_a_caller_who_may_read_the_file(caller: UserAPIKeyAuth):
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())

    assert await managed_files.provider_file_ids_denied_to(_GEMINI_OUTPUT_SPELLINGS, caller) == ()


@pytest.mark.asyncio
async def test_provider_file_ids_denied_to_finds_another_keys_file_past_the_first_lookup_chunk():
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    stranger: Final = UserAPIKeyAuth(user_id="stranger", team_id="team-stranger")
    asked: Final = (*(f"files/filler-{n}" for n in range(2_000)), "files/zz-last/../batch-out1", "files/batch-out1")

    assert await managed_files.provider_file_ids_denied_to(asked, stranger) == ("files/batch-out1",)


_GEMINI_UPLOAD_URI: Final = "https://generativelanguage.googleapis.com/v1beta/files/upload-1"


def _gemini_upload_row_stored_as_its_uri() -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id="file-encoded-gemini-upload",
        file_object=OpenAIFileObject(
            id="file-encoded-gemini-upload",
            object="file",
            bytes=12,
            created_at=1,
            filename="input.jsonl",
            purpose="batch",
            status="processed",
        ),
        model_mappings={"model-gemini": _GEMINI_UPLOAD_URI},
        flat_model_file_ids=[_GEMINI_UPLOAD_URI],
        created_by="owner",
        team_id="team-owner",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spelling", ("upload-1", "files/upload-1", "files%2Fupload-1", "upload-1/", _GEMINI_UPLOAD_URI)
)
async def test_enforce_provider_file_access_denies_a_stranger_a_row_stored_as_the_gemini_uri(spelling: str):
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_upload_row_stored_as_its_uri())
    stranger: Final = UserAPIKeyAuth(user_id="stranger", team_id="team-stranger")

    with pytest.raises(HTTPException) as denied:
        await managed_files.enforce_provider_file_access(spelling, stranger)

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_enforce_provider_file_access_denies_a_stranger_the_model_encoded_wrapper_of_another_keys_file():
    managed_files, _ = _managed_files_with_fake_prisma(_gemini_batch_output_row())
    wrapped: Final = encode_file_id_with_model(file_id="batch-out1", model="model-gemini")
    stranger: Final = UserAPIKeyAuth(user_id="stranger", team_id="team-stranger")

    with pytest.raises(HTTPException) as denied:
        await managed_files.enforce_provider_file_access(wrapped, stranger)

    assert denied.value.status_code == 403


_AZURE_UPLOAD_URL_NAMED_LIKE_ANOTHER_ID: Final = "https://acct.blob.core.windows.net/uploads/0c4e.files%2Ffile-victim"


def _managed_file_row(unified_file_id: str, provider_file_id: str, owner: str) -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id=unified_file_id,
        file_object=OpenAIFileObject(
            id=unified_file_id,
            object="file",
            bytes=12,
            created_at=1,
            filename="input.jsonl",
            purpose="batch",
            status="processed",
        ),
        model_mappings={"model-a": provider_file_id},
        flat_model_file_ids=[provider_file_id],
        created_by=owner,
        team_id=f"team-{owner}",
    )


@pytest.mark.asyncio
async def test_enforce_provider_file_access_ignores_an_upload_named_to_collide_with_another_keys_id():
    managed_files, _ = _managed_files_with_fake_prisma(
        _managed_file_row("file-attacker-upload", _AZURE_UPLOAD_URL_NAMED_LIKE_ANOTHER_ID, "attacker"),
        _managed_file_row("file-victim-upload", "file-victim", "victim"),
    )
    attacker: Final = UserAPIKeyAuth(user_id="attacker", team_id="team-attacker")
    victim: Final = UserAPIKeyAuth(user_id="victim", team_id="team-victim")

    with pytest.raises(HTTPException) as denied:
        await managed_files.enforce_provider_file_access("file-victim", attacker)

    assert denied.value.status_code == 403
    assert await managed_files.enforce_provider_file_access("file-victim", victim) is None


@pytest.mark.asyncio
async def test_batch_create_from_another_keys_provider_file_id_is_denied():
    managed_files, _ = _managed_files_with_fake_prisma(_managed_file_row("file-victim", "file-victim", "victim"))
    attacker: Final = UserAPIKeyAuth(user_id="attacker", team_id="team-attacker", parent_otel_span=MagicMock())

    with pytest.raises(HTTPException) as denied:
        await managed_files.async_pre_call_hook(
            attacker, DualCache(), {"input_file_id": "file-victim", "endpoint": "/v1/chat/completions"}, "acreate_batch"
        )

    assert denied.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "input_file_id"),
    [
        pytest.param("victim", "file-victim", id="owner"),
        pytest.param("attacker", "file-nobody-registered", id="file-with-no-ownership-row"),
    ],
)
async def test_batch_create_from_a_provider_file_id_the_caller_may_use_is_allowed(caller: str, input_file_id: str):
    managed_files, _ = _managed_files_with_fake_prisma(_managed_file_row("file-victim", "file-victim", "victim"))
    user: Final = UserAPIKeyAuth(user_id=caller, team_id=f"team-{caller}", parent_otel_span=MagicMock())
    request: Final = {"input_file_id": input_file_id, "endpoint": "/v1/chat/completions"}

    result: Final = await managed_files.async_pre_call_hook(user, DualCache(), request, "acreate_batch")

    assert isinstance(result, dict) and result["input_file_id"] == input_file_id


@pytest.mark.asyncio
async def test_store_unified_file_id_indexes_the_canonical_provider_file_id():
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_managedfiletable.upsert = AsyncMock(return_value=MagicMock())
    proxy_managed_files: Final = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=MagicMock(), prisma_client=prisma_client
    )

    await proxy_managed_files.store_unified_file_id(
        file_id="file-encoded-gemini-upload",
        file_object=None,
        litellm_parent_otel_span=None,
        model_mappings={"model-gemini": _GEMINI_UPLOAD_URI},
        user_api_key_dict=UserAPIKeyAuth(user_id="owner", team_id="team-owner"),
    )

    written: Final = prisma_client.db.litellm_managedfiletable.upsert.call_args.kwargs["data"]
    assert written["create"]["flat_model_file_ids"] == ["upload-1"]
    assert written["update"]["flat_model_file_ids"] == ["upload-1"]
    assert json.loads(written["create"]["model_mappings"]) == {"model-gemini": _GEMINI_UPLOAD_URI}


@pytest.mark.asyncio
async def test_get_unified_file_ids_for_provider_file_ids_maps_every_spelling_onto_the_canonical_row():
    canonical_row: Final = _gemini_upload_row_stored_as_its_uri().model_copy(
        update={"flat_model_file_ids": ["upload-1"]}
    )
    managed_files, _ = _managed_files_with_fake_prisma(canonical_row)
    owner: Final = UserAPIKeyAuth(user_id="owner", team_id="team-owner")

    mapping: Final = await managed_files.get_unified_file_ids_for_provider_file_ids(
        [_GEMINI_UPLOAD_URI, "files/upload-1", "upload-1", "upload-other"], owner
    )

    assert dict(mapping) == {
        _GEMINI_UPLOAD_URI: "file-encoded-gemini-upload",
        "files/upload-1": "file-encoded-gemini-upload",
        "upload-1": "file-encoded-gemini-upload",
    }


_TEAM_A_IMAGE_FILE_ID: Final = base64.urlsafe_b64encode(
    b"litellm_proxy:image/png;unified_id,7d6e3c2a-image-edit;target_model_names,gpt-image-1"
).decode()


def _team_a_image_row() -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id=_TEAM_A_IMAGE_FILE_ID,
        file_object=OpenAIFileObject(
            id=_TEAM_A_IMAGE_FILE_ID,
            object="file",
            bytes=0,
            created_at=1,
            filename="tree.png",
            purpose="vision",
            status="processed",
        ),
        model_mappings={"gpt-image-1": "file-team-a-tree"},
        flat_model_file_ids=["file-team-a-tree"],
        created_by="user_a",
        team_id="team_a",
    )


def _deeply_nested(value: object, depth: int) -> object:
    return functools.reduce(lambda inner, _: {"images": [inner]}, range(depth), value)


_IMAGE_EDIT_BODIES_REFERENCING_TEAM_A_FILE: Final = {
    "images": {"images": [{"image_url": "https://images.example/hat.png"}, {"file_id": _TEAM_A_IMAGE_FILE_ID}]},
    "mask": {"images": [{"image_url": "https://images.example/hat.png"}], "mask": {"file_id": _TEAM_A_IMAGE_FILE_ID}},
    "extra_body": {"extra_body": {"images": [{"file_id": _TEAM_A_IMAGE_FILE_ID}]}},
    "deeply_nested": {"extra_body": _deeply_nested({"file_id": _TEAM_A_IMAGE_FILE_ID}, 3000)},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["aimage_edit", "image_edit"])
@pytest.mark.parametrize(
    "body", _IMAGE_EDIT_BODIES_REFERENCING_TEAM_A_FILE.values(), ids=_IMAGE_EDIT_BODIES_REFERENCING_TEAM_A_FILE.keys()
)
async def test_team_b_cannot_edit_an_image_from_team_a_managed_file(call_type: str, body: Mapping[str, object]):
    proxy_managed_files, _ = _managed_files_with_fake_prisma(_team_a_image_row())

    with pytest.raises(HTTPException) as exc_info:
        await proxy_managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data={"model": "gpt-image-1", "prompt": "add a hat", **body},
            call_type=call_type,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", _IMAGE_EDIT_BODIES_REFERENCING_TEAM_A_FILE.values(), ids=_IMAGE_EDIT_BODIES_REFERENCING_TEAM_A_FILE.keys()
)
async def test_same_team_can_edit_an_image_from_its_managed_file(body: Mapping[str, object]):
    proxy_managed_files, _ = _managed_files_with_fake_prisma(_team_a_image_row())
    data: Final = {"model": "gpt-image-1", "prompt": "add a hat", **body}

    result = await proxy_managed_files.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="teammate_of_a", team_id="team_a", parent_otel_span=MagicMock()),
        cache=MagicMock(),
        data=data,
        call_type="aimage_edit",
    )

    assert data == {"model": "gpt-image-1", "prompt": "add a hat", **body}
    assert result == {**data, "model_file_id_mapping": {_TEAM_A_IMAGE_FILE_ID: {"gpt-image-1": "file-team-a-tree"}}}


_TREE_IMAGE_UUID: Final = "3f9a1c2e-7b4d-4e6f-9a8b-1c2d3e4f5a60"


async def _image_edit_sent_to_deployment(
    managed_files: PROXY_LiteLLMManagedFiles,
    user_api_key_dict: UserAPIKeyAuth,
    body: Mapping[str, object],
    deployment_id: str,
) -> Mapping[str, object]:
    prepared: Final = _REQUEST_KWARGS.validate_python(
        await managed_files.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=MagicMock(),
            data={"model": "gpt-image-1", "prompt": "add a hat", **body},
            call_type="aimage_edit",
        )
    )
    sent: Final = await managed_files.async_pre_call_deployment_hook(
        kwargs={**prepared, "model_info": {"id": deployment_id}}, call_type=CallTypes.aimage_edit
    )
    assert sent is not None
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment_id", "provider_file_id"), [("model-a", "file-a"), ("model-b", "file-b")])
async def test_image_edit_sends_the_routed_deployments_provider_file_id_wherever_the_caller_names_the_file(
    deployment_id: str, provider_file_id: str
) -> None:
    unified_file_id, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a", "model-b": "file-b"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    owner: Final = UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock())
    body: Final = {
        "images": [
            {"file_id": unified_file_id},
            {"file_id": "file-raw-provider-id"},
            {"image_url": "https://images.example/hat.png"},
        ],
        "mask": {"file_id": unified_file_id},
        "extra_body": {"markup": {"file_id": unified_file_id}},
    }

    sent: Final = await _image_edit_sent_to_deployment(managed_files, owner, body, deployment_id)

    assert (sent["images"], sent["mask"], sent["extra_body"]) == (
        [
            {"file_id": provider_file_id},
            {"file_id": "file-raw-provider-id"},
            {"image_url": "https://images.example/hat.png"},
        ],
        {"file_id": provider_file_id},
        {"markup": {"file_id": provider_file_id}},
    ), sent


@pytest.mark.asyncio
async def test_image_edit_file_id_swap_leaves_the_callers_request_untouched_for_the_next_deployment() -> None:
    unified_file_id, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a", "model-b": "file-b"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    images: Final = [{"file_id": unified_file_id}]
    prepared: Final = _REQUEST_KWARGS.validate_python(
        await managed_files.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock()),
            cache=MagicMock(),
            data={"model": "gpt-image-1", "prompt": "add a hat", "images": images},
            call_type="aimage_edit",
        )
    )

    first: Final = await managed_files.async_pre_call_deployment_hook(
        kwargs={**prepared, "model_info": {"id": "model-a"}}, call_type=CallTypes.aimage_edit
    )
    retried: Final = await managed_files.async_pre_call_deployment_hook(
        kwargs={**prepared, "model_info": {"id": "model-b"}}, call_type=CallTypes.aimage_edit
    )

    assert first is not None and retried is not None
    assert (first["images"], retried["images"], images) == (
        [{"file_id": "file-a"}],
        [{"file_id": "file-b"}],
        [{"file_id": unified_file_id}],
    )


@pytest.mark.asyncio
async def test_image_edit_swaps_a_file_id_nested_deeper_than_the_recursion_limit() -> None:
    unified_file_id, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    owner: Final = UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock())
    depth: Final = 3000
    nested: Final = functools.reduce(lambda inner, _: {"images": [inner]}, range(depth), {"file_id": unified_file_id})

    sent: Final = await _image_edit_sent_to_deployment(managed_files, owner, {"extra_body": nested}, "model-a")

    innermost: Final = functools.reduce(lambda node, _: node["images"][0], range(depth), sent["extra_body"])
    assert innermost == {"file_id": "file-a"}


@pytest.mark.asyncio
async def test_team_b_cannot_edit_an_image_from_team_a_managed_file_by_its_litellm_file_id() -> None:
    unified_file_id, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    other_team: Final = UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock())

    with pytest.raises(HTTPException) as exc_info:
        await _image_edit_sent_to_deployment(
            managed_files, other_team, {"mask": {"file_id": unified_file_id}}, "model-a"
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"images": [{"file_id": "file-a"}]},
        {"mask": {"file_id": "file-a"}},
        {"extra_body": {"markup": {"file_id": "file-a"}}},
    ],
    ids=["images", "mask", "extra_body"],
)
async def test_team_b_cannot_edit_an_image_from_team_a_managed_file_by_its_openai_file_id(
    body: Mapping[str, object],
) -> None:
    _, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    other_team: Final = UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock())

    with pytest.raises(HTTPException) as exc_info:
        await _image_edit_sent_to_deployment(managed_files, other_team, body, "model-a")

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_image_edit_swaps_every_repeat_of_one_file_id() -> None:
    unified_file_id, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a"})
    managed_files, _ = _managed_files_with_fake_prisma(row)
    owner: Final = UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock())
    repeats: Final = 1_000

    sent: Final = await _image_edit_sent_to_deployment(
        managed_files, owner, {"extra_body": {"images": [{"file_id": unified_file_id} for _ in range(repeats)]}}, "model-a"
    )

    assert sent["extra_body"] == {"images": [{"file_id": "file-a"}] * repeats}


async def _database_queries_to_check_image_edit_file_ids(file_ids: Sequence[str]) -> int:
    _, row = _owned_managed_file(_TREE_IMAGE_UUID, {"model-a": "file-a"})
    managed_files, table = _managed_files_with_fake_prisma(row)
    other_team: Final = UserAPIKeyAuth(user_id="user_b", team_id="team_b", parent_otel_span=MagicMock())

    await managed_files.async_pre_call_hook(
        user_api_key_dict=other_team,
        cache=MagicMock(),
        data={"model": "gpt-image-1", "prompt": "add a hat", "images": [{"file_id": file_id} for file_id in file_ids]},
        call_type="aimage_edit",
    )

    return len(table.find_first_calls) + len(table.find_many_calls)


@pytest.mark.asyncio
async def test_image_edit_checks_openai_file_id_ownership_in_the_same_number_of_queries_however_many_ids() -> None:
    few: Final = await _database_queries_to_check_image_edit_file_ids(("file-unknown-0", "file-unknown-1"))
    many: Final = await _database_queries_to_check_image_edit_file_ids(tuple(f"file-unknown-{n}" for n in range(64)))

    assert many == few


@pytest.mark.asyncio
async def test_image_edit_naming_more_than_64_distinct_files_gets_400_before_any_database_lookup() -> None:
    managed_files, table = _managed_files_with_fake_prisma()
    owner: Final = UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock())
    extra_body: Final = {"images": [{"file_id": f"file-made-up-{n}"} for n in range(65)]}

    with pytest.raises(HTTPException) as exc_info:
        await managed_files.async_pre_call_hook(
            user_api_key_dict=owner,
            cache=MagicMock(),
            data={"model": "gpt-image-1", "prompt": "add a hat", "extra_body": extra_body},
            call_type="aimage_edit",
        )

    assert exc_info.value.status_code == 400
    assert table.find_first_calls == [] and table.find_many_calls == []


@pytest.mark.asyncio
async def test_image_edit_naming_64_distinct_files_is_not_rejected_for_size() -> None:
    managed_files, _ = _managed_files_with_fake_prisma()
    owner: Final = UserAPIKeyAuth(user_id="user_a", team_id="team_a", parent_otel_span=MagicMock())
    data: Final = {"model": "gpt-image-1", "prompt": "add a hat", "images": [{"file_id": f"file-{n}"} for n in range(64)]}

    result = await managed_files.async_pre_call_hook(
        user_api_key_dict=owner, cache=MagicMock(), data=data, call_type="aimage_edit"
    )

    assert _REQUEST_KWARGS.validate_python(result)["images"] == data["images"]


_STORED_PDF: Final = b"%PDF-1.4 stored by the proxy, never uploaded to a provider"
_STORED_PDF_DATA_URI: Final = "data:application/pdf;base64," + base64.b64encode(_STORED_PDF).decode()
_STORED_PNG: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_STORED_PNG_DATA_URI: Final = "data:image/png;base64," + base64.b64encode(_STORED_PNG).decode()
_CHAT_API_BASE: Final = "https://llm.example.test/v1"


class _InMemoryBlobStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.downloads: list[str] = []

    async def upload_file(
        self,
        file_content: bytes,
        filename: str,
        content_type: str,
        path_prefix: str | None = None,
        file_naming_strategy: str = "uuid",
    ) -> str:
        url: Final = f"https://account.blob.core.windows.net/files/{len(self.objects)}-{filename}"
        self.objects[url] = file_content
        return url

    async def download_file(self, storage_url: str) -> bytes:
        self.downloads.append(storage_url)
        return self.objects[storage_url]


class _PrismaShapedManagedFileRow:
    def __init__(self, create: Mapping[str, object]) -> None:
        self._fields: Final = {
            **create,
            "model_mappings": json.loads(cast(str, create["model_mappings"])),
            "file_object": json.loads(cast(str, create["file_object"])),
        }
        for key, value in self._fields.items():
            setattr(self, key, value)

    def model_dump(self) -> dict[str, object]:
        return dict(self._fields)


class _PrismaShapedManagedFileTable:
    def __init__(self) -> None:
        self.rows: dict[str, _PrismaShapedManagedFileRow] = {}

    async def upsert(
        self, where: Mapping[str, str], data: Mapping[str, Mapping[str, object]]
    ) -> _PrismaShapedManagedFileRow:
        self.rows[where["unified_file_id"]] = _PrismaShapedManagedFileRow(data["create"])
        return self.rows[where["unified_file_id"]]

    async def find_first(self, where: Mapping[str, str]) -> _PrismaShapedManagedFileRow | None:
        return self.rows.get(where["unified_file_id"])


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@pytest.mark.parametrize("model", ["gpt-4.1", "my-vertex-chat-model", "gemini-2.5-pro"])
@respx.mock
async def test_chat_completion_sends_a_target_storage_file_inline_whatever_the_model_is_called(model: str) -> None:
    import litellm
    from litellm.proxy.openai_files_endpoints.storage_backend_service import StorageBackendFileService

    storage: Final = _InMemoryBlobStorage()
    hook: Final = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=DualCache(),
        prisma_client=MagicMock(db=MagicMock(litellm_managedfiletable=_PrismaShapedManagedFileTable())),
    )
    user: Final = UserAPIKeyAuth(user_id="test-user", parent_otel_span=None)
    chat_route: Final = respx.post(f"{_CHAT_API_BASE}/chat/completions").respond(
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )

    with (
        patch("litellm.proxy.openai_files_endpoints.storage_backend_service.get_storage_backend", return_value=storage),
        patch("litellm_enterprise.proxy.hooks.managed_files.get_storage_backend", return_value=storage),
    ):
        uploaded: Final = await StorageBackendFileService.upload_file_to_storage_backend(
            file_data={
                "filename": "report.pdf",
                "content": _STORED_PDF,
                "content_type": "application/pdf",
                "headers": {},
            },
            target_storage="azure_storage",
            target_model_names=[model],
            purpose="user_data",
            proxy_logging_obj=MagicMock(get_proxy_hook=MagicMock(return_value=hook)),
            user_api_key_dict=user,
        )
        data: Final = await hook.async_pre_call_hook(
            user_api_key_dict=user,
            cache=DualCache(),
            data={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Summarise the attached report."},
                            {"type": "file", "file": {"file_id": uploaded.id}},
                        ],
                    }
                ],
            },
            call_type="acompletion",
        )

    await litellm.acompletion(
        model=f"openai/{model}",
        api_base=_CHAT_API_BASE,
        api_key="provider-key",
        messages=data["messages"],
        model_file_id_mapping=data["model_file_id_mapping"],
        model_info={"id": "deployment-1"},
    )

    sent_file: Final = json.loads(chat_route.calls[0].request.content)["messages"][0]["content"][1]["file"]
    assert sent_file["file_data"] == _STORED_PDF_DATA_URI
    assert sent_file["filename"] == "report.pdf"
    assert "file_id" not in sent_file


@pytest.mark.asyncio
@pytest.mark.usefixtures("_respx_sees_provider_calls")
@respx.mock
async def test_responses_api_sends_a_target_storage_file_inline() -> None:
    import litellm
    from litellm.proxy.openai_files_endpoints.storage_backend_service import StorageBackendFileService

    storage: Final = _InMemoryBlobStorage()
    hook: Final = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=DualCache(),
        prisma_client=MagicMock(db=MagicMock(litellm_managedfiletable=_PrismaShapedManagedFileTable())),
    )
    user: Final = UserAPIKeyAuth(user_id="test-user", parent_otel_span=None)
    responses_route: Final = respx.post(f"{_CHAT_API_BASE}/responses").respond(
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-4.1",
            "output": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    )

    with (
        patch("litellm.proxy.openai_files_endpoints.storage_backend_service.get_storage_backend", return_value=storage),
        patch("litellm_enterprise.proxy.hooks.managed_files.get_storage_backend", return_value=storage),
    ):
        report, chart = [
            await StorageBackendFileService.upload_file_to_storage_backend(
                file_data={"filename": filename, "content": content, "content_type": content_type, "headers": {}},
                target_storage="azure_storage",
                target_model_names=["gpt-4.1"],
                purpose="user_data",
                proxy_logging_obj=MagicMock(get_proxy_hook=MagicMock(return_value=hook)),
                user_api_key_dict=user,
            )
            for filename, content, content_type in (
                ("report.pdf", _STORED_PDF, "application/pdf"),
                ("chart.png", _STORED_PNG, "image/png"),
            )
        ]
        data: Final = await hook.async_pre_call_hook(
            user_api_key_dict=user,
            cache=DualCache(),
            data={
                "model": "gpt-4.1",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Summarise the attached report."},
                            {"type": "input_file", "file_id": report.id},
                            {"type": "input_image", "file_id": chart.id, "detail": "low"},
                            {"type": "input_file", "file_id": report.id},
                        ],
                    }
                ],
            },
            call_type="aresponses",
        )

    await litellm.aresponses(
        model="openai/gpt-4.1",
        api_base=_CHAT_API_BASE,
        api_key="provider-key",
        input=data["input"],
        model_file_id_mapping=data["model_file_id_mapping"],
        model_info={"id": "deployment-1"},
    )

    sent_parts: Final = json.loads(responses_route.calls[0].request.content)["input"][0]["content"]
    assert sent_parts[1] == {"type": "input_file", "file_data": _STORED_PDF_DATA_URI, "filename": "report.pdf"}
    assert sent_parts[2] == {"type": "input_image", "image_url": _STORED_PNG_DATA_URI, "detail": "low"}
    assert sent_parts[3] == sent_parts[1]
    assert storage.downloads == list(storage.objects), "each stored file is downloaded once per request"


@pytest.mark.asyncio
@pytest.mark.parametrize("update_kind", ["add", "replace"])
@pytest.mark.parametrize(
    "stored_rows",
    [[], [SimpleNamespace(vector_store_id="uuid-other-team", team_id="team-owner")]],
    ids=["unknown-store", "other-team-store"],
)
async def test_responses_denies_an_inaccessible_managed_vector_store_in_configuration_update_tools(
    update_kind: str,
    stored_rows: list[SimpleNamespace],
) -> None:
    unified_id: Final = "litellm_proxy:vector_store;unified_id,uuid-other-team;resource_id,vs_other_team;model_id,m"
    managed_vector_store_id: Final = base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")
    hook: Final = PROXY_LiteLLMManagedFiles(internal_usage_cache=MagicMock(), prisma_client=AsyncMock())
    file_search: Final = {"type": "file_search", "vector_store_ids": [managed_vector_store_id]}

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
            AsyncMock(return_value=stored_rows),
        ),
        pytest.raises(HTTPException) as denied,
    ):
        await hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(user_id="caller", team_id="team-caller"),
            cache=DualCache(),
            data={
                "model": "gpt-6.3-astra",
                "input": [
                    {"role": "user", "content": "Search the handbook."},
                    {"type": "configuration_update", "tools": {update_kind: [{"definition": file_search}]}},
                ],
            },
            call_type="aresponses",
        )

    assert denied.value.status_code == 403, denied.value.detail
