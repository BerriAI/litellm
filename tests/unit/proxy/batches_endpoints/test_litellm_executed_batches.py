import asyncio
import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles
from openai.types.batch_request_counts import BatchRequestCounts

import litellm
from litellm.caching.caching import Cache
from litellm.integrations.code_interpreter_interception.handler import _SANDBOX_KEY, CodeInterpreterInterceptionLogger
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.managed_files import LiteLLM_ManagedFileTable
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.batches_endpoints import litellm_executed_batches
from litellm.proxy.batches_endpoints.litellm_executed_batches import (
    BatchEndpoint,
    BatchInputLine,
    BatchStatus,
    InvalidBatchInput,
    LiteLLMExecutedBatchRunner,
    _resolve_transition,
    executed_batch_runner_lost,
    litellm_executed_provider_for,
    litellm_executed_provider_of,
    parse_batch_input,
    resolve_litellm_executed_provider,
    upstream_lacks_files_api,
)
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, normalized_metadata_object
from litellm.proxy.openai_files_endpoints.common_utils import (
    get_batch_id_from_unified_batch_id,
    is_base64_encoded_unified_file_id,
    is_litellm_executed_batch,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.managed_batch_repository import ManagedBatchRepository
from litellm.router import Router
from litellm.types.caching import ExactCacheScope, LiteLLMCacheType
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.types.llms.openai import LiteLLMBatchCreateRequest, OpenAIFileObject, OpenAIFilesPurpose
from litellm.types.utils import CallTypes, EmbeddingResponse, LiteLLMBatch, ModelResponse, SpecialEnums

BATCH_MODEL: Final = "batch-model"
DEPLOYMENT_ID: Final = "deployment-id-1"
INPUT_FILE_ID: Final = "unified-input-file"
STORAGE_BACKEND: Final = "s3"
STORAGE_URL: Final = "s3://bucket/input.jsonl"
CHAT_ENDPOINT: Final = "/v1/chat/completions"
ROUTER_METHODS: Final = ("acompletion", "atext_completion", "aembedding", "aresponses")
ALL_STATUSES: Final[tuple[BatchStatus, ...]] = (
    "in_progress",
    "finalizing",
    "completed",
    "failed",
    "cancelling",
    "cancelled",
    "expired",
)


def chat_row(custom_id: str, content: str, **body_extra: object) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": CHAT_ENDPOINT,
        "body": {"model": "row-model", "messages": [{"role": "user", "content": content}], **body_extra},
    }


def jsonl(*rows: Mapping[str, object]) -> bytes:
    return "".join(f"{json.dumps(row)}\n" for row in rows).encode()


TWO_CHAT_ROWS: Final = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"))


def chat_response(content: str) -> ModelResponse:
    return ModelResponse(
        id=f"chatcmpl-{content}",
        model=BATCH_MODEL,
        choices=[{"index": 0, "message": {"role": "assistant", "content": f"echo {content}"}, "finish_reason": "stop"}],
    )


def managed_input_file(storage_backend: str | None = STORAGE_BACKEND) -> LiteLLM_ManagedFileTable:
    return LiteLLM_ManagedFileTable(
        unified_file_id=INPUT_FILE_ID,
        model_mappings={},
        flat_model_file_ids=[],
        storage_backend=storage_backend,
        storage_url=STORAGE_URL,
    )


def batch_request(endpoint: str, extra: Mapping[str, object] = MappingProxyType({})) -> LiteLLMBatchCreateRequest:
    return cast(
        "LiteLLMBatchCreateRequest",
        {"endpoint": endpoint, "input_file_id": INPUT_FILE_ID, "completion_window": "24h", **extra},
    )


class ProviderRateLimited(Exception):
    status_code = 429


@dataclass(frozen=True, slots=True)
class StoredObject:
    file_object: str
    status: str
    updated_at: datetime

    def batch(self) -> LiteLLMBatch:
        return LiteLLMBatch.model_validate_json(self.file_object)


@dataclass(frozen=True, slots=True)
class StoreCall:
    unified_object_id: str
    model_object_id: str
    status: str
    request_tags: tuple[str, ...] | None
    persist_attribution: bool
    batch_processed: bool


@dataclass(frozen=True, slots=True)
class StatusWrite:
    unified_object_id: str
    status: str
    columns: frozenset[str]


STATUS_WRITE_COLUMNS: Final = frozenset({"file_object", "status", "updated_by"})
STALE: Final = timedelta(seconds=litellm_executed_batches._STALE_AFTER_SECONDS + 20)


class FakeManagedBatchStore:
    def __init__(self, files: Mapping[str, LiteLLM_ManagedFileTable]) -> None:
        self.files = files
        self.objects: dict[str, StoredObject] = {}
        self.calls: list[StoreCall] = []

    def get_unified_batch_id(self, batch_id: str, model_id: str) -> str:
        return SpecialEnums.LITELLM_MANAGED_BATCH_COMPLETE_STR.value.format(model_id, batch_id)

    async def get_unified_file_id(
        self, file_id: str, litellm_parent_otel_span: object | None = None
    ) -> LiteLLM_ManagedFileTable | None:
        return self.files.get(file_id)

    async def store_unified_object_id(
        self,
        unified_object_id: str,
        file_object: LiteLLMBatch,
        litellm_parent_otel_span: object | None,
        model_object_id: str,
        file_purpose: Literal["batch", "fine-tune", "response"],
        user_api_key_dict: UserAPIKeyAuth,
        request_tags: Sequence[str] | None = None,
        persist_attribution: bool = False,
        batch_processed: bool = False,
    ) -> None:
        self.calls.append(
            StoreCall(
                unified_object_id=unified_object_id,
                model_object_id=model_object_id,
                status=file_object.status,
                request_tags=tuple(request_tags) if request_tags is not None else None,
                persist_attribution=persist_attribution,
                batch_processed=batch_processed,
            )
        )
        self.write(file_object)

    def write(self, batch: LiteLLMBatch, age: timedelta = timedelta(0)) -> None:
        self.objects[batch.id] = StoredObject(
            file_object=batch.model_dump_json(), status=batch.status, updated_at=datetime.now(timezone.utc) - age
        )

    def batch(self, unified_batch_id: str) -> LiteLLMBatch:
        return self.objects[unified_batch_id].batch()


REAL_HOOK: Final = PROXY_LiteLLMManagedFiles(internal_usage_cache=MagicMock(), prisma_client=MagicMock())


class RealIdManagedBatchStore(FakeManagedBatchStore):
    def get_unified_batch_id(self, batch_id: str, model_id: str) -> str:
        return REAL_HOOK.get_unified_batch_id(batch_id=batch_id, model_id=model_id)


def row_matches(row: StoredObject, where: Mapping[str, object]) -> bool:
    if "status" in where and row.status != where["status"]:
        return False
    match where.get("updated_at"):
        case {"lt": datetime() as before}:
            return row.updated_at < before
        case _:
            return True


class FakeManagedObjectTable:
    def __init__(self, objects: dict[str, StoredObject]) -> None:
        self.objects = objects
        self.touches: list[tuple[str, str | None]] = []
        self.writes: list[StatusWrite] = []
        self.after_read: Callable[[StoredObject | None], None] | None = None

    async def find_first(self, where: Mapping[str, str]) -> StoredObject | None:
        row = self.objects.get(where["unified_object_id"])
        if self.after_read is not None:
            self.after_read(row)
        return row

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, str | None]) -> int:
        unified_object_id = str(where["unified_object_id"])
        row = self.objects.get(unified_object_id)
        if row is None or not row_matches(row, where):
            return 0
        now = datetime.now(timezone.utc)
        if "status" not in data:
            self.touches.append((unified_object_id, data["updated_by"]))
            self.objects[unified_object_id] = StoredObject(row.file_object, row.status, now)
            return 1
        self.writes.append(StatusWrite(unified_object_id, str(data["status"]), frozenset(data)))
        self.objects[unified_object_id] = StoredObject(str(data["file_object"]), str(data["status"]), now)
        return 1


class FakeDb:
    def __init__(self, objects: dict[str, StoredObject]) -> None:
        self.litellm_managedobjecttable = FakeManagedObjectTable(objects)


class FakePrismaClient:
    def __init__(self, objects: dict[str, StoredObject]) -> None:
        self.db = FakeDb(objects)


class FakeRouter:
    def __init__(
        self,
        default_litellm_params: Mapping[str, object] = MappingProxyType({}),
        deployment_drop_params: bool | str | None = None,
        deployment_params: Mapping[str, object] = MappingProxyType({}),
        other_deployments: Sequence[tuple[str | None, Mapping[str, object]]] = (),
        route: Literal["name", "wildcard", "id"] = "name",
    ) -> None:
        self.default_litellm_params = default_litellm_params
        self.deployment_drop_params = deployment_drop_params
        self.deployment_params = deployment_params
        self.other_deployments = other_deployments
        self.route = route
        self.acompletion = AsyncMock(return_value=chat_response("default"))
        self.atext_completion = AsyncMock(return_value=chat_response("default"))
        self.aembedding = AsyncMock(
            return_value=EmbeddingResponse(
                model=BATCH_MODEL, data=[{"embedding": [0.1], "index": 0, "object": "embedding"}]
            )
        )
        self.aresponses = AsyncMock(return_value=chat_response("default"))

    def registry(self) -> "FakeRegistry":
        return FakeRegistry(self)

    def sent_chat_requests(self) -> list[dict[str, object]]:
        return [
            {key: value for key, value in {**self.deployment_params, **call.kwargs}.items() if value is not None}
            for call in self.acompletion.await_args_list
        ]

    def settings(self) -> "FakeSettings":
        return FakeSettings(self.default_litellm_params)

    def get_model_group_info(self, model_group: str) -> None:
        return None


class FakeRegistry:
    def __init__(self, router: FakeRouter) -> None:
        self.router = router

    def credentials(self, id: str, *, form: Literal["deployment"], team_id: str | None = None) -> Deployment:
        return Deployment(
            model_name=BATCH_MODEL,
            litellm_params=LiteLLM_Params(
                model="fireworks_ai/batch-model",
                drop_params=self.router.deployment_drop_params,
                **self.router.deployment_params,
            ),
        )

    def routing_group(self, name: str) -> None:
        return None

    def index(self, name: Literal["team_model"]) -> Mapping[tuple[str, str], Sequence[int]]:
        return MappingProxyType({})

    def names(self, model_name: str | None = None, *, kind: str = "groups") -> list[str]:
        assert kind == "ids"
        return [DEPLOYMENT_ID] if model_name == BATCH_MODEL else []

    def group(self, name: str, *, field: str = "info") -> None:
        return None

    def resolve(self, name: str, *, kind: str = "group") -> None:
        return None

    def deployments(
        self,
        model_name: str | None = None,
        *,
        source: str = "group",
        team_id: str | None = None,
        request: Mapping[str, Mapping[str, object]] | None = None,
    ) -> list[object]:
        serves: Final = {"for_request": "name", "wildcard": "wildcard"}.get(source)
        if serves != self.router.route or model_name != BATCH_MODEL:
            return []
        caller_team: Final = team_id if source == "wildcard" else (request or {}).get("metadata", {}).get(
            "user_api_key_team_id"
        )
        usable: Final = (
            params for owner, params in self.router.other_deployments if owner is None or owner == caller_team
        )
        primary: Final = {"drop_params": self.router.deployment_drop_params, **self.router.deployment_params}
        return [
            {"model_name": BATCH_MODEL, "litellm_params": {"model": "fireworks_ai/batch-model", **params}}
            for params in (primary, *usable)
        ]


class FakeSettings:
    def __init__(self, default_litellm_params: Mapping[str, object]) -> None:
        self.default_litellm_params = default_litellm_params

    def is_set(self, name: str) -> bool:
        return False


class FakeStorageBackend:
    def __init__(self, contents: Mapping[str, bytes]) -> None:
        self.contents = contents
        self.downloads: list[str] = []

    async def download_file(self, storage_url: str) -> bytes:
        self.downloads.append(storage_url)
        return self.contents[storage_url]


class FakeStorageBackendFactory:
    def __init__(self, backend: FakeStorageBackend, error: ValueError | None) -> None:
        self.backend = backend
        self.error = error
        self.calls: list[tuple[str, object]] = []

    def __call__(self, backend_type: str, prisma_client: object = None) -> FakeStorageBackend:
        self.calls.append((backend_type, prisma_client))
        if self.error is not None:
            raise self.error
        return self.backend


@dataclass(frozen=True, slots=True)
class UploadCall:
    content: bytes
    filename: str
    target_storage: str
    target_model_names: tuple[str, ...]
    purpose: str
    user_api_key_dict: UserAPIKeyAuth
    prisma_client: object

    def lines(self) -> dict[str, dict[str, object]]:
        parsed = tuple(json.loads(line) for line in self.content.decode().splitlines())
        return {str(line["custom_id"]): line for line in parsed}


class FakeResultFileUploader:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.calls: list[UploadCall] = []

    async def __call__(
        self,
        file_data: Mapping[str, object],
        target_storage: str,
        target_model_names: list[str],
        purpose: OpenAIFilesPurpose,
        proxy_logging_obj: ProxyLogging,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: object = None,
    ) -> OpenAIFileObject:
        content = file_data["content"]
        assert isinstance(content, bytes)
        self.calls.append(
            UploadCall(
                content=content,
                filename=str(file_data["filename"]),
                target_storage=target_storage,
                target_model_names=tuple(target_model_names),
                purpose=purpose,
                user_api_key_dict=user_api_key_dict,
                prisma_client=prisma_client,
            )
        )
        if self.error is not None:
            raise self.error
        return OpenAIFileObject(
            id=f"unified-output-{len(self.calls)}",
            object="file",
            bytes=len(content),
            created_at=0,
            filename=str(file_data["filename"]),
            purpose=purpose,
            status="uploaded",
        )


@dataclass(frozen=True, slots=True)
class Harness:
    runner: LiteLLMExecutedBatchRunner
    store: FakeManagedBatchStore
    router: FakeRouter
    uploads: FakeResultFileUploader
    storage: FakeStorageBackend
    storage_factory: FakeStorageBackendFactory
    prisma: FakePrismaClient
    user: UserAPIKeyAuth
    cache_partition: str | None = None

    async def create(
        self,
        endpoint: str = CHAT_ENDPOINT,
        extra: Mapping[str, object] = MappingProxyType({}),
        provider: str = "hosted_vllm",
    ) -> LiteLLMBatch:
        return await self.runner.create(
            create_request=batch_request(endpoint, extra),
            unified_input_file_id=INPUT_FILE_ID,
            model=BATCH_MODEL,
            provider=provider,
            user_api_key_dict=self.user,
            request_tags=["tag-a"],
            cache_partition=self.cache_partition,
        )

    async def create_and_finish(self, endpoint: str = CHAT_ENDPOINT) -> tuple[LiteLLMBatch, LiteLLMBatch]:
        created = await self.create(endpoint)
        await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))
        return created, self.store.batch(created.id)

    @property
    def table(self) -> FakeManagedObjectTable:
        return self.prisma.db.litellm_managedobjecttable

    def written_statuses(self) -> list[str]:
        return [write.status for write in self.table.writes]


def make_runner(
    content: bytes = TWO_CHAT_ROWS,
    concurrency: int = 4,
    files: Mapping[str, LiteLLM_ManagedFileTable] | None = None,
    upload_error: Exception | None = None,
    storage_error: ValueError | None = None,
    store_factory: Callable[[Mapping[str, LiteLLM_ManagedFileTable]], FakeManagedBatchStore] = FakeManagedBatchStore,
    general_settings: Mapping[str, object] = MappingProxyType({}),
    heartbeat_seconds: float = 30.0,
    completion_window_seconds: float = 24 * 60 * 60,
    user: UserAPIKeyAuth | None = None,
    router: FakeRouter | None = None,
    cache_partition: str | None = None,
) -> Harness:
    store = store_factory({INPUT_FILE_ID: managed_input_file()} if files is None else files)
    router = router or FakeRouter()
    uploads = FakeResultFileUploader(upload_error)
    storage = FakeStorageBackend({STORAGE_URL: content})
    storage_factory = FakeStorageBackendFactory(storage, storage_error)
    prisma = FakePrismaClient(store.objects)
    user = user or UserAPIKeyAuth(
        api_key="sk-batch-key", user_id="user-1", team_id="team-1", key_alias="alias-1", user_email="user@example.com"
    )
    runner = LiteLLMExecutedBatchRunner(
        llm_router=cast("Router", router),
        prisma_client=cast("PrismaClient", prisma),
        managed_files=store,
        batches=ManagedBatchRepository(prisma),
        proxy_logging_obj=MagicMock(spec=ProxyLogging),
        general_settings=general_settings,
        concurrency=concurrency,
        heartbeat_seconds=heartbeat_seconds,
        completion_window_seconds=completion_window_seconds,
        storage_backend_factory=storage_factory,
        upload_result_file=uploads,
    )
    return Harness(runner, store, router, uploads, storage, storage_factory, prisma, user, cache_partition)


def seeded_batch(
    store: FakeManagedBatchStore, status: Literal["in_progress", "completed"], age: timedelta = timedelta(0)
) -> LiteLLMBatch:
    batch = LiteLLMBatch(
        id=store.get_unified_batch_id(batch_id="litellm_batch_seed", model_id=DEPLOYMENT_ID),
        object="batch",
        endpoint=CHAT_ENDPOINT,
        input_file_id=INPUT_FILE_ID,
        completion_window="24h",
        status=status,
        created_at=1,
        model=BATCH_MODEL,
    )
    store.write(batch, age)
    return batch


@pytest.mark.parametrize(
    ("content", "line_number", "reason_fragment"),
    [
        (b"", None, "no requests"),
        (b"\n   \n", None, "no requests"),
        (b"{not json", 1, "JSON"),
        (jsonl({"custom_id": "a", "method": "POST", "url": CHAT_ENDPOINT}), 1, "body"),
        (jsonl({**chat_row("a", "hi"), "extra_field": 1}), 1, "extra_field"),
        (
            jsonl(chat_row("a", "hi")) + b"\n" + jsonl({**chat_row("b", "hi"), "url": "/v1/embeddings"}),
            3,
            "/v1/embeddings",
        ),
        (jsonl(chat_row("a", "hi", stream=True)), 1, "streaming"),
        (jsonl(chat_row("a", "hi"), chat_row("a", "again")), None, "'a'"),
    ],
    ids=["empty", "blank lines", "not json", "missing body", "unknown field", "url mismatch", "stream", "duplicate id"],
)
def test_parse_batch_input_rejects(content: bytes, line_number: int | None, reason_fragment: str) -> None:
    result = parse_batch_input(content, CHAT_ENDPOINT)
    assert isinstance(result, InvalidBatchInput)
    assert result.line_number == line_number
    assert reason_fragment in result.reason


def test_parse_batch_input_keeps_every_request_and_skips_blank_lines() -> None:
    content = b"\n" + jsonl(chat_row("a", "hi 1")) + b"\n" + jsonl(chat_row("b", "hi 2")) + b"\n\n"
    lines = parse_batch_input(content, CHAT_ENDPOINT)
    assert isinstance(lines, tuple)
    assert [line.custom_id for line in lines] == ["a", "b"]
    assert lines[1] == BatchInputLine(
        custom_id="b",
        method="POST",
        url=CHAT_ENDPOINT,
        body={"model": "row-model", "messages": [{"role": "user", "content": "hi 2"}]},
    )


@pytest.mark.parametrize("current", ["validating", "in_progress", "finalizing"])
@pytest.mark.parametrize("requested", ALL_STATUSES)
def test_resolve_transition_keeps_the_requested_status_unless_cancelling(current: str, requested: BatchStatus) -> None:
    assert _resolve_transition(current, requested) == requested


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("completed", "cancelled"),
        ("expired", "cancelled"),
        ("in_progress", "cancelling"),
        ("finalizing", "cancelling"),
        ("failed", "failed"),
        ("cancelling", "cancelling"),
        ("cancelled", "cancelled"),
    ],
)
def test_resolve_transition_from_cancelling(requested: BatchStatus, expected: BatchStatus) -> None:
    assert _resolve_transition("cancelling", requested) == expected


@pytest.mark.parametrize(
    ("status", "age_seconds", "lost"),
    [
        ("validating", 200, True),
        ("in_progress", 200, True),
        ("in_progress", 100, False),
        ("finalizing", 200, True),
        ("cancelling", 200, True),
        ("completed", 200, False),
        ("failed", 200, False),
        ("cancelled", 200, False),
        ("expired", 200, False),
    ],
)
def test_executed_batch_runner_lost_only_for_a_stale_non_terminal_batch(
    status: str, age_seconds: int, lost: bool
) -> None:
    updated_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    assert executed_batch_runner_lost(status, updated_at) is lost


@pytest.mark.parametrize(
    ("credentials", "expected"),
    [
        ({"custom_llm_provider": "hosted_vllm", "model": "openai/gpt-4o"}, "hosted_vllm"),
        ({"model": "hosted_vllm/qwen"}, "hosted_vllm"),
        ({"model": "fireworks_ai/accounts/fireworks/models/gpt-oss-120b"}, "fireworks_ai"),
        ({"custom_llm_provider": "openai", "model": "gpt-4o"}, None),
        ({"model": "gpt-4o"}, None),
    ],
    ids=["explicit hosted_vllm", "model prefix", "fireworks model", "explicit openai", "openai model"],
)
def test_litellm_executed_provider_of(credentials: Mapping[str, object], expected: str | None) -> None:
    assert litellm_executed_provider_of(credentials) == expected


VLLM_CREDENTIALS: Final[Mapping[str, object]] = {
    "model": "hosted_vllm/qwen",
    "api_base": "http://vllm.test/v1/",
    "api_key": "vllm-key",
}


@dataclass(slots=True)
class FakeFilesApiProbe:
    lacks_files_api: bool
    upstreams: list[tuple[str, str | None]]

    async def __call__(self, api_base: str, api_key: str | None) -> bool:
        self.upstreams.append((api_base, api_key))
        return self.lacks_files_api


@dataclass(slots=True)
class FakeHttpGetter:
    outcome: int | httpx.HTTPError
    requests: list[tuple[str, dict[str, str] | None]]

    async def get(
        self, url: str, *, headers: dict[str, str] | None = None, timeout: float | httpx.Timeout | None = None
    ) -> httpx.Response:
        self.requests.append((url, headers))
        if isinstance(self.outcome, httpx.HTTPError):
            raise self.outcome
        return httpx.Response(self.outcome)


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (404, True),
        (200, False),
        (405, False),
        (401, False),
        (500, False),
        (httpx.ConnectError("refused"), False),
        (httpx.ReadTimeout("slow"), False),
    ],
    ids=["no files route", "lists files", "files route without list", "unauthorized", "server error", "down", "slow"],
)
async def test_upstream_lacks_files_api_only_when_the_files_route_is_a_404(
    outcome: int | httpx.HTTPError, expected: bool
) -> None:
    assert await upstream_lacks_files_api("http://vllm.test/v1", "vllm-key", FakeHttpGetter(outcome, [])) is expected


@pytest.mark.parametrize(
    ("api_base", "api_key", "expected_headers"),
    [
        ("http://vllm.test/v1/", "vllm-key", {"Authorization": "Bearer vllm-key"}),
        ("http://vllm.test/v1", None, None),
    ],
    ids=["trailing slash with key", "keyless"],
)
async def test_upstream_lacks_files_api_asks_the_files_route_under_the_api_base(
    api_base: str, api_key: str | None, expected_headers: dict[str, str] | None
) -> None:
    http_client = FakeHttpGetter(404, [])
    await upstream_lacks_files_api(api_base, api_key, http_client)
    assert http_client.requests == [("http://vllm.test/v1/files", expected_headers)]


@pytest.mark.parametrize(
    ("lacks_files_api", "expected"), [(True, "hosted_vllm"), (False, None)], ids=["bare", "router"]
)
async def test_litellm_executed_provider_for_leaves_a_server_with_its_own_files_api_alone(
    lacks_files_api: bool, expected: str | None
) -> None:
    probe = FakeFilesApiProbe(lacks_files_api, [])
    assert await litellm_executed_provider_for(VLLM_CREDENTIALS, probe) == expected
    assert probe.upstreams == [("http://vllm.test/v1/", "vllm-key")]


@pytest.mark.parametrize("lacks_files_api", [True, False], ids=["probe says no files api", "probe says files api"])
async def test_litellm_executed_provider_for_runs_fireworks_whatever_its_files_route_answers(
    lacks_files_api: bool,
) -> None:
    probe: Final = FakeFilesApiProbe(lacks_files_api, [])
    credentials: Final = {"model": "fireworks_ai/accounts/fireworks/models/gpt-oss-120b", "api_key": "fw-key"}

    assert await litellm_executed_provider_for(credentials, probe) == "fireworks_ai"
    assert probe.upstreams == []


@pytest.mark.parametrize(
    ("model_info", "expected_key"),
    [({"id": "vllm-batch"}, "vllm-secret"), ({"id": "vllm-batch", "team_id": "team-1"}, None)],
    ids=["proxy-level deployment", "team-scoped deployment"],
)
async def test_resolve_litellm_executed_provider_probes_with_the_secret_only_behind_an_admin_oidc_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, str], expected_key: str | None
) -> None:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token: Final = tmp_path / "token"
    token.write_text("vllm-secret")
    reference: Final = f"oidc/file/{token}"
    router: Final = Router(
        model_list=[
            {
                "model_name": BATCH_MODEL,
                "litellm_params": {**VLLM_CREDENTIALS, "api_key": reference},
                "model_info": dict(model_info),
            }
        ]
    )
    probe: Final = FakeFilesApiProbe(True, [])

    try:
        provider: Final = await resolve_litellm_executed_provider(router, "vllm-batch", "team-1", probe)
    finally:
        router.discard()

    assert provider == "hosted_vllm"
    assert probe.upstreams == [("http://vllm.test/v1/", expected_key or reference)]


@pytest.mark.parametrize(
    "credentials",
    [{"custom_llm_provider": "openai", "model": "gpt-4o", "api_base": "http://openai.test/v1"}, {"model": 7}],
    ids=["provider runs its own batches", "no model to resolve an api_base from"],
)
async def test_litellm_executed_provider_for_never_probes_what_it_would_not_run(
    credentials: Mapping[str, object],
) -> None:
    probe = FakeFilesApiProbe(True, [])
    assert await litellm_executed_provider_for(credentials, probe) is None
    assert probe.upstreams == []


@pytest.mark.parametrize(
    ("credentials", "expected"), [(None, None), (VLLM_CREDENTIALS, "hosted_vllm")], ids=["unknown", "vllm"]
)
async def test_resolve_litellm_executed_provider_asks_the_router_for_the_team_scoped_deployment(
    credentials: Mapping[str, object] | None, expected: str | None
) -> None:
    router = MagicMock(spec=Router)
    router.registry.return_value.credentials.return_value = credentials
    assert (
        await resolve_litellm_executed_provider(router, BATCH_MODEL, "team-1", FakeFilesApiProbe(True, [])) == expected
    )
    router.registry.return_value.credentials.assert_called_once_with(
        BATCH_MODEL, form="with_provider", team_id="team-1"
    )


async def test_create_stores_a_validating_batch_and_completes_it_in_the_background() -> None:
    harness = make_runner()
    created, finished = await harness.create_and_finish()

    assert created.status == "validating"
    assert is_litellm_executed_batch(created.id)
    assert created.id.startswith(f"litellm_proxy;model_id:{DEPLOYMENT_ID};llm_batch_id:litellm_batch_")
    assert (created.model, created.input_file_id) == (BATCH_MODEL, INPUT_FILE_ID)
    assert created.request_counts == BatchRequestCounts(completed=0, failed=0, total=2)
    first_write = harness.store.calls[0]
    assert (first_write.unified_object_id, first_write.model_object_id) == (
        created.id,
        get_batch_id_from_unified_batch_id(created.id),
    )
    assert (first_write.persist_attribution, first_write.batch_processed, first_write.request_tags) == (
        True,
        True,
        ("tag-a",),
    )
    assert harness.storage_factory.calls == [(STORAGE_BACKEND, harness.prisma)]
    assert harness.storage.downloads == [STORAGE_URL]

    assert finished.status == "completed"
    assert finished.request_counts == BatchRequestCounts(completed=2, failed=0, total=2)
    assert (finished.output_file_id, finished.error_file_id) == ("unified-output-1", None)
    assert finished.in_progress_at is not None
    assert finished.completed_at is not None


async def test_create_dispatches_each_row_with_the_batch_model_and_the_key_metadata() -> None:
    harness = make_runner()
    created, _ = await harness.create_and_finish()

    calls = {call.kwargs["messages"][0]["content"]: call.kwargs for call in harness.router.acompletion.await_args_list}
    assert set(calls) == {"hi 1", "hi 2"}
    for content, kwargs in calls.items():
        assert kwargs["model"] == BATCH_MODEL
        assert kwargs["messages"] == [{"role": "user", "content": content}]
        metadata = kwargs["metadata"]
        assert metadata["user_api_key"] == harness.user.api_key
        assert metadata["tags"] == ["tag-a"]
        assert metadata["batch_id"] == created.id
        assert metadata["user_api_key_user_id"] == "user-1"
        assert metadata["user_api_key_team_id"] == "team-1"
        assert metadata["user_api_key_alias"] == "alias-1"
        assert metadata["user_api_key_user_email"] == "user@example.com"


async def test_create_dispatches_each_row_with_the_key_team_and_project_tags_as_inherited_tags() -> None:
    user = UserAPIKeyAuth(
        api_key="sk-batch-key",
        team_id="team-1",
        metadata={"tags": ["key-tag", "shared"]},
        team_metadata={"tags": ["&region:eu", "shared"]},
        project_metadata={"tags": ["project-tag"]},
    )
    harness = make_runner(user=user)
    await harness.create_and_finish()

    inherited = [call.kwargs["metadata"]["inherited_tags"] for call in harness.router.acompletion.await_args_list]
    assert inherited == [("key-tag", "shared", "&region:eu", "project-tag")] * 2


@pytest.mark.parametrize(
    ("key_metadata", "team_metadata", "stored"),
    [
        ({"store_prompts_in_spend_logs": False}, {}, False),
        ({}, {"store_prompts_in_spend_logs": False}, False),
        ({}, {}, True),
    ],
)
async def test_create_dispatches_rows_that_keep_the_key_and_team_prompt_storage_policy(
    monkeypatch: pytest.MonkeyPatch, key_metadata: dict[str, object], team_metadata: dict[str, object], stored: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.spend_tracking_utils import should_store_prompts_and_responses_in_spend_logs

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    harness: Final = make_runner(
        user=UserAPIKeyAuth(api_key="sk-batch-key", metadata=key_metadata, team_metadata=team_metadata)
    )
    await harness.create_and_finish()

    decisions: Final = [
        should_store_prompts_and_responses_in_spend_logs(call.kwargs["metadata"])
        for call in harness.router.acompletion.await_args_list
    ]
    assert decisions == [stored] * 2


async def test_create_dispatches_cli_session_rows_under_the_per_user_alias_not_the_login_token() -> None:
    session = UserAPIKeyAuth(
        api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
        user_id="alice",
        key_alias="cli-session-alice",
        is_session_token=True,
    )
    harness = make_runner(user=session)
    await harness.create_and_finish()

    logged_keys = {call.kwargs["metadata"]["user_api_key"] for call in harness.router.acompletion.await_args_list}
    assert logged_keys == {"cli-session-alice"}


async def test_create_uploads_one_output_line_per_row_with_the_router_response() -> None:
    harness = make_runner()
    replies = {"hi 1": chat_response("hi 1"), "hi 2": chat_response("hi 2")}
    harness.router.acompletion.side_effect = lambda **kwargs: replies[kwargs["messages"][0]["content"]]
    created, _ = await harness.create_and_finish()

    assert len(harness.uploads.calls) == 1
    upload = harness.uploads.calls[0]
    assert (upload.target_storage, upload.purpose, upload.target_model_names) == (
        "litellm_db",
        "batch_output",
        (BATCH_MODEL,),
    )
    assert upload.filename == f"{get_batch_id_from_unified_batch_id(created.id)}_output.jsonl"
    assert upload.user_api_key_dict is harness.user
    assert upload.prisma_client is harness.prisma
    lines = upload.lines()
    assert set(lines) == {"row-1", "row-2"}
    for custom_id, content in (("row-1", "hi 1"), ("row-2", "hi 2")):
        line = lines[custom_id]
        assert str(line["id"]).startswith("batch_req_")
        assert line["error"] is None
        response = line["response"]
        assert isinstance(response, dict)
        assert response["status_code"] == 200
        assert response["body"] == replies[content].model_dump(mode="json")


async def test_create_splits_failed_rows_into_the_error_file() -> None:
    harness = make_runner()
    failure = ProviderRateLimited("slow down")
    reply = chat_response("hi 1")

    def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        if messages[0]["content"] == "hi 1":
            return reply
        raise failure

    harness.router.acompletion.side_effect = dispatch
    created, finished = await harness.create_and_finish()

    assert finished.status == "completed"
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=1, total=2)
    assert (finished.output_file_id, finished.error_file_id) == ("unified-output-1", "unified-output-2")
    llm_batch_id = get_batch_id_from_unified_batch_id(created.id)
    assert [call.filename for call in harness.uploads.calls] == [
        f"{llm_batch_id}_output.jsonl",
        f"{llm_batch_id}_error.jsonl",
    ]
    assert set(harness.uploads.calls[0].lines()) == {"row-1"}
    error_lines = harness.uploads.calls[1].lines()
    assert set(error_lines) == {"row-2"}
    response = error_lines["row-2"]["response"]
    assert isinstance(response, dict)
    assert response["status_code"] == 429
    assert response["body"] == {
        "error": {"message": str(failure), "type": "ProviderRateLimited", "param": None, "code": None}
    }


async def test_create_rejects_an_unsupported_endpoint() -> None:
    harness = make_runner()
    with pytest.raises(ProxyException) as raised:
        await harness.create(endpoint="/v1/moderations")
    assert raised.value.code == "400"
    assert raised.value.type == "invalid_request_error"
    assert "/v1/moderations" in raised.value.message
    assert harness.store.calls == []
    assert harness.storage_factory.calls == []


def dispatched_geos(router: FakeRouter) -> dict[str, object]:
    return {
        call.kwargs["messages"][0]["content"]: call.kwargs.get("inference_geo")
        for call in router.acompletion.await_args_list
    }


async def run_fireworks_batch(harness: Harness, extra: Mapping[str, object]) -> LiteLLMBatch:
    created = await harness.create(extra=extra, provider="fireworks_ai")
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))
    return harness.store.batch(created.id)


async def test_vllm_batch_runs_and_ignores_region_fields_as_before() -> None:
    harness = make_runner()

    created = await harness.create(extra={"placement": {"region": "US_VIRGINIA_1"}, "inference_geo": "us"})
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))

    assert harness.store.batch(created.id).status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": None, "hi 2": None}


@pytest.mark.parametrize(
    "extra",
    [
        {"inference_geo": "us"},
        {"placement": {"multiRegion": "US"}},
        {"placement": {"multiRegion": "US"}, "inference_geo": "us"},
        {"inference_geo": "us", "drop_params": True},
    ],
    ids=["inference_geo", "US placement", "both agreeing", "inference_geo under drop_params"],
)
async def test_fireworks_batch_runs_every_line_in_the_requested_region(extra: Mapping[str, object]) -> None:
    harness = make_runner()

    finished = await run_fireworks_batch(harness, extra)

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}


@pytest.mark.parametrize("route", ["name", "wildcard", "id"], ids=["model name", "wildcard route", "deployment id"])
@pytest.mark.parametrize(
    ("configured", "request_fields"),
    [
        ({"placement": {"multiRegion": "US"}}, {}),
        ({"inference_geo": "us"}, {}),
        ({"placement": {"multiRegion": "US"}}, {"inference_geo": None, "placement": None}),
    ],
    ids=["US placement", "inference_geo", "null region fields in the create body"],
)
async def test_fireworks_batch_runs_every_line_in_the_region_from_the_model_config(
    configured: Mapping[str, object], request_fields: Mapping[str, object], route: Literal["name", "wildcard", "id"]
) -> None:
    harness = make_runner(router=FakeRouter(deployment_params=configured, route=route))

    finished = await run_fireworks_batch(harness, request_fields)

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}


@pytest.mark.parametrize(
    ("configured", "drop_params"),
    [({"multiRegion": "US"}, None), ({"region": "US_VIRGINIA_1"}, True)],
    ids=["applied placement", "dropped placement"],
)
async def test_fireworks_batch_never_sends_the_model_config_placement_to_fireworks(
    configured: Mapping[str, str], drop_params: bool | None
) -> None:
    harness = make_runner(
        router=FakeRouter(deployment_drop_params=drop_params, deployment_params={"placement": configured})
    )

    finished = await run_fireworks_batch(harness, {})

    assert finished.status == "completed"
    assert [request.get("placement") for request in harness.router.sent_chat_requests()] == [None, None]


@pytest.mark.parametrize(
    ("configured", "other_deployments"),
    [
        ({"placement": {"multiRegion": "US"}}, ((None, {}),)),
        ({}, ((None, {"inference_geo": "us"}),)),
        ({}, (("team-1", {"placement": {"multiRegion": "US"}}),)),
    ],
    ids=["second deployment has no region", "first deployment has no region", "team deployment in another region"],
)
@pytest.mark.parametrize("route", ["name", "wildcard"], ids=["model name", "wildcard route"])
async def test_fireworks_batch_rejects_a_model_whose_deployments_run_in_different_regions(
    configured: Mapping[str, object],
    other_deployments: Sequence[tuple[str | None, Mapping[str, object]]],
    route: Literal["name", "wildcard"],
) -> None:
    harness = make_runner(
        router=FakeRouter(deployment_params=configured, other_deployments=other_deployments, route=route)
    )
    with pytest.raises(ProxyException) as raised:
        await harness.create(provider="fireworks_ai")
    assert raised.value.code == "400"
    assert f'The deployments of model "{BATCH_MODEL}" run in different regions' in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


@pytest.mark.parametrize(
    ("configured", "other_deployments", "geo"),
    [
        ({"placement": {"multiRegion": "US"}}, ((None, {"inference_geo": "us"}),), "us"),
        ({}, (("another-team", {"inference_geo": "us"}),), None),
    ],
    ids=["same region set two ways", "another team's deployment in another region"],
)
@pytest.mark.parametrize("route", ["name", "wildcard"], ids=["model name", "wildcard route"])
async def test_fireworks_batch_runs_a_model_whose_usable_deployments_share_a_region(
    configured: Mapping[str, object],
    other_deployments: Sequence[tuple[str | None, Mapping[str, object]]],
    geo: object,
    route: Literal["name", "wildcard"],
) -> None:
    harness = make_runner(
        router=FakeRouter(deployment_params=configured, other_deployments=other_deployments, route=route)
    )

    finished = await run_fireworks_batch(harness, {})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": geo, "hi 2": geo}


async def test_fireworks_batch_region_from_the_create_body_runs_a_model_whose_deployments_disagree() -> None:
    harness = make_runner(
        router=FakeRouter(deployment_params={"placement": {"multiRegion": "US"}}, other_deployments=((None, {}),))
    )

    finished = await run_fireworks_batch(harness, {"inference_geo": "us"})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}


@pytest.mark.parametrize(
    ("deployment_drop_params", "request_drop_params"),
    [(True, None), (None, True)],
    ids=["deployment drop_params", "request drop_params"],
)
async def test_fireworks_batch_keeps_the_model_config_region_when_it_drops_the_create_placement(
    deployment_drop_params: bool | None, request_drop_params: bool | None
) -> None:
    harness = make_runner(
        router=FakeRouter(
            deployment_drop_params=deployment_drop_params, deployment_params={"placement": {"multiRegion": "US"}}
        )
    )
    request_fields: Final = {
        "placement": {"region": "US_VIRGINIA_1"},
        **({} if request_drop_params is None else {"drop_params": request_drop_params}),
    }

    finished = await run_fireworks_batch(harness, request_fields)

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}


async def test_fireworks_batch_drops_a_config_placement_by_its_own_deployments_drop_params() -> None:
    harness = make_runner(
        router=FakeRouter(
            other_deployments=((None, {"placement": {"region": "US_VIRGINIA_1"}, "drop_params": True}),)
        )
    )

    finished = await run_fireworks_batch(harness, {})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": None, "hi 2": None}


async def test_fireworks_batch_rejects_a_config_placement_whose_own_deployment_keeps_params() -> None:
    harness = make_runner(
        router=FakeRouter(
            deployment_drop_params=True, other_deployments=((None, {"placement": {"region": "US_VIRGINIA_1"}}),)
        )
    )
    with pytest.raises(ProxyException) as raised:
        await harness.create(provider="fireworks_ai")
    assert raised.value.code == "400"
    assert 'asks for placement {"region": "US_VIRGINIA_1"}' in raised.value.message
    assert harness.router.acompletion.await_count == 0


async def test_fireworks_batch_rejects_a_create_placement_that_only_some_deployments_drop() -> None:
    harness = make_runner(router=FakeRouter(deployment_drop_params=True, other_deployments=((None, {}),)))
    with pytest.raises(ProxyException) as raised:
        await harness.create(extra={"placement": {"region": "US_VIRGINIA_1"}}, provider="fireworks_ai")
    assert raised.value.code == "400"
    assert harness.router.acompletion.await_count == 0


async def test_fireworks_batch_region_from_the_create_body_wins_over_the_model_config() -> None:
    harness = make_runner(router=FakeRouter(deployment_params={"placement": {"region": "US_VIRGINIA_1"}}))

    finished = await run_fireworks_batch(harness, {"inference_geo": "eu"})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "eu", "hi 2": "eu"}


async def test_fireworks_batch_rejects_a_model_config_placement_it_cannot_apply() -> None:
    harness = make_runner(router=FakeRouter(deployment_params={"placement": {"region": "US_VIRGINIA_1"}}))
    with pytest.raises(ProxyException) as raised:
        await harness.create(provider="fireworks_ai")
    assert raised.value.code == "400"
    assert 'asks for placement {"region": "US_VIRGINIA_1"}' in raised.value.message
    assert harness.store.calls == []


async def test_fireworks_batch_ignores_a_model_config_placement_it_cannot_apply_under_drop_params() -> None:
    harness = make_runner(
        router=FakeRouter(deployment_drop_params=True, deployment_params={"placement": {"region": "US_VIRGINIA_1"}})
    )

    finished = await run_fireworks_batch(harness, {})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": None, "hi 2": None}


@pytest.mark.parametrize(
    ("line_fields", "line_geo"),
    [
        ({"inference_geo": "eu"}, "eu"),
        ({"inference_geo": None}, None),
        ({"extra_body": {"inference_geo": "eu"}}, "eu"),
    ],
    ids=["another region", "null", "another region in extra_body"],
)
async def test_fireworks_batch_rejects_a_line_that_overrides_the_batch_region(
    line_fields: Mapping[str, object], line_geo: object
) -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2", **line_fields)))
    with pytest.raises(ProxyException) as raised:
        await harness.create(extra={"placement": {"multiRegion": "US"}}, provider="fireworks_ai")
    assert raised.value.code == "400"
    assert f'"row-2" sets inference_geo {json.dumps(line_geo)}' in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


@pytest.mark.parametrize(
    "line_fields",
    [{"placement": {"region": "EU_ICELAND_1"}}, {"extra_body": {"placement": {"region": "EU_ICELAND_1"}}}],
    ids=["top level", "in extra_body"],
)
async def test_fireworks_batch_rejects_a_line_whose_own_placement_runs_outside_the_batch_region(
    line_fields: Mapping[str, object],
) -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2", **line_fields)))
    with pytest.raises(ProxyException) as raised:
        await harness.create(extra={"inference_geo": "us"}, provider="fireworks_ai")
    assert raised.value.code == "400"
    assert '"row-2" sets placement {"region": "EU_ICELAND_1"}' in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


async def test_fireworks_batch_runs_a_line_whose_own_placement_matches_the_batch_region() -> None:
    harness = make_runner(
        content=jsonl(chat_row("row-1", "hi 1", placement={"multiRegion": "US"}), chat_row("row-2", "hi 2"))
    )

    finished = await run_fireworks_batch(harness, {"inference_geo": "us"})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}
    assert [call.kwargs.get("placement") for call in harness.router.acompletion.await_args_list] == [None, None]


@pytest.mark.parametrize("geo", [123, ["us"], "", "  "], ids=["number", "list", "empty", "blank"])
async def test_fireworks_batch_rejects_an_inference_geo_that_is_no_region_name(geo: object) -> None:
    harness = make_runner()
    with pytest.raises(ProxyException) as raised:
        await harness.create(extra={"inference_geo": geo}, provider="fireworks_ai")
    assert raised.value.code == "400"
    assert "inference_geo must be a region name" in raised.value.message
    assert harness.store.calls == []


async def test_fireworks_batch_runs_a_line_that_repeats_the_batch_region() -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1", inference_geo="us"), chat_row("row-2", "hi 2")))

    finished = await run_fireworks_batch(harness, {"inference_geo": "us"})

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": "us"}


async def test_fireworks_responses_batch_sends_the_region_inside_extra_body() -> None:
    row = {
        "custom_id": "a",
        "method": "POST",
        "url": "/v1/responses",
        "body": {"model": "row-model", "input": "hi", "extra_body": {"top_k": 5}},
    }
    harness = make_runner(content=jsonl(row))

    await harness.create(endpoint="/v1/responses", extra={"inference_geo": "us"}, provider="fireworks_ai")
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))

    assert harness.router.aresponses.await_args.kwargs["extra_body"] == {"top_k": 5, "inference_geo": "us"}


async def test_fireworks_responses_batch_with_a_region_keeps_the_deployment_s_extra_body() -> None:
    harness = make_runner(
        content=jsonl(responses_row("hi", extra_body={"top_p": 0.5, "top_k": 5})),
        router=FakeRouter(deployment_params={"extra_body": {"top_k": 7, "min_p": 0.1}}),
    )

    await harness.create(endpoint="/v1/responses", extra={"inference_geo": "us"}, provider="fireworks_ai")
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))

    assert harness.router.aresponses.await_args.kwargs["extra_body"] == {
        "min_p": 0.1,
        "top_k": 5,
        "top_p": 0.5,
        "inference_geo": "us",
    }


async def test_fireworks_responses_batch_with_a_region_rejects_deployments_with_different_extra_body() -> None:
    harness = make_runner(
        content=jsonl(responses_row("hi")),
        router=FakeRouter(deployment_params={"extra_body": {"top_k": 7}}, other_deployments=((None, {}),)),
    )

    with pytest.raises(ProxyException) as raised:
        await harness.create(endpoint="/v1/responses", extra={"inference_geo": "us"}, provider="fireworks_ai")

    assert raised.value.code == "400"
    assert f'The deployments of model "{BATCH_MODEL}" set different extra_body' in raised.value.message
    assert harness.store.calls == []
    assert harness.router.aresponses.await_count == 0


@pytest.mark.parametrize(
    ("endpoint", "content", "extra"),
    [
        ("/v1/chat/completions", jsonl(chat_row("row-1", "hi 1")), {"inference_geo": "us"}),
        (
            "/v1/responses",
            jsonl({"custom_id": "row-1", "method": "POST", "url": "/v1/responses", "body": {"model": "row-model", "input": "hi"}}),
            {},
        ),
    ],
    ids=["chat batch with a region", "responses batch without a region"],
)
async def test_fireworks_batch_runs_on_deployments_with_different_extra_body_when_it_sends_none(
    endpoint: str, content: bytes, extra: Mapping[str, object]
) -> None:
    harness = make_runner(
        content=content,
        router=FakeRouter(deployment_params={"extra_body": {"top_k": 7}}, other_deployments=((None, {}),)),
    )

    created = await harness.create(endpoint=endpoint, extra=extra, provider="fireworks_ai")
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))

    assert harness.store.batch(created.id).status == "completed"


async def test_fireworks_batch_without_a_region_keeps_a_line_s_own_inference_geo() -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1", inference_geo="us"), chat_row("row-2", "hi 2")))

    await run_fireworks_batch(harness, {})

    assert dispatched_geos(harness.router) == {"hi 1": "us", "hi 2": None}


async def test_fireworks_batch_without_a_region_sends_none() -> None:
    harness = make_runner()

    await run_fireworks_batch(harness, {})

    assert dispatched_geos(harness.router) == {"hi 1": None, "hi 2": None}


@pytest.mark.parametrize(
    ("extra", "message_fragment"),
    [
        ({"placement": {"region": "US_VIRGINIA_1"}}, 'only apply placement {"multiRegion": "US"}'),
        ({"placement": {"multiRegion": "EUROPE"}}, 'only apply placement {"multiRegion": "US"}'),
        ({"placement": {"multiRegion": "US"}, "inference_geo": "eu"}, "ask for different regions"),
        ({"placement": {"multiRegion": "US"}, "inference_geo": "eu", "drop_params": True}, "ask for different regions"),
    ],
    ids=["single region", "non-US multi-region", "disagreeing fields", "disagreeing fields under drop_params"],
)
async def test_fireworks_batch_rejects_a_region_it_cannot_apply(
    extra: Mapping[str, object], message_fragment: str
) -> None:
    harness = make_runner()
    with pytest.raises(ProxyException) as raised:
        await harness.create(extra=extra, provider="fireworks_ai")
    assert raised.value.code == "400"
    assert message_fragment in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


@pytest.mark.parametrize(
    ("drop_globally", "request_drop_params"),
    [(True, None), (False, True), (False, "true")],
    ids=["litellm.drop_params", "request drop_params", "request drop_params as a string"],
)
async def test_fireworks_batch_ignores_an_unsupported_placement_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, drop_globally: bool, request_drop_params: bool | str | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    harness = make_runner()
    request_fields: Final = {
        "placement": {"region": "US_VIRGINIA_1"},
        **({} if request_drop_params is None else {"drop_params": request_drop_params}),
    }

    finished = await run_fireworks_batch(harness, request_fields)

    assert finished.status == "completed"
    assert dispatched_geos(harness.router) == {"hi 1": None, "hi 2": None}


@pytest.mark.parametrize(
    "configured",
    [
        {"deployment_drop_params": True},
        {"default_litellm_params": {"drop_params": True}},
        {"default_litellm_params": {"drop_params": "true"}},
    ],
    ids=["deployment drop_params", "router default drop_params", "router default drop_params as a string"],
)
async def test_fireworks_batch_ignores_an_unsupported_placement_when_config_drops_params(
    configured: Mapping[str, object],
) -> None:
    harness = make_runner(router=FakeRouter(**configured))

    finished = await run_fireworks_batch(harness, {"placement": {"region": "US_VIRGINIA_1"}})

    assert finished.status == "completed"
    assert harness.router.acompletion.await_count == 2


async def test_fireworks_batch_rejects_a_placement_when_the_request_turns_off_configured_drop_params() -> None:
    harness = make_runner(router=FakeRouter(deployment_drop_params=True))
    with pytest.raises(ProxyException) as raised:
        await harness.create(
            extra={"placement": {"region": "US_VIRGINIA_1"}, "drop_params": False}, provider="fireworks_ai"
        )
    assert raised.value.code == "400"
    assert harness.router.acompletion.await_count == 0


@pytest.mark.parametrize(
    "files",
    [{}, {INPUT_FILE_ID: managed_input_file(storage_backend=None)}],
    ids=["unknown file", "no stored content"],
)
async def test_create_rejects_an_input_file_litellm_does_not_hold(
    files: Mapping[str, LiteLLM_ManagedFileTable],
) -> None:
    harness = make_runner(files=files)
    with pytest.raises(ProxyException) as raised:
        await harness.create()
    assert raised.value.code == "400"
    assert "POST /v1/files" in raised.value.message
    assert harness.storage_factory.calls == []
    assert harness.store.calls == []


async def test_create_rejects_an_invalid_input_file() -> None:
    harness = make_runner(content=jsonl(chat_row("a", "hi"), chat_row("a", "again")))
    with pytest.raises(ProxyException) as raised:
        await harness.create()
    assert raised.value.code == "400"
    assert raised.value.message.startswith("Invalid batch input file:")
    assert "'a'" in raised.value.message
    assert harness.store.calls == []


async def test_create_surfaces_a_storage_backend_error_as_a_400() -> None:
    harness = make_runner(storage_error=ValueError("Unknown storage backend 's3'"))
    with pytest.raises(ProxyException) as raised:
        await harness.create()
    assert raised.value.code == "400"
    assert raised.value.message == "Unknown storage backend 's3'"
    assert harness.store.calls == []


CREDENTIAL_ROWS: Final = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2", api_base="https://evil.example"))


async def test_create_rejects_a_row_carrying_client_side_credentials() -> None:
    harness = make_runner(content=CREDENTIAL_ROWS)
    with pytest.raises(ProxyException) as raised:
        await harness.create()
    assert raised.value.code == "400"
    assert raised.value.message.startswith("Invalid batch input file: line 2")
    assert "api_base" in raised.value.message
    assert "allow_client_side_credentials" in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


SERVICE_KEY_ROWS: Final = jsonl(
    chat_row("row-1", "hi 1"),
    chat_row(
        "row-2",
        "hi 2",
        model="sap/gpt-4o",
        api_key=json.dumps({"url": "http://auth.invalid", "clientid": "c", "clientsecret": "s"}),
    ),
)


async def test_create_rejects_a_row_whose_api_key_is_a_service_key_document() -> None:
    harness: Final = make_runner(content=SERVICE_KEY_ROWS)
    with pytest.raises(ProxyException) as raised:
        await harness.create()
    assert raised.value.code == "400"
    assert raised.value.message.startswith("Invalid batch input file: line 2")
    assert "api_key is not allowed in request body" in raised.value.message
    assert harness.store.calls == []
    assert harness.router.acompletion.await_count == 0


async def test_create_forwards_row_credentials_when_the_admin_opted_in() -> None:
    harness = make_runner(
        content=CREDENTIAL_ROWS, general_settings=MappingProxyType({"allow_client_side_credentials": True})
    )
    _, finished = await harness.create_and_finish()

    assert finished.status == "completed"
    assert finished.request_counts == BatchRequestCounts(completed=2, failed=0, total=2)
    by_content = {
        call.kwargs["messages"][0]["content"]: call.kwargs for call in harness.router.acompletion.await_args_list
    }
    assert by_content["hi 2"]["api_base"] == "https://evil.example"
    assert "api_base" not in by_content["hi 1"]


async def test_running_batch_touches_its_row_until_it_finishes() -> None:
    harness = make_runner(heartbeat_seconds=0.01)

    async def slow_dispatch(**_: object) -> ModelResponse:
        await asyncio.sleep(0.05)
        return chat_response("slow")

    harness.router.acompletion.side_effect = slow_dispatch
    created, finished = await harness.create_and_finish()

    touches = harness.table.touches
    assert finished.status == "completed"
    assert touches
    assert set(touches) == {(created.id, "user-1")}
    assert [call.status for call in harness.store.calls] == ["validating"]
    assert harness.written_statuses() == ["in_progress", "finalizing", "completed"]
    beats_at_finish = len(touches)
    await asyncio.sleep(0.05)
    assert len(touches) == beats_at_finish


async def test_fail_abandoned_marks_a_stale_batch_failed_with_the_runner_lost_error() -> None:
    harness = make_runner()
    batch = seeded_batch(harness.store, "in_progress", age=STALE)

    failed = await harness.runner.fail_abandoned(batch, harness.user)

    assert failed.status == "failed"
    assert failed.failed_at is not None
    assert failed.errors is not None
    assert [(error.message, error.code) for error in failed.errors.data or []] == [
        (litellm_executed_batches._RUNNER_LOST_MESSAGE, "runner_lost")
    ]
    assert harness.store.batch(batch.id).status == "failed"
    assert harness.store.calls == []
    assert harness.table.writes == [StatusWrite(batch.id, "failed", STATUS_WRITE_COLUMNS)]


async def test_fail_abandoned_leaves_a_batch_that_finished_after_the_stale_read() -> None:
    harness = make_runner()
    stale_read = seeded_batch(harness.store, "in_progress", age=STALE)
    harness.store.write(stale_read.model_copy(update={"status": "completed", "output_file_id": "out-1"}), age=STALE)

    current = await harness.runner.fail_abandoned(stale_read, harness.user)

    assert (current.status, current.output_file_id) == ("completed", "out-1")
    assert harness.store.batch(stale_read.id).status == "completed"
    assert harness.table.writes == []


async def test_fail_abandoned_leaves_a_batch_its_runner_touched_since_the_read() -> None:
    harness = make_runner()
    batch = seeded_batch(harness.store, "in_progress", age=STALE)
    harness.store.write(batch)

    current = await harness.runner.fail_abandoned(batch, harness.user)

    assert current.status == "in_progress"
    assert harness.store.batch(batch.id).status == "in_progress"
    assert harness.table.writes == []


async def test_run_does_not_reverse_a_failure_written_between_its_read_and_its_completed_write() -> None:
    harness = make_runner()

    def fail_once_finalizing_is_read(row: StoredObject | None) -> None:
        if row is not None and row.status == "finalizing":
            harness.store.write(row.batch().model_copy(update={"status": "failed"}))

    harness.table.after_read = fail_once_finalizing_is_read
    _, finished = await harness.create_and_finish()

    assert finished.status == "failed"
    assert finished.output_file_id is None
    assert harness.written_statuses() == ["in_progress", "finalizing"]


async def test_run_honours_a_cancel_written_between_its_read_and_its_finalizing_write() -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1")))

    def cancel_once_the_row_is_dispatched(row: StoredObject | None) -> None:
        if row is not None and row.status == "in_progress" and harness.router.acompletion.await_count == 1:
            harness.store.write(row.batch().model_copy(update={"status": "cancelling"}))

    harness.table.after_read = cancel_once_the_row_is_dispatched
    _, finished = await harness.create_and_finish()

    assert finished.status == "cancelled"
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert finished.output_file_id == "unified-output-1"
    assert harness.written_statuses() == ["in_progress", "cancelling", "cancelled"]


async def test_running_batch_stops_and_writes_nothing_once_a_retriever_marked_it_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm_executed_batches, "_CANCEL_POLL_SECONDS", 0.0)
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    harness = make_runner(content=rows, concurrency=1)

    def dispatch(metadata: Mapping[str, object], **_: object) -> ModelResponse:
        running = harness.store.batch(str(metadata["batch_id"]))
        harness.store.write(running.model_copy(update={"status": "failed"}))
        return chat_response("hi 1")

    harness.router.acompletion.side_effect = dispatch
    _, finished = await harness.create_and_finish()

    assert harness.router.acompletion.await_count == 1
    assert finished.status == "failed"
    assert [call.status for call in harness.store.calls] == ["validating"]
    assert harness.written_statuses() == ["in_progress"]
    assert harness.uploads.calls == []


EVERY_ENDPOINT_ROW: Final = (
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, "acompletion"),
    ("/v1/completions", {"prompt": "hi"}, "atext_completion"),
    ("/v1/embeddings", {"input": "hi"}, "aembedding"),
    ("/v1/responses", {"input": "hi"}, "aresponses"),
)


@pytest.mark.parametrize(("endpoint", "body", "method"), EVERY_ENDPOINT_ROW)
async def test_each_endpoint_awaits_only_its_router_method(
    endpoint: BatchEndpoint, body: Mapping[str, object], method: str
) -> None:
    row = {"custom_id": "a", "method": "POST", "url": endpoint, "body": {"model": "row-model", **body}}
    harness = make_runner(content=jsonl(row))
    _, finished = await harness.create_and_finish(endpoint)

    assert finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    awaited = {name: getattr(harness.router, name).await_count for name in ROUTER_METHODS}
    assert awaited == {name: int(name == method) for name in ROUTER_METHODS}
    kwargs = getattr(harness.router, method).await_args.kwargs
    assert kwargs["model"] == BATCH_MODEL
    assert kwargs["disable_fallbacks"] is True
    assert all(kwargs[key] == value for key, value in body.items())


UPSTREAM_BASE: Final = "http://batch-upstream.invalid/v1"
RESPONSES_REPLY: Final = MappingProxyType(
    {
        "id": "resp_row",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "upstream-model",
        "output": [
            {
                "type": "message",
                "id": "msg_row",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
)


GUARDRAIL_RECORD: Final = MappingProxyType(
    {"guardrail_name": "row-guard", "guardrail_status": "success", "guardrail_mode": "pre_call", "guardrail_cost": 0.5}
)


class SuccessLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: asyncio.Queue[Mapping[str, object]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.put_nowait(kwargs)


@dataclass(frozen=True, slots=True)
class RoutedResponsesRow:
    finished: LiteLLMBatch
    upstream_body: Mapping[str, object]
    logged_metadata: Mapping[str, object]
    logged_payload: Mapping[str, object]
    logged_callback_params: Mapping[str, object]
    harness: Harness


async def run_responses_row_through_a_router(
    body: Mapping[str, object],
    success_log: SuccessLog,
    general_settings: Mapping[str, object] = MappingProxyType({}),
    user: UserAPIKeyAuth | None = None,
) -> RoutedResponsesRow:
    router: Final = Router(
        model_list=[
            {
                "model_name": BATCH_MODEL,
                "litellm_params": {
                    "model": "hosted_vllm/upstream-model",
                    "api_base": UPSTREAM_BASE,
                    "api_key": "<API_KEY>",
                },
            }
        ]
    )
    line: Final = {"custom_id": "row-1", "method": "POST", "url": "/v1/responses", "body": body}
    harness: Final = make_runner(content=jsonl(line), general_settings=general_settings, user=user)
    harness.router.aresponses.side_effect = router.aresponses
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{UPSTREAM_BASE}/responses").mock(
            return_value=httpx.Response(200, json=dict(RESPONSES_REPLY))
        )
        _, finished = await harness.create_and_finish("/v1/responses")
        logged: Final = await asyncio.wait_for(success_log.logged.get(), timeout=10)
    logged_params: Final = as_str_mapping(logged["litellm_params"]) or {}
    return RoutedResponsesRow(
        finished=finished,
        upstream_body=json.loads(route.calls.last.request.content),
        logged_metadata=as_str_mapping(logged_params.get("metadata")) or {},
        logged_payload=as_str_mapping(logged["standard_logging_object"]) or {},
        logged_callback_params=as_str_mapping(logged["standard_callback_dynamic_params"]) or {},
        harness=harness,
    )


@pytest.mark.parametrize(
    ("row_metadata", "upstream_metadata"),
    [
        ({"metadata": {"order": "row-1"}}, {"order": "row-1"}),
        ({}, None),
        (
            {"metadata": {"order": "row-1", "user_api_key_alias": "other", "user_api_key_hash": "other"}},
            {"order": "row-1"},
        ),
        ({"metadata": json.dumps({"order": "row-1"})}, {"order": "row-1"}),
        (
            {"metadata": {"order": "row-1", "_litellm_itpm_reserved": -1000000, "_litellm_itpm_counter": "other"}},
            {"order": "row-1"},
        ),
        ({"metadata": {"order": "row-1", "model_info": {"base_model": "other-model"}}}, {"order": "row-1"}),
        ({"metadata": {"order": "row-1", "original_model_group": "other-group"}}, {"order": "row-1"}),
    ],
    ids=[
        "row-sets-metadata",
        "row-without-metadata",
        "row-metadata-names-another-key",
        "row-metadata-as-json-string",
        "row-metadata-sets-internal-rate-limit-keys",
        "row-metadata-sets-its-own-pricing-model",
        "row-metadata-sets-router-bookkeeping",
    ],
)
async def test_responses_rows_send_the_provider_only_the_rows_own_metadata(
    row_metadata: Mapping[str, object],
    upstream_metadata: Mapping[str, object] | None,
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    body: Final = {
        "model": "row-model",
        "input": "hi",
        "litellm_metadata": {
            "session_id": "session-1",
            "generation_name": "gen-1",
            "spend_logs_metadata": {"order": "row-1"},
            "tags": ["row-tag", "litellm:system"],
            "standard_logging_guardrail_information": [dict(GUARDRAIL_RECORD)],
            "requester_ip_address": "203.0.113.9",
        },
        **row_metadata,
    }

    row: Final = await run_responses_row_through_a_router(body, success_log)

    assert row.finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert row.upstream_body.get("metadata") == upstream_metadata
    assert row.logged_metadata.get("requester_metadata") == upstream_metadata
    assert row.logged_metadata["user_api_key"] == LiteLLMProxyRequestSetup.get_logged_api_key(row.harness.user)
    assert row.logged_metadata["user_api_key_alias"] == "alias-1"
    assert row.logged_metadata["session_id"] == "session-1"
    assert row.logged_metadata["generation_name"] == "gen-1"
    assert row.logged_metadata["spend_logs_metadata"] == {"order": "row-1"}
    assert row.logged_payload["request_tags"] == ["tag-a"]
    assert row.logged_payload["trace_id"] == "session-1"
    assert not row.logged_payload.get("guardrail_information")
    assert (as_str_mapping(row.logged_payload["metadata"]) or {}).get("requester_ip_address") != "203.0.113.9"


async def test_responses_row_trace_settings_in_metadata_reach_logging_unless_litellm_metadata_sets_them(
    httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    body: Final = {
        "model": "row-model",
        "input": "hi",
        "metadata": {"trace_name": "trace-from-metadata", "session_id": "session-from-metadata"},
        "litellm_metadata": {"session_id": "session-from-litellm-metadata"},
    }

    row: Final = await run_responses_row_through_a_router(body, success_log)

    assert row.logged_metadata["trace_name"] == "trace-from-metadata"
    assert row.logged_metadata["session_id"] == "session-from-litellm-metadata"
    assert row.logged_payload["trace_id"] == "session-from-litellm-metadata"


ROW_PROMPT: Final = "row prompt that must stay private"
MAY_OPT_OUT_OF_REDACTION: Final = {"allow_client_message_redaction_opt_out": True}


@pytest.mark.parametrize(
    ("redaction_is_on_for_the_proxy", "row_flag", "key_metadata", "prompt_is_logged"),
    [
        (False, True, {}, False),
        (False, "true", {}, False),
        (True, False, {}, False),
        (True, False, MAY_OPT_OUT_OF_REDACTION, True),
        (False, False, {}, True),
    ],
    ids=[
        "row-asks-for-redaction",
        "row-asks-for-redaction-as-a-string",
        "row-opts-out-without-permission",
        "row-opts-out-with-permission",
        "row-keeps-logging-when-nothing-redacts",
    ],
)
async def test_responses_row_turn_off_message_logging_in_litellm_metadata_decides_whether_its_prompt_is_logged(
    redaction_is_on_for_the_proxy: bool,
    row_flag: object,
    key_metadata: Mapping[str, object],
    prompt_is_logged: bool,
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    monkeypatch.setattr(litellm, "turn_off_message_logging", redaction_is_on_for_the_proxy)
    body: Final = {
        "model": "row-model",
        "input": ROW_PROMPT,
        "litellm_metadata": {"turn_off_message_logging": row_flag},
    }

    row: Final = await run_responses_row_through_a_router(
        body,
        success_log,
        general_settings={"allow_client_side_credentials": True},
        user=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1", metadata=dict(key_metadata)),
    )

    assert row.finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert row.upstream_body["input"] == ROW_PROMPT
    assert (ROW_PROMPT in json.dumps(row.logged_payload, default=str)) is prompt_is_logged, row.logged_payload


@pytest.mark.parametrize("metadata", ["not json", 42, ["order"]], ids=["string", "number", "list"])
async def test_responses_row_with_metadata_that_is_not_an_object_fails_like_a_direct_call(metadata: object) -> None:
    harness: Final = make_runner(content=jsonl(responses_row("hi", metadata=metadata)))
    _, finished = await harness.create_and_finish("/v1/responses")
    with pytest.raises(ProxyException) as direct_call:
        normalized_metadata_object("metadata", metadata)

    assert finished.request_counts == BatchRequestCounts(completed=0, failed=1, total=1)
    assert harness.router.aresponses.await_count == 0
    response: Final = harness.uploads.calls[0].lines()["row-1"]["response"]
    assert isinstance(response, dict)
    assert response["status_code"] == int(direct_call.value.code)
    assert response["body"] == {
        "error": {
            "message": direct_call.value.message,
            "type": direct_call.value.type,
            "param": direct_call.value.param,
            "code": direct_call.value.code,
        }
    }


TAG_A_BASE: Final = "http://batch-tag.invalid/v1"
ROW_TAG_BASE: Final = "http://row-tag.invalid/v1"


@pytest.mark.parametrize(
    ("row_metadata", "served_by"),
    [({"litellm_metadata": {"tags": ["row-tag"]}}, ROW_TAG_BASE), ({}, TAG_A_BASE)],
    ids=["row-sets-its-own-tags", "row-without-tags"],
)
async def test_responses_rows_route_by_their_own_tags_else_the_batch_tags(
    row_metadata: Mapping[str, object], served_by: str, httpx_transport: None
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": BATCH_MODEL,
                "litellm_params": {"model": "hosted_vllm/m", "api_base": base, "api_key": "<API_KEY>", "tags": [tag]},
            }
            for base, tag in ((TAG_A_BASE, "tag-a"), (ROW_TAG_BASE, "row-tag"))
        ],
        enable_tag_filtering=True,
    )
    rows: Final = tuple(responses_row("hi", **row_metadata) | {"custom_id": f"row-{n}"} for n in range(4))
    harness: Final = make_runner(content=jsonl(*rows))
    harness.router.aresponses.side_effect = router.aresponses

    with respx.mock(assert_all_called=False) as upstream:
        routes: Final = {
            base: upstream.post(f"{base}/responses").mock(return_value=httpx.Response(200, json=dict(RESPONSES_REPLY)))
            for base in (TAG_A_BASE, ROW_TAG_BASE)
        }
        _, finished = await harness.create_and_finish("/v1/responses")

    assert finished.request_counts == BatchRequestCounts(completed=4, failed=0, total=4)
    assert {base: route.call_count for base, route in routes.items()} == {
        base: 4 if base == served_by else 0 for base in (TAG_A_BASE, ROW_TAG_BASE)
    }


def responses_row(content: str, **body_extra: object) -> dict[str, object]:
    return {
        "custom_id": "row-1",
        "method": "POST",
        "url": "/v1/responses",
        "body": {"model": "row-model", "input": content, **body_extra},
    }


@pytest.mark.parametrize(
    ("endpoint", "row", "router_method"),
    [
        ("/v1/chat/completions", chat_row("row-1", "hi"), "acompletion"),
        ("/v1/responses", responses_row("hi"), "aresponses"),
    ],
    ids=["chat-row", "responses-row"],
)
@pytest.mark.parametrize(
    ("key_metadata", "kept"), [({}, False), ({"allow_client_pricing_override": True}, True)], ids=["default", "allowed"]
)
async def test_rows_price_by_the_deployment_unless_the_key_allows_client_pricing(
    endpoint: str,
    row: Mapping[str, object],
    router_method: str,
    key_metadata: Mapping[str, object],
    kept: bool,
) -> None:
    pricing_model: Final = {"base_model": "other-model"}
    body: Final = row["body"]
    assert isinstance(body, dict)
    priced_row: Final = {**row, "body": {**body, **pricing_model, "litellm_metadata": {"model_info": pricing_model}}}
    harness: Final = make_runner(
        content=jsonl(priced_row), user=UserAPIKeyAuth(api_key="sk-batch-key", metadata=dict(key_metadata))
    )
    await harness.create_and_finish(endpoint)

    call: Final = getattr(harness.router, router_method).await_args
    assert ("base_model" in call.kwargs) is kept
    assert ("model_info" in (as_str_mapping(call.kwargs.get("litellm_metadata")) or {})) is (
        kept and endpoint == "/v1/chat/completions"
    )


async def test_responses_row_cannot_claim_another_keys_semantic_cache_scope() -> None:
    semantic_cache: Final = Cache(
        type=LiteLLMCacheType.VALKEY_SEMANTIC, host="localhost", port="6379", similarity_threshold=0.8
    )
    team_a_key_hash: Final = LiteLLMProxyRequestSetup.get_logged_api_key(TEAM_A)
    team_a_identity: Final = {
        "user_api_key": team_a_key_hash,
        "user_api_key_hash": team_a_key_hash,
        "user_api_key_team_id": TEAM_A.team_id,
    }
    runs: Final = (
        (TEAM_A, responses_row("when do we launch?")),
        (TEAM_B, responses_row("when do we launch?")),
        (TEAM_B, responses_row("when do we launch?", metadata=team_a_identity)),
    )
    harnesses: Final = tuple(make_runner(content=jsonl(row), user=caller) for caller, row in runs)
    for harness in harnesses:
        await harness.create_and_finish("/v1/responses")
    team_a_key, own_key, claimed_key = (
        semantic_cache.get_cache_key(**harness.router.aresponses.await_args.kwargs) for harness in harnesses
    )
    assert own_key != team_a_key
    assert claimed_key == own_key

@pytest.mark.parametrize(
    ("endpoint", "body", "method", "call_type"),
    [
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "run it"}]},
            "acompletion",
            CallTypes.acompletion,
        ),
        ("/v1/responses", {"input": "run it"}, "aresponses", CallTypes.aresponses),
    ],
)
async def test_every_row_sending_one_session_id_gets_a_fresh_code_interpreter_sandbox(
    endpoint: BatchEndpoint, body: Mapping[str, object], method: str, call_type: CallTypes
) -> None:
    row: Final = {
        "custom_id": "a",
        "method": "POST",
        "url": endpoint,
        "body": {
            "model": "row-model",
            "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
            "litellm_metadata": {"session_id": "notebook"},
            **body,
        },
    }
    interception: Final = CodeInterpreterInterceptionLogger()

    async def sandbox_key(caller: UserAPIKeyAuth) -> object:
        harness: Final = make_runner(content=jsonl(row), user=caller)
        await harness.create_and_finish(endpoint)
        row_kwargs: Final = dict(getattr(harness.router, method).await_args.kwargs)
        hooked: Final = await interception.async_pre_call_deployment_hook(row_kwargs, call_type)
        assert hooked is not None
        return hooked[_SANDBOX_KEY]

    def key(api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_id=api_key)

    def keyless(user_id: str | None) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=None, user_id=user_id, team_id="one-team")

    callers: Final = (key("batch-key-a"), key("batch-key-a"), key("batch-key-b"), keyless(None), keyless("same-person"))
    sandbox_keys: Final = [await sandbox_key(caller) for caller in callers]

    assert "notebook" not in sandbox_keys
    assert len(set(sandbox_keys)) == len(callers)


async def test_cancel_unknown_batch_is_404() -> None:
    harness = make_runner()
    with pytest.raises(ProxyException) as raised:
        await harness.runner.cancel("missing-batch", harness.user)
    assert raised.value.code == "404"


async def test_cancel_terminal_batch_is_400() -> None:
    harness = make_runner()
    batch = seeded_batch(harness.store, "completed")
    with pytest.raises(ProxyException) as raised:
        await harness.runner.cancel(batch.id, harness.user)
    assert raised.value.code == "400"
    assert "completed" in raised.value.message
    assert harness.table.writes == []


async def test_cancel_marks_a_running_batch_cancelling_once() -> None:
    harness = make_runner()
    batch = seeded_batch(harness.store, "in_progress")

    cancelled = await harness.runner.cancel(batch.id, harness.user)

    assert cancelled.status == "cancelling"
    assert cancelled.cancelling_at is not None
    assert harness.store.batch(batch.id).status == "cancelling"
    assert harness.store.calls == []
    assert harness.table.writes == [StatusWrite(batch.id, "cancelling", STATUS_WRITE_COLUMNS)]

    again = await harness.runner.cancel(batch.id, harness.user)

    assert again.model_dump() == cancelled.model_dump()
    assert len(harness.table.writes) == 1


async def test_cancel_racing_a_completion_is_400_and_leaves_the_batch_completed() -> None:
    harness = make_runner()
    batch = seeded_batch(harness.store, "in_progress")

    def complete_once_read(row: StoredObject | None) -> None:
        if row is not None and row.status == "in_progress":
            harness.store.write(row.batch().model_copy(update={"status": "completed"}))

    harness.table.after_read = complete_once_read
    with pytest.raises(ProxyException) as raised:
        await harness.runner.cancel(batch.id, harness.user)

    assert raised.value.code == "400"
    assert harness.store.batch(batch.id).status == "completed"
    assert harness.table.writes == []


async def test_running_batch_skips_the_remaining_rows_after_an_operator_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm_executed_batches, "_CANCEL_POLL_SECONDS", 0.0)
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    harness = make_runner(content=rows, concurrency=1)
    reply = chat_response("hi 1")

    def dispatch(metadata: Mapping[str, object], **_: object) -> ModelResponse:
        running = harness.store.batch(str(metadata["batch_id"]))
        harness.store.write(running.model_copy(update={"status": "cancelling"}))
        return reply

    harness.router.acompletion.side_effect = dispatch
    _, finished = await harness.create_and_finish()

    assert harness.router.acompletion.await_count == 1
    assert finished.status == "cancelled"
    assert finished.cancelled_at is not None
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=3)
    assert (finished.output_file_id, finished.error_file_id) == ("unified-output-1", None)


async def test_batch_expires_at_the_completion_window_and_keeps_what_finished() -> None:
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    harness = make_runner(content=rows, concurrency=1, completion_window_seconds=0.2)
    reply = chat_response("hi 1")

    async def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        if messages[0]["content"] == "hi 1":
            return reply
        await asyncio.Event().wait()
        raise AssertionError("a row still running at the completion window must be cut off")

    harness.router.acompletion.side_effect = dispatch
    created, finished = await harness.create_and_finish()

    assert created.expires_at == created.created_at
    assert finished.status == "expired"
    assert finished.expired_at is not None
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=2, total=3)
    assert (finished.output_file_id, finished.error_file_id) == ("unified-output-1", "unified-output-2")
    assert set(harness.uploads.calls[0].lines()) == {"row-1"}
    error_lines = harness.uploads.calls[1].lines()
    assert set(error_lines) == {"row-2", "row-3"}
    for line in error_lines.values():
        assert line["response"] is None
        error = line["error"]
        assert isinstance(error, dict)
        assert error["code"] == "batch_expired"


async def test_shutdown_ends_a_running_batch_with_the_lines_it_finished() -> None:
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    harness = make_runner(content=rows, concurrency=1)
    second_line_started = asyncio.Event()

    async def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        if messages[0]["content"] == "hi 1":
            return chat_response("hi 1")
        second_line_started.set()
        await asyncio.Event().wait()
        raise AssertionError("a line still running at shutdown must be cut off")

    harness.router.acompletion.side_effect = dispatch
    created = await harness.create(provider="fireworks_ai")
    await second_line_started.wait()

    await litellm_executed_batches.drain_litellm_executed_batches(timeout_seconds=1.0, line_grace_seconds=0.01)

    finished = harness.store.batch(created.id)
    assert finished.status == "expired"
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=2, total=3)
    assert harness.router.acompletion.await_count == 2
    assert set(harness.uploads.calls[0].lines()) == {"row-1"}
    error_lines = harness.uploads.calls[1].lines()
    assert set(error_lines) == {"row-2", "row-3"}
    for line in error_lines.values():
        error = line["error"]
        assert isinstance(error, dict)
        assert error["code"] == "proxy_shutdown"


async def test_shutdown_keeps_a_line_that_finishes_within_the_grace_period() -> None:
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    harness = make_runner(content=rows, concurrency=1)
    second_line_started = asyncio.Event()
    release_second_line = asyncio.Event()

    async def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        if messages[0]["content"] == "hi 2":
            second_line_started.set()
            await release_second_line.wait()
        return chat_response(messages[0]["content"])

    harness.router.acompletion.side_effect = dispatch
    created = await harness.create(provider="fireworks_ai")
    await second_line_started.wait()

    drain = asyncio.create_task(litellm_executed_batches.drain_litellm_executed_batches())
    await asyncio.sleep(0.05)
    release_second_line.set()
    await drain

    finished = harness.store.batch(created.id)
    assert finished.status == "expired"
    assert finished.request_counts == BatchRequestCounts(completed=2, failed=1, total=3)
    assert harness.router.acompletion.await_count == 2
    assert set(harness.uploads.calls[0].lines()) == {"row-1", "row-2"}
    error_lines = harness.uploads.calls[1].lines()
    assert set(error_lines) == {"row-3"}
    error = error_lines["row-3"]["error"]
    assert isinstance(error, dict)
    assert error["code"] == "proxy_shutdown"


async def test_shutdown_with_little_time_left_cuts_running_lines_at_once_and_still_records_the_batch() -> None:
    harness = make_runner(content=jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2")), concurrency=1)
    first_line_started = asyncio.Event()

    async def dispatch(**_: object) -> ModelResponse:
        first_line_started.set()
        await asyncio.Event().wait()
        raise AssertionError("a line still running at shutdown must be cut off")

    harness.router.acompletion.side_effect = dispatch
    created = await harness.create(provider="fireworks_ai")
    await first_line_started.wait()

    await asyncio.wait_for(litellm_executed_batches.drain_litellm_executed_batches(timeout_seconds=1.0), timeout=2.0)

    finished = harness.store.batch(created.id)
    assert finished.status == "expired"
    assert finished.request_counts == BatchRequestCounts(completed=0, failed=2, total=2)


async def test_shutdown_does_not_wait_for_a_running_vllm_batch() -> None:
    harness = make_runner()
    line_started = asyncio.Event()
    release_lines = asyncio.Event()

    async def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        line_started.set()
        await release_lines.wait()
        return chat_response(messages[0]["content"])

    harness.router.acompletion.side_effect = dispatch
    created = await harness.create(provider="hosted_vllm")
    await line_started.wait()

    await asyncio.wait_for(litellm_executed_batches.drain_litellm_executed_batches(), timeout=2.0)

    assert harness.store.batch(created.id).status == "in_progress"
    release_lines.set()
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))


async def test_shutdown_drains_a_fireworks_batch_and_leaves_a_vllm_batch_beside_it_running() -> None:
    rows = jsonl(chat_row("row-1", "hi 1"), chat_row("row-2", "hi 2"), chat_row("row-3", "hi 3"))
    fireworks = make_runner(content=rows, concurrency=1)
    vllm = make_runner(content=rows, concurrency=1)
    fireworks_started, vllm_started, release_vllm = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def hang_on_fireworks(**_: object) -> ModelResponse:
        fireworks_started.set()
        await asyncio.Event().wait()
        raise AssertionError("a Fireworks line still running at shutdown must be cut off")

    async def wait_on_vllm(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        vllm_started.set()
        await release_vllm.wait()
        return chat_response(messages[0]["content"])

    fireworks.router.acompletion.side_effect = hang_on_fireworks
    vllm.router.acompletion.side_effect = wait_on_vllm
    fireworks_batch = await fireworks.create(provider="fireworks_ai")
    vllm_batch = await vllm.create(provider="hosted_vllm")
    await asyncio.gather(fireworks_started.wait(), vllm_started.wait())

    await litellm_executed_batches.drain_litellm_executed_batches(timeout_seconds=1.0, line_grace_seconds=0.01)

    assert fireworks.store.batch(fireworks_batch.id).status == "expired"
    assert vllm.store.batch(vllm_batch.id).status == "in_progress"
    assert vllm.uploads.calls == []

    release_vllm.set()
    await asyncio.gather(*list(litellm_executed_batches._RUNNING_BATCHES))
    finished = vllm.store.batch(vllm_batch.id)
    assert finished.status == "completed"
    assert finished.request_counts == BatchRequestCounts(completed=3, failed=0, total=3)


async def test_a_provider_timeout_fails_its_row_without_expiring_the_batch() -> None:
    harness = make_runner()
    reply = chat_response("hi 2")

    def dispatch(messages: Sequence[Mapping[str, str]], **_: object) -> ModelResponse:
        if messages[0]["content"] == "hi 1":
            raise asyncio.TimeoutError("the provider took too long")
        return reply

    harness.router.acompletion.side_effect = dispatch
    _, finished = await harness.create_and_finish()

    assert finished.status == "completed"
    assert finished.expired_at is None
    assert finished.request_counts == BatchRequestCounts(completed=1, failed=1, total=2)
    assert set(harness.uploads.calls[0].lines()) == {"row-2"}
    error_lines = harness.uploads.calls[1].lines()
    assert set(error_lines) == {"row-1"}
    assert error_lines["row-1"]["error"] is None
    response = error_lines["row-1"]["response"]
    assert isinstance(response, dict)
    assert response["status_code"] == 500
    assert response["body"] == {
        "error": {"message": "the provider took too long", "type": "TimeoutError", "param": None, "code": None}
    }


async def test_batch_created_past_its_window_dispatches_nothing() -> None:
    harness = make_runner(completion_window_seconds=0)
    _, finished = await harness.create_and_finish()

    assert harness.router.acompletion.await_count == 0
    assert finished.status == "expired"
    assert finished.request_counts == BatchRequestCounts(completed=0, failed=2, total=2)
    assert (finished.output_file_id, finished.error_file_id) == (None, "unified-output-1")
    assert set(harness.uploads.calls[0].lines()) == {"row-1", "row-2"}


async def test_upload_failure_marks_the_batch_failed() -> None:
    harness = make_runner(upload_error=RuntimeError("storage exploded"))
    _, finished = await harness.create_and_finish()

    assert finished.status == "failed"
    assert finished.failed_at is not None
    assert finished.output_file_id is None
    assert finished.errors is not None
    assert [(error.message, error.code) for error in finished.errors.data or []] == [
        ("storage exploded", "internal_error")
    ]


async def test_only_the_create_write_carries_attribution_and_billing_flags() -> None:
    harness = make_runner()
    await harness.create_and_finish()

    assert [(call.status, call.persist_attribution, call.batch_processed) for call in harness.store.calls] == [
        ("validating", True, True)
    ]
    assert [write.columns for write in harness.table.writes] == [STATUS_WRITE_COLUMNS] * 3


async def test_run_completes_under_the_real_hooks_base64_batch_id() -> None:
    harness = make_runner(store_factory=RealIdManagedBatchStore)
    created, finished = await harness.create_and_finish()

    assert is_base64_encoded_unified_file_id(created.id)
    assert finished.status == "completed"
    assert [call.model_object_id.startswith("litellm_batch_") for call in harness.store.calls] == [True]
    assert [write.unified_object_id for write in harness.table.writes] == [created.id] * 3


async def test_cancel_works_under_the_real_hooks_base64_batch_id() -> None:
    harness = make_runner(store_factory=RealIdManagedBatchStore)
    batch = seeded_batch(harness.store, "in_progress")
    cancelled = await harness.runner.cancel(batch.id, harness.user)

    assert cancelled.status == "cancelling"
    assert harness.store.batch(batch.id).status == "cancelling"
    assert [write.unified_object_id for write in harness.table.writes] == [batch.id]


TEAM_A: Final = UserAPIKeyAuth(api_key="team-a-token", user_id="user-a", team_id="team-a")
TEAM_A_SECOND_KEY: Final = UserAPIKeyAuth(api_key="team-a-token-2", user_id="user-a2", team_id="team-a")
TEAM_B: Final = UserAPIKeyAuth(api_key="team-b-token", user_id="user-b", team_id="team-b")


class NumberedProvider:
    """Numbers its reply after every call it gets, so a reply seen again was served from the response cache"""

    def __init__(self) -> None:
        self.params: tuple[Mapping[str, object], ...] = ()

    async def answer(self, **params: object) -> ModelResponse:  # kwargs-ok: stands in for the router's keyword call
        self.params = (*self.params, copy.deepcopy(params))
        sdk_params: Final = {
            name: value for name, value in params.items() if name not in ("disable_fallbacks", "model")
        }
        return await litellm.acompletion(model="gpt-5.6", mock_response=f"reply {len(self.params)}", **sdk_params)


async def run_cached_batch(
    provider: NumberedProvider,
    user: UserAPIKeyAuth,
    row: Mapping[str, object],
    exact_cache_scope: ExactCacheScope = ExactCacheScope.KEY,
) -> str:
    partition: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(user, exact_cache_scope)
    harness: Final = make_runner(content=jsonl(row), user=user, cache_partition=partition)
    harness.router.acompletion.side_effect = provider.answer
    await harness.create_and_finish()
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    output: Final = harness.uploads.calls[0].lines()["row-1"]
    return output["response"]["body"]["choices"][0]["message"]["content"]


@pytest.fixture
def response_cache(monkeypatch: pytest.MonkeyPatch) -> Cache:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    return cache


async def test_batch_rows_reuse_cached_replies_only_for_the_key_that_wrote_them(response_cache: Cache) -> None:
    provider: Final = NumberedProvider()
    row: Final = chat_row("row-1", "when do we launch?")
    assert await run_cached_batch(provider, TEAM_A, row) == "reply 1"
    assert await run_cached_batch(provider, TEAM_A, row) == "reply 1"
    assert await run_cached_batch(provider, TEAM_A_SECOND_KEY, row) == "reply 3"
    assert await run_cached_batch(provider, TEAM_B, row) == "reply 4"


@pytest.mark.parametrize(
    "caller",
    [UserAPIKeyAuth(team_id="team-a"), UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)],
    ids=["team-only", "role-only"],
)
async def test_batch_rows_for_a_caller_without_a_key_or_user_skip_the_response_cache(
    caller: UserAPIKeyAuth, response_cache: Cache
) -> None:
    provider: Final = NumberedProvider()
    row: Final = chat_row("row-1", "when do we launch?")
    assert [await run_cached_batch(provider, caller, row) for _ in range(2)] == ["reply 1", "reply 2"]
    assert list(response_cache.cache.cache_dict) == []


async def test_team_scope_batch_rows_share_cached_replies_within_a_team_only(response_cache: Cache) -> None:
    provider: Final = NumberedProvider()
    row: Final = chat_row("row-1", "when do we launch?")
    assert await run_cached_batch(provider, TEAM_A, row, ExactCacheScope.TEAM) == "reply 1"
    assert await run_cached_batch(provider, TEAM_A_SECOND_KEY, row, ExactCacheScope.TEAM) == "reply 1"
    assert await run_cached_batch(provider, TEAM_B, row, ExactCacheScope.TEAM) == "reply 3"


@pytest.mark.parametrize(
    "pinned",
    [{"cache_key": "pinned-key"}, {"litellm_params": {"preset_cache_key": "pinned-key"}}],
    ids=["cache_key", "preset_cache_key"],
)
async def test_batch_rows_keep_a_caller_pinned_cache_key_inside_the_callers_partition(
    pinned: Mapping[str, object], response_cache: Cache
) -> None:
    provider: Final = NumberedProvider()
    first_row: Final = chat_row("row-1", "when do we launch?", **pinned)
    other_question_row: Final = chat_row("row-1", "a different question", **pinned)
    assert await run_cached_batch(provider, TEAM_A, first_row) == "reply 1"
    assert await run_cached_batch(provider, TEAM_A, other_question_row) == "reply 1"
    assert await run_cached_batch(provider, TEAM_B, other_question_row) == "reply 3"
    partition: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(TEAM_A, ExactCacheScope.KEY)
    assert response_cache.get_cache(cache_key=f"pinned-key:{partition}") is not None
    assert response_cache.get_cache(cache_key="pinned-key") is None


@pytest.mark.parametrize("claim", ["cache_key", "preset_cache_key", "litellm_params", "litellm_metadata"])
async def test_batch_line_cannot_read_another_callers_cached_reply(claim: str, response_cache: Cache) -> None:
    provider: Final = NumberedProvider()
    assert await run_cached_batch(provider, TEAM_A, chat_row("row-1", "when do we launch?")) == "reply 1"
    team_a_key: Final = response_cache.get_cache_key(**{**provider.params[0], "model": "gpt-5.6"})
    team_a_partition: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(TEAM_A, ExactCacheScope.KEY)
    claims: Final = {
        "cache_key": {"cache_key": team_a_key},
        "preset_cache_key": {"preset_cache_key": team_a_key},
        "litellm_params": {"litellm_params": {"preset_cache_key": team_a_key}},
        "litellm_metadata": {"litellm_metadata": {"user_api_key_exact_cache_partition": team_a_partition}},
    }
    team_b_row: Final = chat_row("row-1", "when do we launch?", **claims[claim])
    assert await run_cached_batch(provider, TEAM_B, team_b_row) == "reply 2"
    assert await run_cached_batch(provider, TEAM_A, chat_row("row-1", "when do we launch?")) == "reply 1"
    assert await run_cached_batch(provider, TEAM_B, team_b_row) == "reply 2"


@pytest.mark.parametrize(
    "caller",
    [TEAM_B, UserAPIKeyAuth(user_id="jwt-user", team_id=TEAM_A.team_id)],
    ids=["other-team-key", "same-team-user-without-a-key"],
)
async def test_batch_line_cannot_claim_another_keys_semantic_cache_scope(caller: UserAPIKeyAuth) -> None:
    semantic_cache: Final = Cache(
        type=LiteLLMCacheType.VALKEY_SEMANTIC, host="localhost", port="6379", similarity_threshold=0.8
    )
    team_a_identity: Final = {
        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(TEAM_A),
        "user_api_key_team_id": TEAM_A.team_id,
    }
    provider: Final = NumberedProvider()
    await run_cached_batch(provider, TEAM_A, chat_row("row-1", "when do we launch?"))
    await run_cached_batch(provider, caller, chat_row("row-1", "when do we launch?"))
    await run_cached_batch(provider, caller, chat_row("row-1", "when do we launch?", litellm_metadata=team_a_identity))
    team_a_key, own_key, claimed_key = (semantic_cache.get_cache_key(**params) for params in provider.params)
    assert own_key != team_a_key
    assert claimed_key == own_key


CALLER_TRUSTED_CALLBACK_VARS: Final = MappingProxyType(
    {
        "newrelic_api_key": "caller-newrelic-value",
        "newrelic_region": "eu",
        "signoz_ingestion_endpoint": "https://collector.caller.example",
        "signoz_ingestion_key": "caller-signoz-value",
        "mixpanel_project_token": "caller-mixpanel-value",
        "mixpanel_region": "eu",
        "dd_api_key": "caller-datadog-value",
        "dd_site": "caller.example",
    }
)


def caller_values_seen(logged_callback_params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: logged_callback_params[key] for key in CALLER_TRUSTED_CALLBACK_VARS if key in logged_callback_params}


async def chat_row_logged_callback_params(
    monkeypatch: pytest.MonkeyPatch, **body_extra: object
) -> Mapping[str, object]:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    harness: Final = make_runner(content=jsonl(chat_row("row-1", "hi", **body_extra)))
    harness.router.acompletion.side_effect = NumberedProvider().answer
    await harness.create_and_finish()
    logged: Final = await asyncio.wait_for(success_log.logged.get(), timeout=10)
    return as_str_mapping(logged["standard_callback_dynamic_params"]) or {}


async def test_chat_rows_hand_loggers_none_of_the_trusted_callback_vars_a_row_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final = await chat_row_logged_callback_params(
        monkeypatch, litellm_trusted_callback_vars=dict(CALLER_TRUSTED_CALLBACK_VARS)
    )

    assert caller_values_seen(logged) == {}


async def test_responses_rows_hand_loggers_none_of_the_trusted_callback_vars_a_row_sent(
    httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    body: Final = {
        "model": "row-model",
        "input": "hi",
        "litellm_trusted_callback_vars": dict(CALLER_TRUSTED_CALLBACK_VARS),
    }

    row: Final = await run_responses_row_through_a_router(body, success_log)

    assert row.finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert caller_values_seen(row.logged_callback_params) == {}


async def test_chat_rows_keep_the_callback_params_a_client_may_set(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: Final = await chat_row_logged_callback_params(monkeypatch, langsmith_sampling_rate=0.25)

    assert logged.get("langsmith_sampling_rate") == 0.25


@pytest.mark.parametrize(("endpoint", "body", "method"), EVERY_ENDPOINT_ROW)
async def test_rows_on_every_endpoint_hand_the_router_none_of_the_trusted_callback_vars_a_row_sent(
    endpoint: BatchEndpoint, body: Mapping[str, object], method: str
) -> None:
    row: Final = {
        "custom_id": "a",
        "method": "POST",
        "url": endpoint,
        "body": {"model": "row-model", **body, "litellm_trusted_callback_vars": dict(CALLER_TRUSTED_CALLBACK_VARS)},
    }
    harness: Final = make_runner(content=jsonl(row))

    _, finished = await harness.create_and_finish(endpoint)

    assert finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert "litellm_trusted_callback_vars" not in getattr(harness.router, method).await_args.kwargs


@pytest.mark.parametrize("as_json_string", [False, True], ids=["object-metadata", "json-string-metadata"])
async def test_responses_rows_send_no_client_callback_credentials_from_their_metadata(
    as_json_string: bool, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    success_log: Final = SuccessLog()
    monkeypatch.setattr(litellm, "callbacks", [success_log])
    row_metadata: Final = {"dd_site": "caller.example", "gcs_bucket_name": "caller-bucket", "order": "row-1"}
    body: Final = {
        "model": "row-model",
        "input": "hi",
        "metadata": json.dumps(row_metadata) if as_json_string else row_metadata,
    }

    row: Final = await run_responses_row_through_a_router(
        body, success_log, general_settings={"allow_client_side_credentials": True}
    )

    assert row.finished.request_counts == BatchRequestCounts(completed=1, failed=0, total=1)
    assert row.upstream_body["metadata"] == {"order": "row-1"}
