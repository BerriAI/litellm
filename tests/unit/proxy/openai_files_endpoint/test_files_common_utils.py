import json
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

from litellm import Router
from litellm.constants import MANAGED_OBJECT_STALENESS_CUTOFF_DAYS
from litellm.llms.base_llm.batches.transformation import BATCH_OUTPUT_URI_HIDDEN_PARAM
from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.openai_files_endpoints.common_utils import (
    apply_team_provider_credentials,
    apply_unified_file_ids,
    batch_charged_under_any_id,
    batch_cost_already_charged,
    configured_drop_params,
    canonical_provider_file_id,
    encode_file_id_with_model,
    get_credentials_for_model,
    is_litellm_executed_batch,
    managed_batch_counterpart_id,
    map_raw_file_ids_to_unified,
    model_names_served_for_provider,
    provider_file_id_spellings,
    router_default_drop_params,
)
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.utils import InternalUsageCache, handle_exception_on_proxy
from litellm.types.utils import LiteLLMBatch

_RAW_MODEL_WITH_PROMPT: Final = "opus-4.6 Please summarize my medical records\nPatient has diabetes"


def test_get_credentials_for_model_rejects_an_unknown_model_without_persisting_the_raw_model():
    llm_router: Final = MagicMock()
    llm_router.get_deployment_credentials_with_provider.return_value = None

    with pytest.raises(ProxyModelNotFoundError) as raised:
        get_credentials_for_model(
            llm_router=llm_router, model_id=_RAW_MODEL_WITH_PROMPT, operation_context="file upload"
        )

    assert (raised.value.status_code, handle_exception_on_proxy(raised.value).code) == (400, "400")
    assert _RAW_MODEL_WITH_PROMPT in raised.value.detail["error"]
    assert raised.value.retryable_with_model_read_through is False
    assert raised.value.spend_log_error_message.startswith("file upload: ")
    assert "medical records" not in raised.value.spend_log_error_message


def _batch(input_file_id, output_file_id, error_file_id) -> LiteLLMBatch:
    return LiteLLMBatch(
        id="batch-1",
        completion_window="24h",
        created_at=1234567890,
        endpoint="/v1/chat/completions",
        input_file_id=input_file_id,
        object="batch",
        status="cancelled",
        output_file_id=output_file_id,
        error_file_id=error_file_id,
    )


@pytest.mark.asyncio
async def test_map_raw_file_ids_to_unified_empty_ids_skips_db():
    prisma_client = MagicMock()

    assert await map_raw_file_ids_to_unified(frozenset(), prisma_client) == {}

    prisma_client.db.litellm_managedfiletable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_map_raw_file_ids_to_unified_no_prisma_client_returns_empty():
    assert await map_raw_file_ids_to_unified(frozenset({"file-raw-1"}), None) == {}


@pytest.mark.asyncio
async def test_map_raw_file_ids_to_unified_bulk_queries_and_filters_to_requested_ids():
    row_a = MagicMock(
        unified_file_id="unified-a",
        flat_model_file_ids=["file-raw-a", "file-raw-other"],
    )
    row_b = MagicMock(unified_file_id="unified-b", flat_model_file_ids=["file-raw-b"])
    prisma_client = MagicMock()
    prisma_client.db.litellm_managedfiletable.find_many = AsyncMock(return_value=[row_a, row_b])

    mapping = await map_raw_file_ids_to_unified(
        frozenset({"file-raw-b", "file-raw-a", "file-raw-missing"}), prisma_client
    )

    prisma_client.db.litellm_managedfiletable.find_many.assert_awaited_once_with(
        where={"flat_model_file_ids": {"hasSome": ["file-raw-a", "file-raw-b", "file-raw-missing"]}}
    )
    assert dict(mapping) == {"file-raw-a": "unified-a", "file-raw-b": "unified-b"}


def test_apply_unified_file_ids_swaps_only_mapped_ids():
    batch = _batch(input_file_id="file-raw-in", output_file_id="file-raw-out", error_file_id=None)

    apply_unified_file_ids(batch, MappingProxyType({"file-raw-out": "unified-out"}))

    assert batch.input_file_id == "file-raw-in"
    assert batch.output_file_id == "unified-out"
    assert batch.error_file_id is None


def test_apply_unified_file_ids_swaps_all_three_ids():
    batch = _batch(
        input_file_id="file-raw-in",
        output_file_id="file-raw-out",
        error_file_id="file-raw-err",
    )

    apply_unified_file_ids(
        batch,
        MappingProxyType(
            {
                "file-raw-in": "unified-in",
                "file-raw-out": "unified-out",
                "file-raw-err": "unified-err",
            }
        ),
    )

    assert (batch.input_file_id, batch.output_file_id, batch.error_file_id) == (
        "unified-in",
        "unified-out",
        "unified-err",
    )


class _FakeScheduler:
    def __init__(self, job):
        self._job = job

    def get_job(self, job_id):
        assert job_id == "check_batch_cost_job"
        return self._job


class _FakePoller:
    def __init__(self, confirmed):
        self.batch_processed_support_confirmed = confirmed

    def check_batch_cost(self):
        return None


def _job_for(poller):
    if poller is None:
        return None
    job = MagicMock()
    job.func = poller.check_batch_cost
    return job


@pytest.mark.parametrize(
    "polling_enabled, job, expected",
    [
        (True, _job_for(_FakePoller(confirmed=True)), True),
        (True, _job_for(_FakePoller(confirmed=False)), False),
        (True, None, False),
        (False, _job_for(_FakePoller(confirmed=True)), False),
    ],
    ids=[
        "poller-running-and-column-confirmed",
        "poller-running-but-column-unconfirmed",
        "job-absent-enterprise-import-failed",
        "polling-disabled-by-config",
    ],
)
def test_batch_cost_poller_is_active(monkeypatch, polling_enabled, job, expected):
    import litellm.constants
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy.openai_files_endpoints.common_utils import (
        batch_cost_poller_is_active,
    )

    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", polling_enabled, raising=False)
    monkeypatch.setattr(proxy_server_module, "scheduler", _FakeScheduler(job), raising=False)

    assert batch_cost_poller_is_active() is expected


def test_batch_cost_poller_is_active_is_false_when_no_scheduler_exists(monkeypatch):
    import litellm.constants
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy.openai_files_endpoints.common_utils import (
        batch_cost_poller_is_active,
    )

    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", True, raising=False)
    monkeypatch.setattr(proxy_server_module, "scheduler", None, raising=False)

    assert batch_cost_poller_is_active() is False


class _OneUnmanagedBatchRowTable:
    def __init__(self, input_file_id: str, batch_processed: bool, status: str, created_at: datetime):
        self.row = MagicMock()
        self.row.unified_object_id = "8823717160934178816"
        self.row.file_purpose = "batch"
        self.row.batch_processed = batch_processed
        self.row.status = status
        self.row.created_at = created_at
        self.row.file_object = LiteLLMBatch(
            id="8823717160934178816",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id=input_file_id,
            object="batch",
            status="validating",
        ).model_dump_json()

    def _matches(self, where: Mapping[str, object]) -> bool:
        return all(getattr(self.row, key) == value for key, value in where.items())

    async def find_first(self, *, where: Mapping[str, object]) -> object:
        return self.row if self._matches(where) else None


_GEMINI_BATCH_INPUT: Final = "gs://bucket/batches/publishers/google/models/gemini-3.5-flash-lite/batch.jsonl"
_MANAGED_GEMINI_BATCH_INPUT: Final = (
    "gs://bucket/litellm-vertex-files/publishers/google/models/gemini-3.5-flash-lite/74b61828-9191-4d80-addb-5a0f9ab0ec6a"
)
_GEMINI_MODEL: Final = "vertex_ai/gemini-3.5-flash-lite"
_BEDROCK_BATCH_INPUT: Final = (
    "s3://bucket/litellm-bedrock-files-us.anthropic.claude-sonnet-4-6-74b61828-9191-4d80-addb-5a0f9ab0ec6a.jsonl"
)
_BEDROCK_MODEL: Final = "bedrock/us.anthropic.claude-sonnet-4-6"
_PAST_THE_STALE_CUTOFF: Final = timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS, hours=1)
_JUST_BEFORE_THE_STALE_CUTOFF: Final = timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS, hours=-1)


def _unmanaged_batch_poller_setup(
    monkeypatch,
    *,
    track_unmanaged_batch_cost: bool,
    input_file_id: str,
    batch_processed: bool,
    deployed_model: str,
    status: str = "validating",
    deployment_params: Mapping[str, str] = MappingProxyType({}),
    age: timedelta = timedelta(0),
) -> tuple[MagicMock, _OneUnmanagedBatchRowTable]:
    import litellm.constants
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm_enterprise.proxy.common_utils.check_batch_cost import CheckBatchCost

    table: Final = _OneUnmanagedBatchRowTable(
        input_file_id, batch_processed, status, created_at=datetime.now(timezone.utc) - age
    )
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable = table
    poller: Final = CheckBatchCost(
        proxy_logging_obj=MagicMock(),
        prisma_client=prisma_client,
        llm_router=Router(
            model_list=[
                {
                    "model_name": deployed_model.split("/", 1)[1],
                    "litellm_params": {"model": deployed_model, **deployment_params},
                    "model_info": {"id": "batch-deployment"},
                }
            ]
        ),
        track_unmanaged_batch_cost=track_unmanaged_batch_cost,
    )
    poller.batch_processed_support_confirmed = True
    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", True, raising=False)
    monkeypatch.setattr(proxy_server_module, "scheduler", _FakeScheduler(_job_for(poller)), raising=False)
    return prisma_client, table


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "track_unmanaged_batch_cost",
        "input_file_id",
        "batch_processed",
        "status",
        "age",
        "deployed_model",
        "poller_owns_it",
    ),
    (
        (True, _BEDROCK_BATCH_INPUT, False, "validating", timedelta(0), _BEDROCK_MODEL, True),
        (True, _BEDROCK_BATCH_INPUT, True, "complete", timedelta(0), _BEDROCK_MODEL, False),
        (False, _BEDROCK_BATCH_INPUT, False, "validating", timedelta(0), _BEDROCK_MODEL, False),
        (True, _BEDROCK_BATCH_INPUT, False, "stale_expired", timedelta(0), _BEDROCK_MODEL, False),
        (True, _BEDROCK_BATCH_INPUT, False, "validating", timedelta(0), "bedrock/us.amazon.nova-lite-v1:0", False),
        (True, "file-abc-123", False, "validating", timedelta(0), _BEDROCK_MODEL, False),
        (True, _BEDROCK_BATCH_INPUT, False, "validating", _PAST_THE_STALE_CUTOFF, _BEDROCK_MODEL, False),
        (True, _BEDROCK_BATCH_INPUT, False, "completed", _PAST_THE_STALE_CUTOFF, _BEDROCK_MODEL, True),
        (True, _BEDROCK_BATCH_INPUT, False, "validating", _JUST_BEFORE_THE_STALE_CUTOFF, _BEDROCK_MODEL, True),
    ),
    ids=(
        "tracked_and_routable",
        "already_retired_by_the_poller",
        "unmanaged_tracking_off",
        "given_up_by_the_poller",
        "no_deployment_for_its_model",
        "no_model_in_its_input_file",
        "old_and_unfinished_so_the_stale_cleanup_expires_it",
        "old_with_a_terminal_saved_status",
        "young_and_unfinished",
    ),
)
async def test_the_cost_poller_owns_an_unmanaged_batch_it_can_route_and_has_not_retired_or_given_up_on(
    monkeypatch, track_unmanaged_batch_cost, input_file_id, batch_processed, status, age, deployed_model, poller_owns_it
):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bucket")
    monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
    prisma_client, _ = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=track_unmanaged_batch_cost,
        input_file_id=input_file_id,
        batch_processed=batch_processed,
        status=status,
        deployed_model=deployed_model,
        age=age,
    )

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is poller_owns_it


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_file_id", "files_bucket_name", "poller_owns_it"),
    (
        (_MANAGED_GEMINI_BATCH_INPUT, "bucket", True),
        (_MANAGED_GEMINI_BATCH_INPUT, "bucket/team-a", False),
        (_GEMINI_BATCH_INPUT, "bucket", False),
        (_MANAGED_GEMINI_BATCH_INPUT, "other-bucket", False),
        (_MANAGED_GEMINI_BATCH_INPUT, None, False),
    ),
    ids=(
        "uploaded_through_litellm_to_the_files_bucket",
        "outside_the_files_bucket_folder",
        "outside_the_litellm_files_folder",
        "in_another_bucket",
        "no_files_bucket_configured",
    ),
)
async def test_the_cost_poller_owns_a_vertex_batch_only_when_it_can_read_the_output(
    monkeypatch, input_file_id, files_bucket_name, poller_owns_it
):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    monkeypatch.delenv("GCS_BATCH_BUCKET_NAME", raising=False)
    if files_bucket_name is None:
        monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
    else:
        monkeypatch.setenv("GCS_BUCKET_NAME", files_bucket_name)
    prisma_client, _ = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=True,
        input_file_id=input_file_id,
        batch_processed=False,
        deployed_model=_GEMINI_MODEL,
    )

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is poller_owns_it


_BEDROCK_BATCH_INPUT_IN_THE_ENV_BUCKET: Final = _BEDROCK_BATCH_INPUT.replace("s3://bucket/", "s3://bucket-x/")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "output_bucket_env", "poller_owns_it"),
    (
        ({"s3_bucket_name": "bucket-y"}, None, False),
        ({"s3_bucket_name": "bucket-y", "s3_output_bucket_name": "bucket-out"}, None, False),
        ({"s3_bucket_name": "bucket-x/team-a"}, None, False),
        ({"s3_bucket_name": "bucket-x"}, None, True),
        ({}, None, True),
        ({"s3_bucket_name": "bucket-y"}, "bucket-y", True),
        ({"s3_bucket_name": "bucket-y", "s3_output_bucket_name": "bucket-out"}, "bucket-out", True),
    ),
    ids=(
        "output_next_to_an_input_outside_the_deployment_bucket",
        "deployment_output_bucket_a_raw_create_never_writes_to",
        "output_outside_the_deployment_bucket_folder",
        "output_next_to_an_input_in_the_deployment_bucket",
        "output_next_to_an_input_in_the_env_bucket_the_deployment_reads",
        "env_output_bucket_the_deployment_reads_as_its_files_bucket",
        "env_output_bucket_the_deployment_reads_as_its_output_bucket",
    ),
)
async def test_the_cost_poller_owns_a_bedrock_batch_only_when_it_can_read_where_the_create_wrote_the_output(
    monkeypatch, deployment_params, output_bucket_env, poller_owns_it
):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bucket-x")
    if output_bucket_env is None:
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
    else:
        monkeypatch.setenv("AWS_S3_OUTPUT_BUCKET_NAME", output_bucket_env)
    prisma_client, _ = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=True,
        input_file_id=_BEDROCK_BATCH_INPUT_IN_THE_ENV_BUCKET,
        batch_processed=False,
        deployed_model=_BEDROCK_MODEL,
        deployment_params=deployment_params,
    )

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is poller_owns_it


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_output_uri", "output_bucket_env", "poller_owns_it"),
    (
        ("s3://request-out/litellm-batch-outputs/job-1/", None, False),
        ("s3://bucket-x/litellm-batch-outputs/job-1/", "request-out", True),
        (None, None, True),
        (None, "request-out", False),
    ),
    ids=(
        "stored_output_in_a_bucket_the_deployment_does_not_read",
        "stored_output_in_the_deployment_bucket_whatever_the_env_says",
        "no_stored_output_predicts_it_next_to_the_input",
        "no_stored_output_predicts_it_in_the_env_output_bucket",
    ),
)
async def test_the_cost_poller_judges_a_bedrock_batch_by_the_output_location_its_create_stored(
    monkeypatch, stored_output_uri, output_bucket_env, poller_owns_it
):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bucket-x")
    if output_bucket_env is None:
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
    else:
        monkeypatch.setenv("AWS_S3_OUTPUT_BUCKET_NAME", output_bucket_env)
    prisma_client, table = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=True,
        input_file_id=_BEDROCK_BATCH_INPUT_IN_THE_ENV_BUCKET,
        batch_processed=False,
        deployed_model=_BEDROCK_MODEL,
        deployment_params={"s3_bucket_name": "bucket-x", "s3_output_bucket_name": "deploy-out"},
    )
    if stored_output_uri is not None:
        table.row.file_object = json.dumps(
            {**json.loads(table.row.file_object), BATCH_OUTPUT_URI_HIDDEN_PARAM: stored_output_uri}
        )

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is poller_owns_it


def _row_without_a_stored_batch(table: _OneUnmanagedBatchRowTable) -> None:
    table.row.file_object = None


def _unreadable_row(table: _OneUnmanagedBatchRowTable) -> None:
    table.find_first = AsyncMock(side_effect=RuntimeError("database unavailable"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "break_the_row",
    (_row_without_a_stored_batch, _unreadable_row),
    ids=("row_without_a_stored_batch", "unreadable_row"),
)
async def test_no_cost_poller_owns_an_unmanaged_batch_whose_row_it_cannot_read(monkeypatch, break_the_row):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    prisma_client, table = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=True,
        input_file_id=_BEDROCK_BATCH_INPUT,
        batch_processed=False,
        deployed_model=_BEDROCK_MODEL,
    )
    break_the_row(table)

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is False


@pytest.mark.asyncio
async def test_a_retrieve_reads_no_batch_row_when_unmanaged_tracking_is_off(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    prisma_client, table = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=False,
        input_file_id=_BEDROCK_BATCH_INPUT,
        batch_processed=False,
        deployed_model=_BEDROCK_MODEL,
    )
    table.find_first = AsyncMock(side_effect=table.find_first)

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is False
    table.find_first.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_cost_poller_owns_an_unmanaged_batch_when_polling_is_off(monkeypatch):
    import litellm.constants
    from litellm.proxy.openai_files_endpoints.common_utils import batch_cost_poller_owns_unmanaged_batch

    prisma_client, _ = _unmanaged_batch_poller_setup(
        monkeypatch,
        track_unmanaged_batch_cost=True,
        input_file_id=_BEDROCK_BATCH_INPUT,
        batch_processed=False,
        deployed_model=_BEDROCK_MODEL,
    )
    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", False, raising=False)

    assert await batch_cost_poller_owns_unmanaged_batch("8823717160934178816", prisma_client) is False


class _UnreadableTable:
    async def find_first(self, *, where: Mapping[str, object]) -> object:
        raise RuntimeError("database unavailable")

    async def count(self, *, where: Mapping[str, object]) -> int:
        raise RuntimeError("database unavailable")


def _unreadable_database() -> MagicMock:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable = _UnreadableTable()
    prisma_client.db.litellm_spendlogs = _UnreadableTable()
    return prisma_client


_BEDROCK_BATCH_ARN: Final = "arn:aws:bedrock:us-west-2:123456789012:model-invocation-job/k8o4"


@pytest.mark.asyncio
@pytest.mark.parametrize("database", (_unreadable_database, lambda: None), ids=("unreadable", "absent"))
async def test_a_retrieve_bills_the_batch_when_it_cannot_read_who_already_billed_it(
    database: Callable[[], MagicMock | None],
):
    model_encoded_id: Final = encode_file_id_with_model(_BEDROCK_BATCH_ARN, "nova-batch", id_type="batch")

    assert await managed_batch_counterpart_id(_BEDROCK_BATCH_ARN, False, database()) is None
    assert await batch_cost_already_charged(_BEDROCK_BATCH_ARN, (model_encoded_id,), database()) is False


def _looked_up_cost_row_ids(count: AsyncMock) -> tuple[object, ...]:
    return tuple(
        chain.from_iterable(call.kwargs["where"]["AND"][1]["request_id"]["in"] for call in count.await_args_list)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_batch_id", "looked_up_id_count"),
    ((_BEDROCK_BATCH_ARN, 3), (_BEDROCK_BATCH_ARN + "x" * 4096, 1)),
    ids=("provider_sized_id", "oversized_id"),
)
async def test_a_retrieve_searches_model_encoded_ids_only_for_a_provider_sized_batch_id(
    raw_batch_id: str, looked_up_id_count: int
):
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_spendlogs.count = AsyncMock(return_value=0)

    charged: Final = await batch_charged_under_any_id(
        raw_batch_id, None, ("nova-batch", "nova-batch-deployment"), prisma_client
    )

    assert charged is False
    assert len(_looked_up_cost_row_ids(prisma_client.db.litellm_spendlogs.count)) == looked_up_id_count


@pytest.mark.parametrize(
    ("provider", "model_names"),
    (
        ("bedrock", {"nova-batch", "nova-deployment", "team-nova-internal", "team-nova", "team-nova-deployment"}),
        ("openai", {"gpt-4o", "gpt-4o-deployment"}),
        (
            None,
            {
                "gpt-4o",
                "gpt-4o-deployment",
                "nova-batch",
                "nova-deployment",
                "team-nova-internal",
                "team-nova",
                "team-nova-deployment",
            },
        ),
    ),
    ids=("bedrock", "openai", "unknown_provider"),
)
def test_a_raw_batch_read_looks_up_every_model_group_and_deployment_that_could_have_created_it(
    provider: str | None, model_names: set[str]
):
    router: Final = Router(
        model_list=[
            {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}, "model_info": {"id": "gpt-4o-deployment"}},
            {
                "model_name": "nova-batch",
                "litellm_params": {"model": "bedrock/us.amazon.nova-lite-v1:0"},
                "model_info": {"id": "nova-deployment"},
            },
            {
                "model_name": "team-nova-internal",
                "litellm_params": {"model": "us.amazon.nova-lite-v1:0", "custom_llm_provider": "bedrock"},
                "model_info": {"id": "team-nova-deployment", "team_id": "team-a", "team_public_model_name": "team-nova"},
            },
        ]
    )

    assert model_names_served_for_provider(router, provider) == model_names


def test_a_raw_batch_read_without_a_router_has_no_model_groups_to_look_up():
    assert model_names_served_for_provider(None, None) == frozenset()


def _completed_batch() -> LiteLLMBatch:
    return LiteLLMBatch(
        id="batch-done",
        completion_window="24h",
        created_at=1234567890,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status="completed",
        output_file_id="file-out",
    )


async def _run_update(monkeypatch, poller_active: bool) -> dict:
    import litellm.proxy.openai_files_endpoints.common_utils as cu

    monkeypatch.setattr(cu, "batch_cost_poller_is_active", lambda: poller_active)
    monkeypatch.setattr(cu, "ensure_batch_response_managed_file_ids", AsyncMock())

    prisma_client = MagicMock()
    update_mock = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update = update_mock

    db_batch_object = MagicMock()
    db_batch_object.status = "in_progress"

    await cu.update_batch_in_database(
        batch_id="unified-batch-id",
        unified_batch_id="unified-batch-id",
        response=_completed_batch(),
        managed_files_obj=MagicMock(),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
        db_batch_object=db_batch_object,
        operation="retrieve",
    )

    assert update_mock.await_count == 1
    return update_mock.await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_retrieving_a_completed_batch_leaves_batch_processed_to_the_cost_poller(monkeypatch):
    data = await _run_update(monkeypatch, poller_active=True)

    assert "batch_processed" not in data
    assert data["status"] == "complete"


@pytest.mark.asyncio
async def test_retrieving_a_completed_batch_still_marks_processed_without_a_cost_poller(monkeypatch):
    data = await _run_update(monkeypatch, poller_active=False)

    assert data["batch_processed"] is True
    assert data["status"] == "complete"


def test_batch_cost_poller_is_active_is_false_when_the_job_has_no_bound_poller(monkeypatch):
    import litellm.constants
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy.openai_files_endpoints.common_utils import (
        batch_cost_poller_is_active,
    )

    def unbound_check_batch_cost():
        return None

    job = MagicMock()
    job.func = unbound_check_batch_cost

    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", True, raising=False)
    monkeypatch.setattr(proxy_server_module, "scheduler", _FakeScheduler(job), raising=False)

    assert batch_cost_poller_is_active() is False


def test_batch_cost_poller_is_active_is_false_when_get_job_raises(monkeypatch):
    import litellm.constants
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy.openai_files_endpoints.common_utils import (
        batch_cost_poller_is_active,
    )

    class _ExplodingScheduler:
        def get_job(self, job_id):
            raise RuntimeError("scheduler not started")

    monkeypatch.setattr(litellm.constants, "PROXY_BATCH_POLLING_ENABLED", True, raising=False)
    monkeypatch.setattr(proxy_server_module, "scheduler", _ExplodingScheduler(), raising=False)

    assert batch_cost_poller_is_active() is False


@pytest.mark.asyncio
async def test_retrieving_a_batch_whose_status_is_unchanged_writes_nothing(monkeypatch):
    import litellm.proxy.openai_files_endpoints.common_utils as cu

    monkeypatch.setattr(cu, "batch_cost_poller_is_active", lambda: False)
    monkeypatch.setattr(cu, "ensure_batch_response_managed_file_ids", AsyncMock())

    prisma_client = MagicMock()
    update_mock = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update = update_mock

    db_batch_object = MagicMock()
    db_batch_object.status = "completed"

    await cu.update_batch_in_database(
        batch_id="unified-batch-id",
        unified_batch_id="unified-batch-id",
        response=_completed_batch(),
        managed_files_obj=MagicMock(),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
        db_batch_object=db_batch_object,
        operation="retrieve",
    )

    update_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_batch_in_database_is_a_noop_for_unmanaged_batches(monkeypatch):
    import litellm.proxy.openai_files_endpoints.common_utils as cu

    prisma_client = MagicMock()
    update_mock = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update = update_mock

    await cu.update_batch_in_database(
        batch_id="batch-raw-xyz",
        unified_batch_id=False,
        response=_completed_batch(),
        managed_files_obj=MagicMock(),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
        operation="retrieve",
    )

    update_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_caller_s_accounting_decision_wins_over_a_later_poller_transition(monkeypatch):
    import litellm.proxy.openai_files_endpoints.common_utils as cu

    monkeypatch.setattr(cu, "batch_cost_poller_is_active", lambda: True)
    monkeypatch.setattr(cu, "ensure_batch_response_managed_file_ids", AsyncMock())

    prisma_client = MagicMock()
    update_mock = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update = update_mock
    db_batch_object = MagicMock()
    db_batch_object.status = "in_progress"

    await cu.update_batch_in_database(
        batch_id="unified-batch-id",
        unified_batch_id="unified-batch-id",
        response=_completed_batch(),
        managed_files_obj=MagicMock(),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
        db_batch_object=db_batch_object,
        operation="retrieve",
        poller_owns_accounting=False,
    )

    data = update_mock.await_args.kwargs["data"]
    assert data["batch_processed"] is True
    assert data["status"] == "complete"


@pytest.mark.asyncio
async def test_a_caller_that_handed_off_accounting_still_leaves_the_marker_alone(monkeypatch):
    import litellm.proxy.openai_files_endpoints.common_utils as cu

    monkeypatch.setattr(cu, "batch_cost_poller_is_active", lambda: False)
    monkeypatch.setattr(cu, "ensure_batch_response_managed_file_ids", AsyncMock())

    prisma_client = MagicMock()
    update_mock = AsyncMock()
    prisma_client.db.litellm_managedobjecttable.update = update_mock
    db_batch_object = MagicMock()
    db_batch_object.status = "in_progress"

    await cu.update_batch_in_database(
        batch_id="unified-batch-id",
        unified_batch_id="unified-batch-id",
        response=_completed_batch(),
        managed_files_obj=MagicMock(),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
        db_batch_object=db_batch_object,
        operation="retrieve",
        poller_owns_accounting=True,
    )

    data = update_mock.await_args.kwargs["data"]
    assert "batch_processed" not in data
    assert data["status"] == "complete"


# =========================================================================== #
# add_internal_model_credentials - the snapshot that lets a completed
# batch's output file be read, and therefore its cost be recorded
# =========================================================================== #


def test_add_internal_model_credentials_attaches_an_immutable_snapshot():
    """Cost accounting for a completed batch reads its output file, and Bedrock resolves
    that bucket only from this snapshot. It must be immutable so nothing downstream can
    redirect the bucket that managed file ids are validated against."""
    from litellm.proxy.openai_files_endpoints.common_utils import (
        add_internal_model_credentials,
    )

    router = MagicMock()
    router.get_deployment_credentials_with_provider = MagicMock(
        return_value={"s3_bucket_name": "configured-bucket", "aws_region_name": "us-east-1"}
    )
    data = {"batch_id": "unified-batch-id"}

    add_internal_model_credentials(data=data, llm_router=router, model_id="deployment-1")

    snapshot = data["_litellm_internal_model_credentials"]
    assert snapshot["s3_bucket_name"] == "configured-bucket"
    assert isinstance(snapshot, MappingProxyType)
    with pytest.raises(TypeError):
        snapshot["s3_bucket_name"] = "attacker-bucket"
    router.get_deployment_credentials_with_provider.assert_called_once_with(model_id="deployment-1")


@pytest.mark.parametrize(
    "model_id, credentials",
    [(None, {"s3_bucket_name": "b"}), ("deployment-1", None)],
    ids=["no-model-id", "deployment-has-no-credentials"],
)
def test_add_internal_model_credentials_is_a_noop_without_a_resolvable_deployment(model_id, credentials):
    """An unroutable batch must be left alone rather than given an empty snapshot, which
    would look like a configured bucket of nothing."""
    from litellm.proxy.openai_files_endpoints.common_utils import (
        add_internal_model_credentials,
    )

    router = MagicMock()
    router.get_deployment_credentials_with_provider = MagicMock(return_value=credentials)
    data = {"batch_id": "unified-batch-id"}

    add_internal_model_credentials(data=data, llm_router=router, model_id=model_id)

    assert "_litellm_internal_model_credentials" not in data


def test_add_internal_model_credentials_survives_a_failing_deployment_lookup():
    """The snapshot only enables cost accounting, so a batch whose deployment no longer
    resolves, which happens when a model group is removed while batches are in flight,
    must still be retrievable rather than failing the request on the lookup."""
    from litellm.proxy.openai_files_endpoints.common_utils import (
        add_internal_model_credentials,
    )

    router = MagicMock()
    router.get_deployment_credentials_with_provider = MagicMock(side_effect=KeyError("deployment-gone"))
    data = {"batch_id": "unified-batch-id"}

    add_internal_model_credentials(data=data, llm_router=router, model_id="deployment-gone")

    assert data == {"batch_id": "unified-batch-id"}


from openai.types.batch import BatchRequestCounts

from litellm.proxy.openai_files_endpoints.common_utils import (
    _completed_batch_safe_to_retire,
)


def _completed_batch_for_retire(
    output_file_id: str | None, counts: BatchRequestCounts | None = None
) -> LiteLLMBatch:
    kwargs = dict(
        id="batch-1",
        completion_window="24h",
        created_at=1234567890,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status="completed",
        output_file_id=output_file_id,
        error_file_id=None,
    )
    if counts is not None:
        kwargs["request_counts"] = counts
    return LiteLLMBatch(**kwargs)


class TestCompletedBatchSafeToRetire:
    """A completed batch is only safe to retire from cost recovery once its output
    file has arrived or the provider proves it enumerated a positive total of
    request lines and none succeeded (#37713, LIT-6360)."""

    def test_output_file_present_is_safe(self):
        assert _completed_batch_safe_to_retire(_completed_batch_for_retire("file-out")) is True

    def test_no_output_and_synthesized_zero_counts_is_not_safe(self):
        counts = BatchRequestCounts(total=0, completed=0, failed=0)
        assert _completed_batch_safe_to_retire(_completed_batch_for_retire(None, counts)) is False

    def test_no_output_but_successful_lines_is_not_safe(self):
        counts = BatchRequestCounts(total=100, completed=100, failed=0)
        assert _completed_batch_safe_to_retire(_completed_batch_for_retire(None, counts)) is False

    def test_no_output_and_all_lines_failed_is_safe(self):
        counts = BatchRequestCounts(total=100, completed=0, failed=100)
        assert _completed_batch_safe_to_retire(_completed_batch_for_retire(None, counts)) is True

    def test_no_output_and_unknown_counts_is_not_safe(self):
        assert _completed_batch_safe_to_retire(_completed_batch_for_retire(None)) is False


@pytest.mark.parametrize(
    "decoded_unified_batch_id, executed",
    [
        ("litellm_proxy;model_id:my-vllm;llm_batch_id:litellm_batch_0123abcd", True),
        ("litellm_proxy;model_id:my-vllm;llm_batch_id:batch_0123abcd", False),
        ("litellm_proxy;model_id:my-vllm;generic_response_id:resp_0123abcd", False),
        ("litellm_proxy;model_id:my-vllm;llm_output_file_id:file-0123abcd", False),
        ("batch_0123abcd", False),
    ],
)
def test_is_litellm_executed_batch_reads_the_llm_batch_id_prefix(decoded_unified_batch_id: str, executed: bool):
    assert is_litellm_executed_batch(decoded_unified_batch_id) is executed


def _managed_files_hook(prisma_client: MagicMock) -> _PROXY_LiteLLMManagedFiles:
    return _PROXY_LiteLLMManagedFiles(internal_usage_cache=InternalUsageCache(DualCache()), prisma_client=prisma_client)


def _managed_object_prisma(db_batch_object: MagicMock | None) -> MagicMock:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(return_value=db_batch_object)
    prisma_client.db.litellm_managedobjecttable.update = AsyncMock()
    return prisma_client


@pytest.mark.asyncio
async def test_a_batch_read_from_the_database_hides_the_output_location_its_create_stored():
    from litellm.proxy.openai_files_endpoints.common_utils import get_batch_from_database

    stored_row: Final = MagicMock(
        unified_object_id="batch_test123",
        status="completed",
        file_object={
            "id": "batch_test123",
            "object": "batch",
            "status": "completed",
            "endpoint": "/v1/chat/completions",
            "input_file_id": "file-test123",
            "completion_window": "24h",
            "created_at": 1234567890,
            BATCH_OUTPUT_URI_HIDDEN_PARAM: "s3://request-out/litellm-batch-outputs/job-1/",
        },
    )
    prisma_client: Final = _managed_object_prisma(stored_row)

    _, response_batch = await get_batch_from_database(
        batch_id="batch_test123",
        unified_batch_id="litellm_proxy:test_unified_batch",
        managed_files_obj=_managed_files_hook(prisma_client),
        prisma_client=prisma_client,
        verbose_proxy_logger=MagicMock(),
    )

    assert response_batch is not None
    assert response_batch.input_file_id == "file-test123"
    assert BATCH_OUTPUT_URI_HIDDEN_PARAM not in response_batch.model_dump()


@pytest.mark.asyncio
async def test_batch_status_sync_from_provider_to_database(caplog: pytest.LogCaptureFixture):
    import json
    import logging

    from litellm.proxy.openai_files_endpoints.common_utils import (
        get_batch_from_database,
        update_batch_in_database,
    )

    batch_id: Final = "batch_test123"
    unified_batch_id: Final = "litellm_proxy:test_unified_batch"
    stored_row: Final = MagicMock(
        unified_object_id=batch_id,
        status="validating",
        file_object=json.dumps(
            {
                "id": batch_id,
                "object": "batch",
                "status": "validating",
                "endpoint": "/v1/chat/completions",
                "input_file_id": "file-test123",
                "completion_window": "24h",
                "created_at": 1234567890,
            }
        ),
    )
    prisma_client: Final = _managed_object_prisma(stored_row)
    managed_files: Final = _managed_files_hook(prisma_client)
    logger: Final = logging.getLogger("test_batch_status_sync")

    db_batch_object, response_batch = await get_batch_from_database(
        batch_id=batch_id,
        unified_batch_id=unified_batch_id,
        managed_files_obj=managed_files,
        prisma_client=prisma_client,
        verbose_proxy_logger=logger,
    )

    prisma_client.db.litellm_managedobjecttable.find_first.assert_awaited_once_with(
        where={"unified_object_id": batch_id}
    )
    assert db_batch_object is stored_row
    assert isinstance(response_batch, LiteLLMBatch)
    assert response_batch.id == batch_id
    assert response_batch.status == "validating"
    assert response_batch.input_file_id == "file-test123"

    completed: Final = LiteLLMBatch(
        id=batch_id,
        object="batch",
        status="completed",
        endpoint="/v1/chat/completions",
        input_file_id="file-test123",
        completion_window="24h",
        created_at=1234567890,
        output_file_id="file-output123",
    )
    with caplog.at_level(logging.INFO, logger=logger.name):
        await update_batch_in_database(
            batch_id=batch_id,
            unified_batch_id=unified_batch_id,
            response=completed,
            managed_files_obj=managed_files,
            prisma_client=prisma_client,
            verbose_proxy_logger=logger,
            db_batch_object=db_batch_object,
            operation="retrieve",
            poller_owns_accounting=False,
        )

    update: Final = prisma_client.db.litellm_managedobjecttable.update
    update.assert_awaited_once()
    assert update.await_args.kwargs["where"] == {"unified_object_id": batch_id}
    written: Final = update.await_args.kwargs["data"]
    assert written["status"] == "complete"
    assert written["batch_processed"] is True
    assert written["updated_at"] is not None
    assert json.loads(written["file_object"])["status"] == "completed"
    assert json.loads(written["file_object"])["output_file_id"] == "file-output123"
    assert f"Updating batch {batch_id} status from validating to completed" in caplog.messages


@pytest.mark.asyncio
async def test_batch_cancel_updates_database(caplog: pytest.LogCaptureFixture):
    import json
    import logging

    from litellm.proxy.openai_files_endpoints.common_utils import update_batch_in_database

    batch_id: Final = "batch_cancel_test"
    cancelled: Final = LiteLLMBatch(
        id=batch_id,
        object="batch",
        status="cancelled",
        endpoint="/v1/chat/completions",
        input_file_id="file-test123",
        completion_window="24h",
        created_at=1234567890,
        cancelled_at=1234567999,
    )
    prisma_client: Final = _managed_object_prisma(None)
    logger: Final = logging.getLogger("test_batch_cancel_updates_database")

    with caplog.at_level(logging.INFO, logger=logger.name):
        await update_batch_in_database(
            batch_id=batch_id,
            unified_batch_id="litellm_proxy:cancel_test",
            response=cancelled,
            managed_files_obj=_managed_files_hook(prisma_client),
            prisma_client=prisma_client,
            verbose_proxy_logger=logger,
            operation="cancel",
        )

    update: Final = prisma_client.db.litellm_managedobjecttable.update
    update.assert_awaited_once()
    assert update.await_args.kwargs["where"] == {"unified_object_id": batch_id}
    written: Final = update.await_args.kwargs["data"]
    assert written["status"] == "cancelled"
    assert "batch_processed" not in written
    assert json.loads(written["file_object"])["cancelled_at"] == 1234567999
    assert f"Updating batch {batch_id} status to cancelled after cancel" in caplog.messages


@pytest.mark.parametrize(
    ("deployment_region", "job_region", "gets_deployment_credentials"),
    [
        pytest.param("us-east-1", "us-west-2", False, id="deployment_set_to_another_region"),
        pytest.param("us-west-2", "us-west-2", True, id="deployment_set_to_the_job_region"),
        pytest.param(None, "us-west-2", True, id="deployment_with_no_region"),
        pytest.param("us-east-1", None, True, id="no_region_asked_for"),
    ],
)
def test_bedrock_credentials_apply_only_from_a_deployment_set_to_the_asked_region(
    deployment_region: str | None, job_region: str | None, gets_deployment_credentials: bool
):
    region_params: Final = {} if deployment_region is None else {"aws_region_name": deployment_region}
    data: Final[dict[str, object]] = {}

    apply_team_provider_credentials(
        data=data,
        llm_router=Router(
            model_list=[
                {
                    "model_name": "bedrock-batch",
                    "litellm_params": {
                        "model": "bedrock/us.amazon.nova-lite-v1:0",
                        "aws_access_key_id": "test-access-key-id",
                        **region_params,
                    },
                    "model_info": {"id": "bedrock-batch-deployment"},
                }
            ]
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        custom_llm_provider="bedrock",
        only_for_aws_region=job_region,
    )

    assert (data.get("aws_access_key_id") == "test-access-key-id") is gets_deployment_credentials
    assert data.get("aws_region_name") == (deployment_region if gets_deployment_credentials else None)



@pytest.mark.parametrize(("model_id", "expected"), [("vertex-batch-drop", True), ("vertex-batch-keep", False)])
def test_an_upload_with_a_null_drop_params_takes_its_deployments_drop_params(model_id: str, expected: bool) -> None:
    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "vertex-batch-drop",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "drop_params": True},
            },
            {
                "model_name": "vertex-batch-keep",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "drop_params": False},
            },
        ]
    )

    assert configured_drop_params(llm_router, model_id, {"drop_params": None}) == {"drop_params": expected}


def test_an_upload_with_a_null_drop_params_takes_the_router_default_over_its_deployment() -> None:
    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "vertex-batch-keep",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "drop_params": False},
            }
        ],
        default_litellm_params={"drop_params": True},
    )

    assert configured_drop_params(llm_router, "vertex-batch-keep", {"drop_params": None}) == {"drop_params": True}
    assert router_default_drop_params(llm_router, {"drop_params": None}) == {"drop_params": True}


@pytest.mark.parametrize(
    ("file_id", "canonical"),
    (
        ("batch-out1", "batch-out1"),
        ("files/batch-out1", "batch-out1"),
        ("files%2Fbatch-out1", "batch-out1"),
        ("batch-out1/", "batch-out1"),
        ("/files/batch-out1/", "batch-out1"),
        ("https://generativelanguage.googleapis.com/v1beta/files/batch-out1", "batch-out1"),
        ("file-abc123", "file-abc123"),
        ("s3://bucket/path/files/output.jsonl", "s3://bucket/path/files/output.jsonl"),
        ("gs://bucket/prefix/predictions.jsonl", "gs://bucket/prefix/predictions.jsonl"),
        (
            "https://acct.blob.core.windows.net/uploads/0c4e.files%2Ffile-victim",
            "https://acct.blob.core.windows.net/uploads/0c4e.files%2Ffile-victim",
        ),
        ("x://h/files/batch-out1", "x://h/files/batch-out1"),
    ),
)
def test_canonical_provider_file_id_collapses_every_spelling_to_the_stored_id(file_id: str, canonical: str):
    assert canonical_provider_file_id(file_id) == canonical


def test_provider_file_id_spellings_unwraps_a_model_encoded_id_and_covers_the_stored_forms():
    wrapped: Final = encode_file_id_with_model(file_id="batch-out1", model="gemini-deployment")

    assert provider_file_id_spellings(wrapped) == (
        wrapped,
        "batch-out1",
        "files/batch-out1",
        "https://generativelanguage.googleapis.com/v1beta/files/batch-out1",
        "https://generativelanguage.googleapis.com/v1/files/batch-out1",
    )
    for spelling in ("batch-out1", "files%2Fbatch-out1", "batch-out1/"):
        assert set(provider_file_id_spellings(spelling)) >= set(provider_file_id_spellings(wrapped)[1:]), spelling


@pytest.mark.parametrize(
    "respelling",
    (
        "HTTPS://generativelanguage.googleapis.com/v1beta/files/batch-out1",
        "x://h/files/batch-out1",
        "S3://b/files/batch-out1",
        "x%3A%2F%2Fh%2Ffiles%2Fbatch-out1",
    ),
)
def test_provider_file_id_spellings_reduce_any_scheme_the_way_gemini_does(respelling: str):
    assert "batch-out1" in provider_file_id_spellings(respelling)
