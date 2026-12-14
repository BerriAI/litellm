from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from openai.types.batch import BatchRequestCounts
from openai.types.batch import Metadata as OpenAIBatchMetadata
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from litellm.llms.bedrock.common_utils import (
    bedrock_control_plane_base_url,
    configured_bedrock_control_plane_endpoint,
)
from litellm.types.llms.bedrock import AwsAuthParams, AwsSessionTag
from litellm.types.llms.openai import BatchJobStatus
from litellm.types.utils import LiteLLMBatch

if TYPE_CHECKING:
    from botocore.config import Config

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

# AWS Bedrock model-invocation-job statuses → OpenAI Batch statuses.
# Mirrors the mapping used by `BedrockBatchesConfig.transform_create_batch_response`
# so create / retrieve return consistent statuses.
_BEDROCK_MIJ_STATUS_TO_OPENAI: Final[
    Mapping[
        str,
        Literal["validating", "failed", "in_progress", "finalizing", "completed", "expired", "cancelling", "cancelled"],
    ]
] = {
    "Submitted": "validating",
    "Validating": "validating",
    "Scheduled": "in_progress",
    "InProgress": "in_progress",
    "Stopping": "cancelling",
    "Stopped": "cancelled",
    "Completed": "completed",
    "PartiallyCompleted": "completed",
    "Failed": "failed",
    "Expired": "expired",
}

_BEDROCK_ASYNC_INVOKE_STATUS_TO_OPENAI: Final[Mapping[str, BatchJobStatus]] = MappingProxyType(
    {
        "InProgress": "in_progress",
        "Completed": "completed",
        "Failed": "failed",
    }
)

_CANCEL_IDEMPOTENT_STATUSES: Final = frozenset({"cancelling", "cancelled", "completed", "failed", "expired"})


class _AsyncInvokeS3OutputDataConfig(BaseModel):
    model_config = ConfigDict(frozen=True, alias_generator=to_camel)

    s3_uri: str


class _AsyncInvokeOutputDataConfig(BaseModel):
    model_config = ConfigDict(frozen=True, alias_generator=to_camel)

    s3_output_data_config: _AsyncInvokeS3OutputDataConfig


class _AsyncInvokeJob(BaseModel):
    model_config = ConfigDict(frozen=True, alias_generator=to_camel)

    invocation_arn: str
    model_arn: str
    status: str
    submit_time: datetime
    end_time: datetime | None = None
    failure_message: str | None = None
    output_data_config: _AsyncInvokeOutputDataConfig


def _sigv4_config() -> "Config":
    from botocore.config import Config

    return Config(signature_version="v4")


def _extract_region_from_bedrock_arn(arn: str) -> str | None:
    """ARN shape: ``arn:aws:bedrock:<region>:<account>:<type>/<id>``"""
    try:
        parts: Final = arn.split(":")
        if len(parts) >= 4 and parts[2] == "bedrock":
            return parts[3] or None
    except Exception:
        pass
    return None


def _extract_job_id_from_arn(arn: str) -> str | None:
    """``arn:aws:bedrock:<region>:<acct>:model-invocation-job/<job-id>`` -> ``<job-id>``."""
    if ":model-invocation-job/" not in arn:
        return None
    return arn.rsplit("/", 1)[-1] or None


def _predict_output_file_uri(output_prefix: str, input_uri: str, job_id: str | None) -> str | None:
    """
    Compute the deterministic per-job result file URI Bedrock writes to.

    Bedrock lays results out as::

        <output_prefix>/<job-id>/<basename(input_uri)>.out

    We compute it client-side so OpenAI-style ``client.files.content(output_file_id)``
    works without an extra S3 ``ListObjectsV2`` round-trip. Returns ``None`` if we
    don't have enough info; callers should fall back to the bare prefix.
    """
    if not output_prefix or not input_uri or not job_id:
        return None
    if not output_prefix.endswith("/"):
        output_prefix = output_prefix + "/"
    input_basename: Final = input_uri.rsplit("/", 1)[-1]
    if not input_basename:
        return None
    return f"{output_prefix}{job_id}/{input_basename}.out"


def _record_counts_from_response(response: Mapping[str, object]) -> BatchRequestCounts | None:
    total_records: Final = response.get("totalRecordCount")
    success_records: Final = response.get("successRecordCount")
    if not isinstance(total_records, int) or not isinstance(success_records, int):
        return None
    error_records: Final = response.get("errorRecordCount")
    return BatchRequestCounts(
        total=total_records,
        completed=success_records,
        failed=error_records if isinstance(error_records, int) else 0,
    )


def _to_epoch(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, datetime):
        return int(value.timestamp())
    return None


def async_invoke_status_to_batch(status_response: Mapping[str, object]) -> LiteLLMBatch:
    job: Final = _AsyncInvokeJob.model_validate(status_response)
    status: Final = _BEDROCK_ASYNC_INVOKE_STATUS_TO_OPENAI.get(job.status, "in_progress")
    submitted_at: Final = int(job.submit_time.timestamp())
    ended_at: Final = _to_epoch(job.end_time)
    metadata: Final[OpenAIBatchMetadata] = {
        "output_file_id": job.output_data_config.s3_output_data_config.s3_uri,
        "failure_message": job.failure_message or "",
        "model_arn": job.model_arn,
    }
    return LiteLLMBatch(
        id=job.invocation_arn,
        object="batch",
        status=status,
        created_at=submitted_at,
        in_progress_at=submitted_at,
        completed_at=ended_at if status == "completed" else None,
        failed_at=ended_at if status == "failed" else None,
        request_counts=BatchRequestCounts(
            total=1,
            completed=1 if status == "completed" else 0,
            failed=1 if status == "failed" else 0,
        ),
        metadata=metadata,
        completion_window="24h",
        endpoint="/v1/embeddings",
        input_file_id="",
    )


class BedrockBatchesHandler:
    """
    Handler for Bedrock Batches.

    Specific providers/models needed some special handling.

    E.g. Twelve Labs Embedding Async Invoke
    """

    @staticmethod
    def cancel_batch(
        batch_id: str,
        aws_region_name: str | None = None,
        logging_obj: "LiteLLMLoggingObj | None" = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        aws_session_name: str | None = None,
        aws_profile_name: str | None = None,
        aws_role_name: str | None = None,
        aws_web_identity_token: str | None = None,
        aws_sts_endpoint: str | None = None,
        aws_external_id: str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
        **kwargs: object,  # kwargs-ok: litellm.cancel_batch forwards arbitrary user kwargs verbatim
    ) -> "LiteLLMBatch":
        try:
            import boto3
            from botocore.exceptions import ClientError
        except ImportError as exc:
            raise ImportError("Missing boto3/botocore to call bedrock. Run 'pip install boto3'.") from exc

        region: Final = aws_region_name or _extract_region_from_bedrock_arn(batch_id) or "us-east-1"

        from litellm.llms.bedrock.batches.transformation import BedrockBatchesConfig

        auth_params: Final = AwsAuthParams(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            aws_session_name=aws_session_name,
            aws_profile_name=aws_profile_name,
            aws_role_name=aws_role_name,
            aws_web_identity_token=aws_web_identity_token,
            aws_sts_endpoint=aws_sts_endpoint,
            aws_external_id=aws_external_id,
            aws_session_tags=aws_session_tags,
        )
        creds: Final = BedrockBatchesConfig().resolve_credentials(auth_params, region, kwargs)
        control_plane_endpoint: Final = configured_bedrock_control_plane_endpoint(
            kwargs.get("aws_bedrock_control_plane_endpoint")
        )

        client: Final = boto3.client(
            "bedrock",
            region_name=region,
            endpoint_url=control_plane_endpoint,
            aws_access_key_id=creds.access_key,
            aws_secret_access_key=creds.secret_key,
            aws_session_token=creds.token,
            config=_sigv4_config(),
        )

        def job_status() -> "LiteLLMBatch":
            auth_kwargs: Final[Mapping[str, object]] = dict(auth_params.model_dump())
            return BedrockBatchesHandler.handle_model_invocation_job_status(
                batch_id=batch_id,
                aws_region_name=region,
                logging_obj=logging_obj,
                aws_bedrock_control_plane_endpoint=control_plane_endpoint,
                **auth_kwargs,
            )

        try:
            client.stop_model_invocation_job(jobIdentifier=batch_id)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in ("ValidationException", "ConflictException"):
                raise
            current_batch: Final = job_status()
            if current_batch.status not in _CANCEL_IDEMPOTENT_STATUSES:
                raise
            return current_batch

        return job_status()

    @staticmethod
    def handle_async_invoke_status(
        batch_id: str, aws_region_name: str, logging_obj: "LiteLLMLoggingObj | None" = None, **kwargs: object
    ) -> "LiteLLMBatch":
        """
        Handle async invoke status check for AWS Bedrock.

        This is for Twelve Labs Embedding Async Invoke.

        Args:
            batch_id: The async invoke ARN
            aws_region_name: AWS region name
            **kwargs: Additional parameters

        Returns:
            dict: Status information including status, output_file_id (S3 URL), etc.
        """
        import asyncio

        from litellm.llms.bedrock.embed.embedding import BedrockEmbedding

        async def _async_get_status() -> LiteLLMBatch:
            status_response: Final = await BedrockEmbedding().get_async_invoke_status(
                invocation_arn=batch_id,
                aws_region_name=aws_region_name,
                logging_obj=logging_obj,
                **kwargs,
            )
            return async_invoke_status_to_batch(status_response)

        # Since this function is called from within an async context via run_in_executor,
        # we need to create a new event loop in a thread to avoid conflicts
        import concurrent.futures

        def run_in_thread():
            new_loop: Final = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(_async_get_status())
            finally:
                new_loop.close()

        with concurrent.futures.ThreadPoolExecutor() as executor:
            future: Final = executor.submit(run_in_thread)
            return future.result()

    _handle_async_invoke_status = handle_async_invoke_status

    @staticmethod
    def handle_model_invocation_job_status(
        batch_id: str,
        aws_region_name: str | None = None,
        logging_obj: "LiteLLMLoggingObj | None" = None,
        **kwargs: object,
    ) -> "LiteLLMBatch":
        """
        Handle ``GetModelInvocationJob`` status check for AWS Bedrock bulk batch
        inference jobs (the ARN type returned by ``CreateModelInvocationJob``).

        ``CreateModelInvocationJob`` lives on the Bedrock **control plane**
        (``bedrock.<region>.amazonaws.com``), distinct from the data-plane
        ``bedrock-runtime`` endpoint that serves Twelve Labs async-invoke ARNs.
        The two ARN families therefore can't share a handler — see
        ``litellm/batches/main.py`` for the dispatch.

        Args:
            batch_id: A ``arn:aws:bedrock:<region>:<acct>:model-invocation-job/<id>``
                ARN (or just the trailing job id; both are accepted by
                ``GetModelInvocationJob``).
            aws_region_name: Region for the boto3 ``bedrock`` client. If omitted,
                we fall back to parsing the region out of ``batch_id`` itself.
            logging_obj: Optional litellm logging object.
            **kwargs: Optional AWS credential overrides
                (``aws_access_key_id``, ``aws_secret_access_key``,
                ``aws_session_token``, ``aws_profile_name``,
                ``aws_role_name``, ``aws_session_name``,
                ``aws_web_identity_token``, ``aws_sts_endpoint``,
                ``aws_external_id``, ``aws_session_tags``), plus
                ``aws_bedrock_control_plane_endpoint`` to send the call to a VPC
                endpoint or gateway instead of the regional ``bedrock`` host.
                Unknown keys are ignored.

        Returns:
            ``LiteLLMBatch`` shaped like an OpenAI Batch resource.
            ``request_counts`` maps ``GetModelInvocationJob``'s
            ``totalRecordCount`` / ``successRecordCount`` / ``errorRecordCount``
            when the provider reports them, and is ``None`` when it does not
            (older botocore, or a status that omits counts).
        """
        try:
            import boto3
        except ImportError as exc:
            raise ImportError("Missing boto3 to call bedrock. Run 'pip install boto3'.") from exc

        # Resolve region: explicit > parsed-from-ARN > us-east-1 (boto3 default).
        region: Final = aws_region_name or _extract_region_from_bedrock_arn(batch_id) or "us-east-1"

        # Resolve credentials through the same path the rest of the bedrock
        # provider uses, so model_list / env / role-assumption configs are
        # honored. We instantiate BedrockBatchesConfig (which extends
        # BaseAWSLLM) lazily to avoid a circular import at module load.
        from litellm.llms.bedrock.batches.transformation import (
            BedrockBatchesConfig,
            openai_endpoint_for_bedrock_job_model,
        )

        creds: Final = BedrockBatchesConfig().resolve_credentials(AwsAuthParams.model_validate(kwargs), region, kwargs)
        control_plane_endpoint: Final = configured_bedrock_control_plane_endpoint(
            kwargs.get("aws_bedrock_control_plane_endpoint")
        )

        client: Final = boto3.client(
            "bedrock",
            region_name=region,
            endpoint_url=control_plane_endpoint,
            aws_access_key_id=creds.access_key,
            aws_secret_access_key=creds.secret_key,
            aws_session_token=creds.token,
            config=_sigv4_config(),
        )

        if logging_obj is not None:
            # Use the bare job id in the logged URL so we don't double up the
            # `model-invocation-job/` segment when `batch_id` is a full ARN.
            # `GetModelInvocationJob` accepts either form, but only the bare id
            # produces a sensible-looking URL in logs.
            url_path_id: Final = _extract_job_id_from_arn(batch_id) or batch_id
            control_plane_base: Final = bedrock_control_plane_base_url(control_plane_endpoint, region)
            logging_obj.pre_call(
                input=batch_id,
                api_key="",
                additional_args={
                    "complete_input_dict": {"jobIdentifier": batch_id},
                    "api_base": f"{control_plane_base}/model-invocation-job/{url_path_id}",
                },
            )

        response: Final = client.get_model_invocation_job(jobIdentifier=batch_id)

        if logging_obj is not None:
            logging_obj.post_call(
                input=batch_id,
                api_key="",
                original_response=response,
                additional_args={"complete_input_dict": {"jobIdentifier": batch_id}},
            )

        bedrock_status: Final = str(response.get("status", ""))
        openai_status: Final = _BEDROCK_MIJ_STATUS_TO_OPENAI.get(bedrock_status, "in_progress")

        input_uri: Final = response.get("inputDataConfig", {}).get("s3InputDataConfig", {}).get("s3Uri", "")
        output_prefix: Final = response.get("outputDataConfig", {}).get("s3OutputDataConfig", {}).get("s3Uri", "")

        # Bedrock returns the output *prefix* the user supplied at job creation.
        # Actual results land at <prefix>/<job-id>/<basename(input)>.out — we
        # surface that single-file URI as `output_file_id` so the OpenAI-style
        # download flow works without an extra S3 listing call. We deliberately
        # do NOT fall back to the bare prefix when prediction fails: a prefix
        # is not a downloadable object, so handing it back as `output_file_id`
        # would reproduce the very NoSuchKey bug this handler exists to fix.
        # The bare prefix is preserved in metadata for callers that want the
        # `manifest.json.out` or want to do their own listing.
        job_arn: Final = response.get("jobArn", batch_id)
        job_id: Final = _extract_job_id_from_arn(job_arn)
        output_file_uri: Final = _predict_output_file_uri(output_prefix, input_uri, job_id)

        completed_at: Final = _to_epoch(response.get("endTime"))

        # Note: metadata uses "" (not None) for unknown URIs to satisfy the
        # OpenAI Batch metadata schema, which is `dict[str, str]`. The
        # `output_file_id` field on the LiteLLMBatch itself does carry None
        # correctly (see below), so callers should branch on that, not on
        # `metadata["output_file_uri"]`.
        openai_batch_metadata: Final[OpenAIBatchMetadata] = {
            "model_arn": response.get("modelId", ""),
            "job_arn": job_arn,
            "job_name": response.get("jobName", ""),
            "failure_message": response.get("message") or "",
            "input_s3_uri": input_uri,
            "output_s3_uri": output_prefix,
            "output_file_uri": output_file_uri or "",
        }

        return LiteLLMBatch(
            id=job_arn,
            object="batch",
            status=openai_status,
            created_at=_to_epoch(response.get("submitTime")) or 0,
            in_progress_at=_to_epoch(response.get("lastModifiedTime")),
            completed_at=completed_at if openai_status == "completed" else None,
            failed_at=completed_at if openai_status == "failed" else None,
            cancelled_at=completed_at if openai_status == "cancelled" else None,
            expired_at=completed_at if openai_status == "expired" else None,
            request_counts=_record_counts_from_response(response),
            metadata=openai_batch_metadata,
            completion_window="24h",
            endpoint=openai_endpoint_for_bedrock_job_model(response.get("modelId")),
            input_file_id=input_uri,
            output_file_id=output_file_uri if openai_status == "completed" else None,
        )

    _handle_model_invocation_job_status = handle_model_invocation_job_status
