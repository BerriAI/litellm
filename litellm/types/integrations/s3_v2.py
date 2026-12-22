from typing import Final, Literal

from typing_extensions import ReadOnly, TypedDict

S3PartitionGranularity = Literal["day", "hour"]

S3_DESTINATION_CALLBACK_VARS: Final[frozenset[str]] = frozenset(
    {
        "s3_bucket_name",
        "s3_region_name",
        "s3_path",
        "s3_aws_role_name",
        "s3_aws_session_name",
    }
)
"""The S3 destination fields an organization may set on its logging callback.

These are the only ``s3_callback_params`` keys that route an org's request logs to its own
bucket and account. The object layout, encryption, endpoint, and base credentials always come
from the proxy's ``s3_callback_params``, and a key or team entry may not set any of these.
"""


class S3LoggerSettings(TypedDict, total=False):
    s3_bucket_name: ReadOnly[str | None]
    s3_path: ReadOnly[str | None]
    s3_region_name: ReadOnly[str | None]
    s3_api_version: ReadOnly[str | None]
    s3_use_ssl: ReadOnly[bool]
    s3_verify: ReadOnly[bool | str | None]
    s3_endpoint_url: ReadOnly[str | None]
    s3_aws_access_key_id: ReadOnly[str | None]
    s3_aws_secret_access_key: ReadOnly[str | None]
    s3_aws_session_token: ReadOnly[str | None]
    s3_aws_session_name: ReadOnly[str | None]
    s3_aws_profile_name: ReadOnly[str | None]
    s3_aws_role_name: ReadOnly[str | None]
    s3_aws_web_identity_token: ReadOnly[str | None]
    s3_aws_sts_endpoint: ReadOnly[str | None]
    s3_flush_interval: ReadOnly[int | None]
    s3_batch_size: ReadOnly[int | None]
    s3_config: ReadOnly[object]
    s3_use_team_prefix: ReadOnly[bool]
    s3_strip_base64_files: ReadOnly[bool]
    s3_use_key_prefix: ReadOnly[bool]
    s3_use_virtual_hosted_style: ReadOnly[bool]
    s3_server_side_encryption: ReadOnly[str | None]
    s3_sse_kms_key_id: ReadOnly[str | None]
    s3_log_prompts_only: ReadOnly[bool | None]
    s3_partition_granularity: ReadOnly[str | None]
    s3_max_concurrent_uploads: ReadOnly[int]
    s3_max_queue_size: ReadOnly[int | None]
    s3_max_retry_age_seconds: ReadOnly[int | None]
    s3_drop_on_terminal_error: ReadOnly[bool]
    s3_adaptive_concurrency: ReadOnly[bool]
    s3_max_adaptive_concurrency: ReadOnly[int | None]
    s3_batch_file_upload: ReadOnly[bool]
