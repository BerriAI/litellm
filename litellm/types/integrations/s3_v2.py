from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing_extensions import ReadOnly, TypedDict

S3PartitionGranularity = Literal["day", "hour"]


class OrgS3Destination(BaseModel):
    """The ``s3_callback_params`` an organization may set for its own request logs.

    Object layout, endpoint, and base credentials always come from the proxy's own ``s3_callback_params``, and so does
    encryption, except for its KMS key. The bucket and region become part of the upload host.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    s3_bucket_name: str = Field(pattern=r"^[a-zA-Z0-9.\-_]{1,255}$")
    s3_region_name: str | None = Field(default=None, pattern=r"^[a-z0-9-]*$")
    s3_path: str | None = None
    s3_aws_role_name: str | None = None
    s3_aws_session_name: str | None = None

    @field_validator("s3_path", "s3_aws_role_name", "s3_aws_session_name")
    @classmethod
    def _is_a_literal(cls, value: str | None) -> str | None:
        if value is not None and "os.environ/" in value:
            raise ValueError("environment references are not allowed")
        return value

    @field_validator("s3_path")
    @classmethod
    def _stays_in_the_bucket(cls, value: str | None) -> str | None:
        if value is not None and ".." in value.split("/"):
            raise ValueError("'..' is not allowed in the prefix")
        return value

    def params(self) -> Mapping[str, str]:
        fields: Final[Mapping[str, str | None]] = self.model_dump()
        return MappingProxyType({name: value for name, value in fields.items() if value})


class OrgS3LoggingEntry(BaseModel):
    """The one entry an organization's ``metadata.logging`` takes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    callback_name: Literal["s3_v2"]
    callback_type: Literal["success", "failure", "success_and_failure"] | None = "success_and_failure"
    callback_vars: OrgS3Destination


S3_DESTINATION_CALLBACK_VARS: Final[frozenset[str]] = frozenset(OrgS3Destination.model_fields)
NO_S3_DESTINATION: Final[Mapping[str, str]] = MappingProxyType({})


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
