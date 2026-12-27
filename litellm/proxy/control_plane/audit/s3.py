import base64
import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias
from urllib.parse import quote
from uuid import uuid4

import httpx2 as httpx

from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix, get_aws_partition
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing
from litellm.llms.bedrock.web_identity_session_policy import WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.control_plane.audit.pipeline import Batch, Delivered, DeliveryResult, Rejected, Undelivered
from litellm.proxy.control_plane.audit.sinks import ocsf_line
from litellm.proxy.control_plane.settings import S3SinkSettings

if TYPE_CHECKING:
    from botocore.credentials import Credentials

CONTENT_TYPE: Final = "application/x-ndjson"
RETAIN_UNTIL_FORMAT: Final = "%Y-%m-%dT%H:%M:%SZ"
_ERROR_CODE: Final = re.compile(r"<Code>([^<]+)</Code>")
_EXPIRED_CREDENTIAL_CODES: Final = frozenset(
    {"ExpiredToken", "ExpiredTokenException", "RequestExpired", "TokenRefreshRequired"}
)
_RETRYABLE_CODES: Final = frozenset(
    {
        "RequestTimeout",
        "RequestTimeoutException",
        "SlowDown",
        "ConditionalRequestConflict",
        "OperationAborted",
        "ExpiredToken",
        "ExpiredTokenException",
        "RequestExpired",
        "RequestTimeTooSkewed",
        "TokenRefreshRequired",
    }
)
Clock: TypeAlias = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def audit_session_policy(settings: S3SinkSettings, region: str) -> WebIdentitySessionPolicy:
    partition: Final = get_aws_partition(region)
    # KMS ViaService uses the commercial suffix in every AWS partition.
    kms_dns_suffix: Final = get_aws_dns_suffix(None)
    bucket: Final = f"arn:{partition.partition}:s3:::{settings.bucket}"
    prefix: Final = settings.prefix.strip("/")
    objects: Final = f"{bucket}/{prefix}/*" if prefix else f"{bucket}/*"
    return {
        "Version": "2012-10-17",
        "Statement": (
            {
                "Sid": "S3AuditObjectsLiteLLM",
                "Effect": "Allow",
                "Action": ("s3:PutObject", "s3:PutObjectRetention"),
                "Resource": objects,
                "Condition": {"Bool": {"aws:SecureTransport": "true"}},
            },
            {
                "Sid": "S3AuditEncryptionLiteLLM",
                "Effect": "Allow",
                "Action": ("kms:GenerateDataKey", "kms:Decrypt"),
                "Resource": f"arn:{partition.partition}:kms:{region}:*:key/*",
                "Condition": {
                    "Bool": {"aws:SecureTransport": "true"},
                    "StringEquals": {"kms:ViaService": f"s3.{region}.{kms_dns_suffix}"},
                    "StringLike": {"kms:EncryptionContext:aws:s3:arn": (objects, bucket)},
                },
            },
        ),
    }


class ObjectStore(Protocol):
    async def put(self, url: str, content: bytes, headers: Mapping[str, str], timeout: float) -> httpx.Response: ...


class Signer(Protocol):
    def __call__(self, url: str, content: bytes, headers: Mapping[str, str]) -> Mapping[str, str]: ...


@dataclass(frozen=True, slots=True)
class HttpxObjectStore:
    """Holds the handler, not its client: the shared cache may close and replace the client between batches. Never
    follows a redirect, a sink URL that bounces to plain http would otherwise carry the credential and the records there."""

    handler: AsyncHTTPHandler

    async def put(self, url: str, content: bytes, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        return await self.handler.client.put(
            url, content=content, headers=dict(headers), timeout=timeout, follow_redirects=False
        )


@dataclass(frozen=True, slots=True)
class SigV4Signer:
    """SigV4 over the usual credential chain (env, profile, IRSA, IMDS), the same way the proxy's s3 logger signs.
    Runs in the signing executor because the credential chain may block on STS or IMDS."""

    region: str
    aws: BaseAWSLLM

    def invalidate_credentials(self) -> None:
        self.aws.iam_cache.flush_cache()

    def __call__(self, url: str, content: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
        from botocore.auth import S3SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.credentials import RefreshableCredentials

        credentials: Final[Credentials] = self.aws.get_credentials(aws_region_name=self.region)
        frozen: Final = (
            credentials.get_frozen_credentials() if isinstance(credentials, RefreshableCredentials) else credentials
        )
        request: Final = AWSRequest(method="PUT", url=url, data=content, headers=dict(headers))
        S3SigV4Auth(frozen, "s3", self.region).add_auth(request)
        return dict(request.headers.items())


def ndjson(batch: Batch) -> bytes:
    return "".join(f"{ocsf_line(record)}\n" for record in batch).encode()


def object_key(prefix: str, run_id: str, batch: Batch) -> str:
    normalized_prefix: Final = prefix.strip("/")
    first: Final = batch[0]
    last: Final = batch[-1]
    suffix: Final = (
        f"{run_id}/{first.event.at:%Y/%m/%d/%H}/{first.sequence:012d}-{last.sequence:012d}-{last.hash[-12:]}.ndjson"
    )
    return f"{normalized_prefix}/{suffix}" if normalized_prefix else suffix


def object_url(settings: S3SinkSettings, key: str) -> str:
    if settings.endpoint_url is not None:
        return f"{settings.endpoint_url.rstrip('/')}/{settings.bucket}/{quote(key)}"
    suffix: Final = get_aws_dns_suffix(settings.region)
    host: Final = f"s3.{settings.region}.{suffix}" if settings.region else f"s3.{suffix}"
    if "." in settings.bucket:
        return f"https://{host}/{quote(settings.bucket, safe='')}/{quote(key)}"
    return f"https://{settings.bucket}.{host}/{quote(key)}"


def put_headers(settings: S3SinkSettings, batch: Batch, content: bytes, now: datetime) -> Mapping[str, str]:
    """Integrity headers, the never-overwrite condition and, when a lock mode is set, retention counted from the
    newest event in the batch so the clock in the record is the clock of the lock."""
    base: Final = {
        "Content-Type": CONTENT_TYPE,
        "Content-MD5": base64.b64encode(hashlib.md5(content, usedforsecurity=False).digest()).decode(),
        "x-amz-content-sha256": hashlib.sha256(content).hexdigest(),
        "If-None-Match": "*",
    }
    if settings.object_lock_mode is None:
        return base
    retain_until: Final = max(record.event.at for record in batch) + timedelta(days=settings.retention_days)
    if retain_until <= now:
        return base
    return {
        **base,
        "x-amz-object-lock-mode": settings.object_lock_mode,
        "x-amz-object-lock-retain-until-date": retain_until.strftime(RETAIN_UNTIL_FORMAT),
    }


def _error_code(response: httpx.Response) -> str:
    found: Final = _ERROR_CODE.search(response.text)
    return found.group(1) if found else "no error code"


@dataclass(frozen=True, slots=True)
class S3ObjectLockSink:
    """A 412 means the key already exists from an earlier attempt whose acknowledgement was lost. The key carries the
    last record's hash, which covers every record in the batch, so the stored object is this batch and it counts
    as delivered."""

    settings: S3SinkSettings
    store: ObjectStore
    sign: Signer
    name: str = "s3"
    run_id: str = field(default_factory=lambda: uuid4().hex)
    clock: Clock = _utc_now

    async def deliver(self, batch: Batch) -> DeliveryResult:
        key: Final = object_key(self.settings.prefix, self.run_id, batch)
        url: Final = object_url(self.settings, key)
        content: Final = ndjson(batch)
        try:
            headers: Final = put_headers(self.settings, batch, content, self.clock())
            signed: Final = await run_aws_signing(self.sign, url, content, headers)
            response: Final = await self.store.put(url, content, signed, self.settings.timeout_seconds)
        except httpx.HTTPError as error:
            return Undelivered(f"{type(error).__name__} putting {key}")
        except Exception as error:  # noqa: BLE001  # a failing credential chain is a failed delivery, not a dead worker
            return Undelivered(f"{type(error).__name__} signing {key}")
        match response.status_code:
            case 200 | 412:
                return Delivered(len(batch))
            case status:
                code: Final = _error_code(response)
                reason: Final = f"HTTP {status} {code} putting {key}"
                if code in _EXPIRED_CREDENTIAL_CODES and isinstance(self.sign, SigV4Signer):
                    self.sign.invalidate_credentials()
                if 300 <= status < 400:
                    return Rejected(reason, len(batch))
                if 400 <= status < 500 and status not in (408, 429) and code not in _RETRYABLE_CODES:
                    return Rejected(reason, len(batch))
                return Undelivered(reason)

    async def close(self) -> None:
        return None
