"""S3 file storage backend. Works with AWS S3 and S3-compatible stores (MinIO, R2) through ``endpoint_url``."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from urllib.parse import quote

import httpx

from litellm._uuid import uuid
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.path_utils import safe_filename
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider

from .storage_backend import BaseFileStorageBackend

if TYPE_CHECKING:
    from botocore.credentials import Credentials

S3_STORAGE_BACKEND_NAME: Final = "s3"
S3_STORAGE_URL_PREFIX: Final = "s3://"
_TIMEOUT_SECONDS: Final = 30.0
_Method: TypeAlias = Literal["PUT", "GET", "DELETE"]


class S3StorageError(Exception):
    def __init__(self, method: str, status_code: int) -> None:
        super().__init__(f"S3 {method} failed with HTTP {status_code}")
        self.status_code: Final = status_code


@dataclass(frozen=True, slots=True)
class S3StorageSettings:
    bucket: str
    region: str
    endpoint_url: str | None = None
    prefix: str = ""


def _object_url(settings: S3StorageSettings, key: str) -> str:
    if settings.endpoint_url is not None:
        return f"{settings.endpoint_url.rstrip('/')}/{quote(settings.bucket, safe='')}/{quote(key)}"
    host: Final = f"s3.{settings.region}.{get_aws_dns_suffix(settings.region)}"
    if "." in settings.bucket:
        return f"https://{host}/{quote(settings.bucket, safe='')}/{quote(key)}"
    return f"https://{settings.bucket}.{host}/{quote(key)}"


def _object_name(filename: str, file_naming_strategy: str) -> str:
    name: Final = safe_filename(filename)
    if file_naming_strategy == "original_filename":
        return name
    _, dot, extension = name.rpartition(".")
    return f"{uuid.uuid4()}.{extension}" if dot else str(uuid.uuid4())


@dataclass(frozen=True, slots=True)
class S3StorageBackend(BaseFileStorageBackend):
    """Signs each request with SigV4 over the usual AWS credential chain (env, profile, IRSA, IMDS). Storage urls
    are ``s3://<bucket>/<key>``; a url naming any other bucket is refused, so a stored row cannot point the gateway
    at a bucket the admin did not configure."""

    settings: S3StorageSettings
    aws: BaseAWSLLM = field(default_factory=BaseAWSLLM)

    def _sign(self, method: _Method, url: str, content: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
        from botocore.auth import S3SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.credentials import RefreshableCredentials

        credentials: Final[Credentials] = self.aws.get_credentials(aws_region_name=self.settings.region)
        frozen: Final = (
            credentials.get_frozen_credentials() if isinstance(credentials, RefreshableCredentials) else credentials
        )
        request: Final = AWSRequest(method=method, url=url, data=content, headers=dict(headers))
        S3SigV4Auth(frozen, "s3", self.settings.region).add_auth(request)
        return dict(request.headers.items())

    async def _send(
        self, method: _Method, key: str, content: bytes = b"", headers: Mapping[str, str] | None = None
    ) -> httpx.Response:
        url: Final = _object_url(self.settings, key)
        signed: Final = await run_aws_signing(self._sign, method, url, content, headers or {})
        handler: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        return await handler.client.request(
            method, url, content=content, headers=dict(signed), timeout=_TIMEOUT_SECONDS, follow_redirects=False
        )

    def _key(self, storage_url: str) -> str:
        own_prefix: Final = f"{S3_STORAGE_URL_PREFIX}{self.settings.bucket}/"
        if not storage_url.startswith(own_prefix):
            raise ValueError("Storage url does not belong to the configured S3 bucket")
        return storage_url.removeprefix(own_prefix)

    async def upload_file(
        self,
        file_content: bytes,
        filename: str,
        content_type: str,
        path_prefix: str | None = None,
        file_naming_strategy: str = "uuid",
    ) -> str:
        parts: Final = (self.settings.prefix.strip("/"), (path_prefix or "").strip("/"))
        key: Final = "/".join((*(part for part in parts if part), _object_name(filename, file_naming_strategy)))
        response: Final = await self._send("PUT", key, file_content, {"Content-Type": content_type})
        if response.status_code != 200:
            raise S3StorageError("PUT", response.status_code)
        return f"{S3_STORAGE_URL_PREFIX}{self.settings.bucket}/{key}"

    async def download_file(self, storage_url: str) -> bytes:
        response: Final = await self._send("GET", self._key(storage_url))
        if response.status_code != 200:
            raise S3StorageError("GET", response.status_code)
        return response.content

    async def delete_file(self, storage_url: str) -> None:
        response: Final = await self._send("DELETE", self._key(storage_url))
        if response.status_code not in (200, 204):
            raise S3StorageError("DELETE", response.status_code)
