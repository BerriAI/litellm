"""S3 file storage backend on the AWS SDK. Works with AWS S3 and S3-compatible stores (MinIO, R2) through
``endpoint_url``."""

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from litellm._uuid import uuid
from litellm.litellm_core_utils.path_utils import safe_filename

from .storage_backend import BaseFileStorageBackend

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

S3_STORAGE_BACKEND_NAME: Final = "s3"
S3_STORAGE_URL_PREFIX: Final = "s3://"
_TIMEOUT_SECONDS: Final = 30


@dataclass(frozen=True, slots=True)
class S3StorageSettings:
    bucket: str
    region: str
    endpoint_url: str | None = None
    prefix: str = ""


@lru_cache(maxsize=8)
def s3_client(settings: S3StorageSettings) -> "S3Client":
    """One client per bucket configuration. Credentials come from the SDK's own chain (environment, profile, IRSA,
    instance role). A custom endpoint is addressed by path, which MinIO and most S3-compatible stores need."""
    import boto3
    from botocore.config import Config

    return boto3.client(  # pyright: ignore[reportUnknownMemberType]  # overloads for services with no stubs installed
        "s3",
        region_name=settings.region,
        endpoint_url=settings.endpoint_url,
        config=Config(
            connect_timeout=_TIMEOUT_SECONDS,
            read_timeout=_TIMEOUT_SECONDS,
            s3={"addressing_style": "path" if settings.endpoint_url else "auto"},
        ),
    )


def _object_name(filename: str, file_naming_strategy: str) -> str:
    name: Final = safe_filename(filename)
    if file_naming_strategy == "original_filename":
        return name
    _, dot, extension = name.rpartition(".")
    return f"{uuid.uuid4()}.{extension}" if dot else str(uuid.uuid4())


@dataclass(frozen=True, slots=True)
class S3StorageBackend(BaseFileStorageBackend):
    """Storage urls are ``s3://<bucket>/<key>``; a url naming any other bucket is refused, so a stored row cannot
    point the gateway at a bucket the admin did not configure. The SDK blocks, on its calls and on resolving
    credentials for a new client, so both happen in a worker thread."""

    settings: S3StorageSettings

    def _key(self, storage_url: str) -> str:
        own_prefix: Final = f"{S3_STORAGE_URL_PREFIX}{self.settings.bucket}/"
        if not storage_url.startswith(own_prefix):
            raise ValueError("Storage url does not belong to the configured S3 bucket")
        return storage_url.removeprefix(own_prefix)

    def _put(self, key: str, file_content: bytes, content_type: str) -> None:
        _ = s3_client(self.settings).put_object(
            Bucket=self.settings.bucket, Key=key, Body=file_content, ContentType=content_type
        )

    def _read(self, key: str) -> bytes:
        return s3_client(self.settings).get_object(Bucket=self.settings.bucket, Key=key)["Body"].read()

    def _delete(self, key: str) -> None:
        _ = s3_client(self.settings).delete_object(Bucket=self.settings.bucket, Key=key)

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
        await asyncio.to_thread(self._put, key, file_content, content_type)
        return f"{S3_STORAGE_URL_PREFIX}{self.settings.bucket}/{key}"

    async def download_file(self, storage_url: str) -> bytes:
        return await asyncio.to_thread(self._read, self._key(storage_url))

    async def delete_file(self, storage_url: str) -> None:
        await asyncio.to_thread(self._delete, self._key(storage_url))
