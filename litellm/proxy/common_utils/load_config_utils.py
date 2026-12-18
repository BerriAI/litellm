import asyncio
import atexit
import base64
import contextlib
import hashlib
import os
import posixpath
import re
import shutil
import ssl
import tempfile
import time
from collections.abc import Awaitable, Mapping, MutableMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Protocol

import yaml
from cryptography.exceptions import InvalidTag
from cryptography.fernet import Fernet, InvalidToken
from pydantic import TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.web_identity_session_policy import S3_OBJECT_READ_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.common_utils.config_includes import resolve_includes
from litellm.proxy.common_utils.encrypt_decrypt_utils import fips_open_with_derived_key, fips_seal_with_derived_key
from litellm.proxy.common_utils.fips_sigv4 import compute_sigv4_hmac_in_fips_provider_in_a_fips_build, fips_build

if TYPE_CHECKING:
    from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase

_BUCKET_CONFIG_ADAPTER: Final = TypeAdapter(dict[str, object])
_DECODED_YAML: Final = TypeAdapter(object)
LAST_GOOD_CONFIG_DIR_ENV: Final = "LITELLM_CONFIG_BUCKET_LAST_GOOD_DIR"
LAST_GOOD_CONFIG_KEY_ENV: Final = "LITELLM_CONFIG_BUCKET_LAST_GOOD_KEY"
_SAVED_CONFIG_FILE: Final = re.compile(r"config-\d{20}\.yaml")


class _ConfigBucketAWS(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = S3_OBJECT_READ_SESSION_POLICY


class BucketObjectFetcher(Protocol):
    def __call__(self, object_key: str, /) -> Awaitable[Mapping[str, object] | None]: ...


class BucketObjectReader(Protocol):
    def __call__(self, object_key: str, /) -> Awaitable[object | None]: ...


class SyncBucketObjectReader(Protocol):
    def __call__(self, object_key: str, /) -> object | None: ...


def _parsed_config(object_key: str, file_contents: str) -> object | None:
    try:
        parsed: Final = _DECODED_YAML.validate_python(yaml.safe_load(file_contents))
    except yaml.YAMLError as e:
        verbose_proxy_logger.error("Config object %s is not valid YAML: %s", object_key, e)
        return None
    return MappingProxyType({}) if parsed is None else parsed


def s3_object_reader(bucket_name: str) -> SyncBucketObjectReader:
    """
    Build one reader for a whole config, so an `include` tree costs one S3 client rather than one per object.
    """
    compute_sigv4_hmac_in_fips_provider_in_a_fips_build()
    try:
        # v0 rely on boto3 for authentication - allowing boto3 to handle IAM credentials etc
        import boto3
        from botocore.credentials import Credentials

        credentials: Final[Credentials] = _ConfigBucketAWS().get_credentials()
        s3_client: Final = boto3.client(
            "s3",
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            aws_session_token=credentials.token,  # Optional, if using temporary credentials
        )
    except ImportError as e:
        # this is most likely if a user is not using the litellm docker container
        verbose_proxy_logger.error("ImportError: %s", e)
        return lambda object_key: None
    except Exception as e:
        verbose_proxy_logger.error("Error creating the S3 client for bucket %s: %s", bucket_name, e)
        return lambda object_key: None

    def read(object_key: str) -> object | None:
        try:
            verbose_proxy_logger.debug("Retrieving %s from S3 bucket: %s", object_key, bucket_name)
            response: Final = s3_client.get_object(Bucket=bucket_name, Key=object_key)
            file_contents: Final = response["Body"].read().decode("utf-8")
        except Exception as e:  # noqa: BLE001  # any boto3 error must read as a missing object
            verbose_proxy_logger.error("Error retrieving %s from S3 bucket %s: %s", object_key, bucket_name, e)
            return None

        return _parsed_config(object_key, file_contents)

    return read


def get_file_contents_from_s3(bucket_name: str, object_key: str) -> object | None:
    return s3_object_reader(bucket_name)(object_key)


def gcs_config_bucket(bucket_name: str) -> "GCSBucketBase | None":
    """
    Build a plain GCS client for reading config objects.

    Reading a config out of a bucket is not GCS logging, so it neither needs the enterprise license
    that gate covers nor the batching task the logger starts and never stops.
    """
    try:
        from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase

        return GCSBucketBase(bucket_name=bucket_name)
    except Exception as e:  # noqa: BLE001  # an unbuildable client must read as an unreadable bucket
        verbose_proxy_logger.error("Error creating the GCS client for bucket %s: %s", bucket_name, e)
        return None


async def get_config_file_contents_from_gcs(
    bucket_name: str,
    object_key: str,
    gcs_bucket: "GCSBucketBase | None" = None,
) -> object | None:
    try:
        bucket: Final = gcs_config_bucket(bucket_name) if gcs_bucket is None else gcs_bucket
        if bucket is None:
            return None
        file_contents: Final = await bucket.download_gcs_object(object_key)
        if file_contents is None:
            raise Exception(f"File contents are None for {object_key}")
        decoded: Final = file_contents.decode("utf-8")

    except Exception as e:
        verbose_proxy_logger.error("Error retrieving %s from GCS bucket %s: %s", object_key, bucket_name, e)
        return None

    return _parsed_config(object_key, decoded)


def resolve_include_object_key(config_object_key: str, include_entry: str) -> str:
    """
    Resolve one `include` entry to the object key it names, relative to the config object's prefix.

    A leading "/" means the bucket root, mirroring how an absolute path on disk ignores the
    directory the including config sits in.
    """
    if include_entry.startswith("/"):
        return posixpath.normpath(include_entry).lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(config_object_key), include_entry))


async def resolve_bucket_includes(
    *,
    config: Mapping[str, object],
    object_key: str,
    fetch: BucketObjectFetcher,
) -> dict[str, object]:
    async def read(include_key: str) -> Mapping[str, object]:
        included: Final = await fetch(include_key)
        if included is None:
            raise FileNotFoundError(
                f"Included config could not be read from bucket: {include_key}. "
                "The underlying bucket error is logged above."
            )
        return included

    def resolve(include_entry: str, declared_in: str) -> str:
        return resolve_include_object_key(declared_in, include_entry)

    return await resolve_includes(config=config, location=object_key, resolve=resolve, read=read)


async def bucket_object_reader(bucket_type: str | None, bucket_name: str) -> BucketObjectReader:
    """
    Build one reader for a whole config, so an `include` tree costs one bucket client rather than one per object.
    """
    if bucket_type != "gcs":
        read_object: Final = await asyncio.to_thread(s3_object_reader, bucket_name)

        async def read_from_s3(object_key: str) -> object | None:
            return await asyncio.to_thread(read_object, object_key)

        return read_from_s3

    gcs_bucket: Final = gcs_config_bucket(bucket_name)

    async def read_from_gcs(object_key: str) -> object | None:
        if gcs_bucket is None:
            return None
        return await get_config_file_contents_from_gcs(bucket_name, object_key, gcs_bucket)

    return read_from_gcs


async def get_config_from_bucket(
    *,
    bucket_type: str | None,
    bucket_name: str,
    object_key: str,
) -> dict[str, object] | None:
    read: Final = await bucket_object_reader(bucket_type, bucket_name)

    async def fetch(key: str) -> Mapping[str, object] | None:
        raw: Final = await read(key)
        if raw is None:
            return None
        try:
            return _BUCKET_CONFIG_ADAPTER.validate_python(raw)
        except ValidationError as e:
            raise ValueError(f"Config object in bucket is not a YAML mapping: {key}") from e

    config: Final = await fetch(object_key)
    if not config:
        return None

    return await resolve_bucket_includes(config=config, object_key=object_key, fetch=fetch)


def _remove_directory_created_by(creator_pid: int, directory: str) -> None:
    if os.getpid() == creator_pid:
        shutil.rmtree(directory, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class FipsBootKey:
    salt_key: str
    boot_key: bytes


@dataclass(frozen=True, slots=True)
class LastGoodBucketConfigStore:
    directory: str
    cipher: Fernet | FipsBootKey


_FIPS_KEY_LABEL: Final = b"litellm-last-good-bucket-config:aes-256-gcm:"


def _cipher(boot_key: str) -> Fernet | FipsBootKey:
    if fips_build():
        return FipsBootKey(salt_key=os.getenv(SALT_KEY_ENV_VAR) or "", boot_key=boot_key.encode())
    return Fernet(boot_key)


def _seal(cipher: Fernet | FipsBootKey, plaintext: bytes) -> bytes | None:
    match cipher:
        case Fernet():
            return cipher.encrypt(plaintext)
        case FipsBootKey(salt_key=salt_key, boot_key=boot_key):
            return fips_seal_with_derived_key(salt_key, _FIPS_KEY_LABEL, boot_key, plaintext)


def _open(cipher: Fernet | FipsBootKey, sealed: bytes) -> bytes:
    match cipher:
        case Fernet():
            return cipher.decrypt(sealed)
        case FipsBootKey(salt_key=salt_key, boot_key=boot_key):
            return fips_open_with_derived_key(salt_key, _FIPS_KEY_LABEL, boot_key, sealed)


@dataclass(frozen=True, slots=True)
class RunningBucketConfig:
    config: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class FreshBucketConfig:
    config: Mapping[str, object]
    read_started_ns: int


@dataclass(frozen=True, slots=True)
class FallbackBucketConfig:
    config: Mapping[str, object]


def export_last_good_bucket_config_store(
    environ: MutableMapping[str, str],  # mutable-ok: the store is exported to every worker started after this
) -> LastGoodBucketConfigStore | None:
    """
    Each boot gets a new directory, removed when the process that created it exits, and a new encryption key that
    only lives in the environment of this process and its workers, so a cold boot never starts from a config an
    earlier instance left behind and a copy left on disk by a killed instance cannot be read.
    """
    if environ.get("LITELLM_CONFIG_BUCKET_NAME") is None:
        return None
    try:
        directory: Final = tempfile.mkdtemp(prefix="litellm_bucket_config_")
    except OSError as e:
        verbose_proxy_logger.warning(
            "Could not create a directory for the last good bucket config, so a worker restarted while the bucket "
            "is unreadable will fail to start: %s",
            e,
        )
        return None
    atexit.register(_remove_directory_created_by, os.getpid(), directory)
    key: Final = base64.urlsafe_b64encode(ssl.RAND_bytes(32)).decode()
    environ[LAST_GOOD_CONFIG_DIR_ENV] = directory  # rebind-ok: exported to every worker started after this
    environ[LAST_GOOD_CONFIG_KEY_ENV] = key  # rebind-ok: exported to every worker started after this
    return LastGoodBucketConfigStore(directory=directory, cipher=_cipher(key))


def last_good_bucket_config_store(environ: Mapping[str, str]) -> LastGoodBucketConfigStore | None:
    directory: Final = environ.get(LAST_GOOD_CONFIG_DIR_ENV)
    key: Final = environ.get(LAST_GOOD_CONFIG_KEY_ENV)
    if directory is None or key is None:
        return None
    try:
        return LastGoodBucketConfigStore(directory=directory, cipher=_cipher(key))
    except ValueError as e:
        verbose_proxy_logger.warning("Ignoring the last good bucket config, its key is not usable: %s", e)
        return None


def _write_encrypted(store: LastGoodBucketConfigStore, file_name: str, plaintext: bytes) -> None:
    try:
        sealed: Final = _seal(store.cipher, plaintext)
    except ValueError as e:
        verbose_proxy_logger.warning("Could not encrypt %s for %s: %s", file_name, store.directory, e)
        return
    if sealed is None:
        verbose_proxy_logger.warning("Could not encrypt %s for %s with the FIPS provider", file_name, store.directory)
        return
    try:
        descriptor, temporary_path = tempfile.mkstemp(dir=store.directory, suffix=".tmp")
    except OSError as e:
        verbose_proxy_logger.warning("Could not save %s in %s: %s", file_name, store.directory, e)
        return
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(sealed)
        os.replace(temporary_path, os.path.join(store.directory, file_name))
    except OSError as e:
        verbose_proxy_logger.warning("Could not save %s in %s: %s", file_name, store.directory, e)
        with contextlib.suppress(OSError):
            os.unlink(temporary_path)


def _read_encrypted(store: LastGoodBucketConfigStore, file_name: str) -> bytes | None:
    try:
        with open(os.path.join(store.directory, file_name), "rb") as saved_file:
            encrypted: Final = saved_file.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        verbose_proxy_logger.warning("Could not read %s in %s: %s", file_name, store.directory, e)
        return None
    try:
        return _open(store.cipher, encrypted)
    except (InvalidToken, InvalidTag, ValueError):
        verbose_proxy_logger.warning("Could not decrypt %s in %s", file_name, store.directory)
        return None


def _saved_config_files(store: LastGoodBucketConfigStore) -> tuple[str, ...]:
    try:
        names: Final = os.listdir(store.directory)
    except OSError as e:
        verbose_proxy_logger.warning("Could not list the saved bucket configs in %s: %s", store.directory, e)
        return ()
    return tuple(sorted((name for name in names if _SAVED_CONFIG_FILE.fullmatch(name)), reverse=True))


def save_last_good_bucket_config(store: LastGoodBucketConfigStore, read: FreshBucketConfig) -> None:
    try:
        dumped: Final = yaml.safe_dump(dict(read.config), sort_keys=False).encode()
    except yaml.YAMLError as e:
        verbose_proxy_logger.warning("Could not save the last good bucket config in %s: %s", store.directory, e)
        return
    _write_encrypted(store, f"config-{read.read_started_ns:020d}.yaml", dumped)
    for older in _saved_config_files(store)[1:]:
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(store.directory, older))


def save_synced_bucket_config(
    store: LastGoodBucketConfigStore | None, running: RunningBucketConfig, synced: FreshBucketConfig
) -> None:
    if store is None:
        return
    if repr(dict(synced.config)) != repr(dict(running.config)):
        save_last_good_bucket_config(store, synced)


def _newest_saved_config(store: LastGoodBucketConfigStore, attempts_left: int = 3) -> bytes | None:
    saved_files: Final = _saved_config_files(store)
    if not saved_files:
        return None
    decrypted: Final = _read_encrypted(store, saved_files[0])
    if decrypted is not None or attempts_left <= 1 or os.path.exists(os.path.join(store.directory, saved_files[0])):
        return decrypted
    return _newest_saved_config(store, attempts_left - 1)


def _saved_last_good_config(store: LastGoodBucketConfigStore) -> Mapping[str, object] | None:
    decrypted: Final = _newest_saved_config(store)
    if decrypted is None:
        return None
    try:
        return _BUCKET_CONFIG_ADAPTER.validate_python(yaml.safe_load(decrypted))
    except (yaml.YAMLError, ValidationError) as e:
        verbose_proxy_logger.warning("Could not read the last good bucket config in %s: %r", store.directory, e)
        return None


def _remote_module_file(remote_url: str) -> str:
    return f"module_{hashlib.sha256(remote_url.encode()).hexdigest()}.py"


def save_last_good_remote_module(store: LastGoodBucketConfigStore, remote_url: str, source: bytes) -> None:
    _write_encrypted(store, _remote_module_file(remote_url), source)


def last_good_remote_module(store: LastGoodBucketConfigStore, remote_url: str) -> bytes | None:
    source: Final = _read_encrypted(store, _remote_module_file(remote_url))
    if source is not None:
        verbose_proxy_logger.error(
            "Could not download %s, so this worker loads the copy this proxy instance saved the last time it loaded it.",
            remote_url,
        )
    return source


def _last_good_config_after_failed_read(
    *,
    last_good: LastGoodBucketConfigStore | RunningBucketConfig | None,
    bucket_name: str,
    object_key: str,
    reason: str,
) -> FallbackBucketConfig | None:
    match last_good:
        case None:
            return None
        case RunningBucketConfig(config=running):
            verbose_proxy_logger.warning(
                "Could not load config object %s from bucket %s (%s), so this worker keeps the config it is running.",
                object_key,
                bucket_name,
                reason,
            )
            return FallbackBucketConfig(running)
        case LastGoodBucketConfigStore():
            saved: Final = _saved_last_good_config(last_good)
            if saved is None:
                return None
            verbose_proxy_logger.error(
                "Could not load config object %s from bucket %s (%s), so this worker starts with the last config "
                "this proxy instance loaded from it.",
                object_key,
                bucket_name,
                reason,
            )
            return FallbackBucketConfig(saved)
        case _:
            assert_never(last_good)


async def get_config_from_bucket_or_last_good(
    *,
    bucket_type: str | None,
    bucket_name: str,
    object_key: str,
    last_good: LastGoodBucketConfigStore | RunningBucketConfig | None,
) -> FreshBucketConfig | FallbackBucketConfig | None:
    read_started_ns: Final = time.time_ns()
    try:
        config: Final = await get_config_from_bucket(
            bucket_type=bucket_type,
            bucket_name=bucket_name,
            object_key=object_key,
        )
    except (FileNotFoundError, ValueError) as e:
        last_good_after_error: Final = _last_good_config_after_failed_read(
            last_good=last_good, bucket_name=bucket_name, object_key=object_key, reason=str(e)
        )
        if last_good_after_error is None:
            raise
        return last_good_after_error
    if config is None:
        return _last_good_config_after_failed_read(
            last_good=last_good,
            bucket_name=bucket_name,
            object_key=object_key,
            reason="the object is missing, empty or unreadable, see the error above",
        )
    return FreshBucketConfig(config, read_started_ns)


def download_python_file_from_s3(
    bucket_name: str,
    object_key: str,
    local_file_path: str,
) -> bool:
    """
    Download a Python file from S3 and save it to local filesystem.

    Args:
        bucket_name (str): S3 bucket name
        object_key (str): S3 object key (file path in bucket)
        local_file_path (str): Local path where file should be saved

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        import boto3
        from botocore.credentials import Credentials

        credentials: Final[Credentials] = _ConfigBucketAWS().get_credentials()
        s3_client: Final = boto3.client(
            "s3",
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            aws_session_token=credentials.token,
        )

        verbose_proxy_logger.debug("Downloading Python file %s from S3 bucket: %s", object_key, bucket_name)
        response: Final = s3_client.get_object(Bucket=bucket_name, Key=object_key)

        # Read the file contents
        file_contents: Final = response["Body"].read().decode("utf-8")
        verbose_proxy_logger.debug("File contents: %s", file_contents)

        # Ensure directory exists
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)

        # Write to local file
        with open(local_file_path, "w") as f:
            f.write(file_contents)

        verbose_proxy_logger.debug("Python file downloaded successfully to %s", local_file_path)
        return True

    except ImportError as e:
        verbose_proxy_logger.error("ImportError: %s", e)
        return False
    except Exception as e:
        verbose_proxy_logger.exception("Error downloading Python file: %s", e)
        return False


async def download_python_file_from_gcs(
    bucket_name: str,
    object_key: str,
    local_file_path: str,
) -> bool:
    """
    Download a Python file from GCS and save it to local filesystem.

    Args:
        bucket_name (str): GCS bucket name
        object_key (str): GCS object key (file path in bucket)
        local_file_path (str): Local path where file should be saved

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase

        gcs_bucket: Final = GCSBucketBase(bucket_name=bucket_name)
        file_contents = await gcs_bucket.download_gcs_object(object_key)
        if file_contents is None:
            raise Exception(f"File contents are None for {object_key}")

        # file_contents is a bytes object, decode it
        file_contents = file_contents.decode("utf-8")

        # Ensure directory exists
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)

        # Write to local file
        with open(local_file_path, "w") as f:
            f.write(file_contents)

        verbose_proxy_logger.debug("Python file downloaded successfully to %s", local_file_path)
        return True

    except Exception as e:
        verbose_proxy_logger.exception("Error downloading Python file from GCS: %s", e)
        return False


# # Example usage
# bucket_name = 'litellm-proxy'
# object_key = 'litellm_proxy_config.yaml'
