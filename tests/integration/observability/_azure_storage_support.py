import base64
import hashlib
import hmac
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlsplit

import yaml
from integration._support.client import JsonValue, eventually, object_value
from integration._support.wire import Reply, Request

ACCOUNT: Final = "litellmaudit"
FILE_SYSTEM: Final = "litellm-logs"


def is_temporary(path: str) -> bool:
    """A retry writes a log to `_litellm_retry_...` beside its file, then renames it onto the file"""
    return path.rpartition("/")[2].startswith("_litellm_retry_")


SINK_HOSTS: Final = (f"{ACCOUNT}.dfs.core.localhost", f"{ACCOUNT}.blob.core.localhost")
ACCOUNT_KEY: Final = base64.b64encode(b"synthetic-account-key-for-integration-tests").decode()
CONDITION_NOT_MET: Final = b'{"error":{"code":"ConditionNotMet","message":"The condition specified using HTTP conditional header(s) is not met."}}'
AUTHENTICATION_FAILED: Final = (
    b'{"error":{"code":"AuthenticationFailed","message":"Server failed to authenticate the request. '
    b'Make sure the value of Authorization header is formed correctly including the signature."}}'
)
_SIGNED_HEADERS: Final = (
    "content-encoding",
    "content-language",
    "content-length",
    "content-md5",
    "content-type",
    "date",
    "if-modified-since",
    "if-match",
    "if-none-match",
    "if-unmodified-since",
    "byte_range",
)


def shared_key_signature(request: Request) -> str:
    """The SharedKey signature the service computes for a request: canonical headers, the account plus the
    path exactly as sent on the wire, then the decoded query. The aio client signs a directory-scoped file
    path with `%3D` but sends a bare `=`, so a padded name fails here the way it fails on the service."""
    headers: Final = {name.lower(): value for name, value in request.headers.items()}
    standard: Final = tuple(
        "" if name == "content-length" and headers.get(name) == "0" else headers.get(name, "")
        for name in _SIGNED_HEADERS
    )
    canonical_headers: Final = "".join(
        f"{name}:{value}\n" for name, value in sorted(headers.items()) if name.startswith("x-ms-")
    )
    parts: Final = urlsplit(request.target)
    canonical_resource: Final = f"/{ACCOUNT}{parts.path}"
    canonical_query: Final = "".join(
        f"\n{name.lower()}:{unquote(value)}" for name, value in sorted(parse_qsl(parts.query, keep_blank_values=True))
    )
    string_to_sign: Final = (
        f"{request.method}\n" + "\n".join(standard) + "\n" + canonical_headers + canonical_resource + canonical_query
    )
    digest: Final = hmac.new(base64.b64decode(ACCOUNT_KEY), string_to_sign.encode(), hashlib.sha256).digest()
    return f"SharedKey {ACCOUNT}:{base64.b64encode(digest).decode()}"


def _download_reply(request: Request, content: bytes, stamp: Mapping[str, str]) -> Reply:
    """A blob download the way the service answers it: the SDK asks for a byte range and needs `Content-Range` to
    learn the file size, while a plain GET gets the whole body."""
    asked: Final = next((value for name, value in request.headers.items() if name.lower() == "x-ms-range"), "")
    if not asked:
        return Reply(headers=stamp, body=content)
    first, _, last = asked.removeprefix("bytes=").partition("-")
    start: Final = int(first)
    end: Final = min(int(last), len(content) - 1) if last else len(content) - 1
    if start >= len(content):
        return Reply(
            status=416,
            headers={**stamp, "x-ms-error-code": "InvalidRange", "content-range": f"bytes */{len(content)}"},
            body=b"",
            content_type="text/plain",
        )
    return Reply(
        status=206,
        headers={**stamp, "content-range": f"bytes {start}-{end}/{len(content)}", "x-ms-blob-type": "BlockBlob"},
        body=content[start : end + 1],
    )


@dataclass(slots=True)
class RecordingDataLakeSink:
    """Speaks enough of the Azure Data Lake Gen2 REST surface for the SDK's account-key upload: filesystem
    HEAD/PUT, blob HEAD for `exists`, PUT ?resource=directory|file, PATCH ?action=append|flush, a rename (PUT with
    `x-ms-rename-source`, which needs the folder of its target) and DELETE. Flushed
    files are kept by path and can be failed, delayed or served slowly for the chaos cells, and an append can be
    held until `appends_released` is set. With a `bearer_token` it takes the Entra ID REST requests signed with that
    token instead of SharedKey. Each step named in `throttled` (`file`, `append` or `flush`) is answered 429 once,
    which neither the SDK nor the REST path retries by itself."""

    fail_status: int = 0
    delay_seconds: float = 0.0
    bearer_token: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)
    directories: set[str] = field(default_factory=set)  # mutable-ok: the sink is the durable store for the run
    pending: dict[str, bytearray] = field(default_factory=dict)  # mutable-ok: append lands before flush
    files: dict[str, bytes] = field(default_factory=dict)  # mutable-ok: flushed files must be readable later
    flush_count: dict[str, int] = field(default_factory=dict)  # mutable-ok: re-flush of one path means double upload
    rejected: list[str] = field(default_factory=list)  # mutable-ok: rejected request methods seen while failing
    throttled: list[str] = field(default_factory=list)  # mutable-ok: upload steps still owed one 429
    unauthenticated: list[str] = field(
        default_factory=list
    )  # mutable-ok: targets whose SharedKey signature did not verify
    downloads: list[str] = field(default_factory=list)  # mutable-ok: file paths a reader asked for, hit or miss
    etags: dict[str, str] = field(default_factory=dict)  # mutable-ok: a create or flush gives the file a new ETag
    appends_released: threading.Event | None = None
    held: list[str] = field(default_factory=list)  # mutable-ok: file paths whose append waits for appends_released
    in_flight: int = 0
    peak: int = 0
    attempt_count: int = 0

    def respond(self, request: Request) -> Reply:
        parts: Final = urlsplit(request.target)
        query: Final = {name: values[-1] for name, values in parse_qs(parts.query).items()}
        path: Final = unquote(parts.path)
        with self.lock:
            self.attempt_count += 1
            if self.fail_status:
                self.rejected.append(request.method)
                return Reply(status=self.fail_status, body=b'{"error":{"code":"SinkFailure"}}')
            step: Final = query.get("resource") or query.get("action") or ""
            if step in self.throttled:
                self.throttled.remove(step)
                return Reply(status=429, body=b'{"error":{"code":"TooManyRequests"}}')
            presented: Final = next(
                (value for name, value in request.headers.items() if name.lower() == "authorization"), ""
            )
            expected: Final = f"Bearer {self.bearer_token}" if self.bearer_token else shared_key_signature(request)
            if presented != expected:
                self.unauthenticated.append(request.target)
                return Reply(
                    status=403, headers={"x-ms-error-code": "AuthenticationFailed"}, body=AUTHENTICATION_FAILED
                )
            if path != f"/{FILE_SYSTEM}" and not path.startswith(f"/{FILE_SYSTEM}/"):
                return Reply(status=400, body=b'{"error":{"code":"InvalidUri"}}')
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
            released: Final = self.appends_released
            if released is not None and request.method == "PATCH" and query.get("action") == "append":
                with self.lock:
                    self.held.append(path)
                released.wait(timeout=90)
            with self.lock:
                return self._apply(request, path, query)
        finally:
            with self.lock:
                self.in_flight -= 1

    def _apply(self, request: Request, path: str, query: Mapping[str, str]) -> Reply:
        stamp: Final = {"etag": '"0x1"', "last-modified": "Thu, 01 Jan 2026 00:00:00 GMT", "x-ms-request-id": "sink"}
        empty: Final = "text/plain"
        if path == f"/{FILE_SYSTEM}":
            if request.method in ("HEAD", "GET"):
                return Reply(headers={**stamp, "x-ms-namespace-enabled": "true"}, body=b"{}", content_type=empty)
            if request.method == "PUT" and query.get("resource") == "filesystem":
                return Reply(status=201, headers=stamp, body=b"", content_type=empty)
            return Reply(status=400, body=b'{"error":{"code":"InvalidUri"}}')
        if request.method == "HEAD":
            if path in self.directories:
                return Reply(headers={**stamp, "x-ms-meta-hdi_isfolder": "true"}, body=b"", content_type=empty)
            if path in self.files:
                return Reply(headers=stamp, body=b"", content_type=empty)
            return Reply(status=404, headers={"x-ms-error-code": "PathNotFound"}, body=b"", content_type=empty)
        if request.method == "GET":
            self.downloads.append(path)
            if path not in self.files:
                return Reply(status=404, headers={"x-ms-error-code": "PathNotFound"}, body=b"", content_type=empty)
            return _download_reply(request, self.files[path], stamp)
        if request.method == "DELETE":
            removed: Final = (self.files.pop(path, None), self.pending.pop(path, None))
            return Reply(status=404 if removed == (None, None) else 200, headers=stamp, body=b"", content_type=empty)
        if request.method == "PUT":
            only_if: Final = {name.lower(): value for name, value in request.headers.items()}
            already_there: Final = Reply(
                status=409,
                headers={"x-ms-error-code": "PathAlreadyExists"},
                body=b'{"error":{"code":"PathAlreadyExists","message":"The specified path already exists."}}',
            )
            if query.get("resource") == "directory":
                if only_if.get("if-none-match") == "*" and path in self.directories:
                    return already_there
                self.directories.add(path)
                return Reply(status=201, headers=stamp, body=b"", content_type=empty)
            source: Final = unquote(only_if.get("x-ms-rename-source", "").partition("?")[0])
            if not source and query.get("resource") != "file":
                return Reply(status=400, headers={"x-ms-error-code": "MissingRequiredQueryParameter"}, body=b"")
            folders: Final = (f"/{FILE_SYSTEM}", *self.directories)
            if source and (source not in self.files or path.rpartition("/")[0] not in folders):
                return Reply(status=404, headers={"x-ms-error-code": "RenameDestinationParentPathNotFound"}, body=b"")
            if only_if.get("if-none-match") == "*" and path in self.etags:
                return already_there
            if "if-match" in only_if and only_if["if-match"] != self.etags.get(path):
                return Reply(
                    status=412,
                    headers={"x-ms-error-code": "ConditionNotMet"},
                    body=CONDITION_NOT_MET,
                )
            self.directories.update(accumulate(path.split("/")[1:-1], "{}/{}".format, initial=""))
            self.pending[path] = bytearray()
            self.etags[path] = f'"0x{self.attempt_count:X}"'
            if source:
                del self.pending[path]
                self.files[path] = self.files.pop(source)
                self.flush_count[path] = self.flush_count.get(path, 0) + 1
            return Reply(status=201, headers={**stamp, "etag": self.etags[path]}, body=b"", content_type=empty)
        assert request.method == "PATCH", request.method
        if query.get("action") == "append":
            assert int(query["position"]) == len(self.pending[path]), request.target
            self.pending[path].extend(request.body)
            return Reply(status=202, headers=stamp, body=b"", content_type=empty)
        assert query.get("action") == "flush", request.target
        if_match: Final = next((value for name, value in request.headers.items() if name.lower() == "if-match"), None)
        if if_match is not None and if_match != self.etags.get(path):
            return Reply(status=412, headers={"x-ms-error-code": "ConditionNotMet"}, body=CONDITION_NOT_MET)
        assert int(query["position"]) == len(self.pending[path]), request.target
        self.files[path] = bytes(self.pending.pop(path))
        if is_temporary(path):
            return Reply(status=200, headers=stamp, body=b"", content_type=empty)
        self.flush_count[path] = self.flush_count.get(path, 0) + 1
        self.etags[path] = f'"0x{self.attempt_count:X}"'
        return Reply(status=200, headers={**stamp, "etag": self.etags[path]}, body=b"", content_type=empty)

    def attempts(self) -> int:
        with self.lock:
            return self.attempt_count

    def throttle_once(self, step: str) -> None:
        with self.lock:
            self.throttled.append(step)

    def still_throttled(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(self.throttled)

    def rejected_methods(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(self.rejected)

    def unauthenticated_targets(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(self.unauthenticated)

    def downloaded(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(self.downloads)

    def held_appends(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(self.held)

    def duplicated(self) -> tuple[str, ...]:
        with self.lock:
            return tuple(path for path, count in self.flush_count.items() if count > 1)

    def stored(self) -> Mapping[str, bytes]:
        with self.lock:
            return MappingProxyType({path: body for path, body in self.files.items() if not is_temporary(path)})

    def payloads(self) -> Mapping[str, dict[str, JsonValue]]:
        return MappingProxyType({path: object_value(json.loads(body)) for path, body in self.stored().items()})


def azure_storage_config(
    path: Path,
    settings: Mapping[str, JsonValue] | None = None,
    *,
    callback_setting: str = "callbacks",
    general_settings: Mapping[str, JsonValue] | None = None,
) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["litellm_settings"].update({callback_setting: ["azure_storage"], **(settings or {})})
    config["general_settings"] = {**(config.get("general_settings") or {}), **(general_settings or {})}
    target: Final = path / "azure_storage.yaml"
    target.write_text(yaml.safe_dump(config))
    return target


def managed_identity_reply(token: str) -> Callable[[Request], Reply]:
    """The App Service managed identity endpoint `IDENTITY_ENDPOINT` names: a GET carrying the
    `X-IDENTITY-HEADER` secret gets a storage token that stays valid for an hour."""

    def respond(request: Request) -> Reply:
        assert request.method == "GET", request.method
        assert parse_qs(urlsplit(request.target).query)["resource"] == ["https://storage.azure.com"], request.target
        return Reply(
            body=json.dumps(
                {
                    "access_token": token,
                    "expires_on": str(int(time.time()) + 3600),
                    "resource": "https://storage.azure.com",
                    "token_type": "Bearer",
                }
            ).encode()
        )

    return respond


def azure_storage_environment(sink_url: str, cert_file: Path) -> Mapping[str, str]:
    port: Final = urlsplit(sink_url).port
    return MappingProxyType(
        {
            "AZURE_STORAGE_ACCOUNT_NAME": ACCOUNT,
            "AZURE_STORAGE_FILE_SYSTEM": FILE_SYSTEM,
            "AZURE_STORAGE_ACCOUNT_KEY": ACCOUNT_KEY,
            "AZURE_STORAGE_ENDPOINT_SUFFIX": f"core.localhost:{port}",
            "SSL_CERT_FILE": str(cert_file),
        }
    )


def collect_files(sink: RecordingDataLakeSink, count: int, seconds: float = 60) -> tuple[dict[str, JsonValue], ...]:
    """Wait until `count` flushed files exist, then return every stored payload."""
    eventually(lambda: len(sink.stored()), lambda total: total >= count, seconds=seconds)
    return tuple(sink.payloads().values())
