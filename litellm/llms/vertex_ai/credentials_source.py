import base64
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Final, NoReturn, TypeAlias, TypeVar

from pydantic import TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.secret_redaction import redact_string


@dataclass(frozen=True, slots=True)
class VertexCredentialsJson:
    value: Mapping[str, object]
    path: str | None


@dataclass(frozen=True, slots=True)
class VertexCredentialsFileUnreadable:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class VertexCredentialsFileInvalid:
    path: str
    problem: str


@dataclass(frozen=True, slots=True)
class VertexCredentialsInlineNotJson:
    detail: str
    hint: str


@dataclass(frozen=True, slots=True)
class VertexCredentialsUnusable:
    problem: str


@dataclass(frozen=True, slots=True)
class _InvalidJson:
    detail: str


@dataclass(frozen=True, slots=True)
class _JsonNotAnObject:
    pass


VertexCredentialsFailure: TypeAlias = (
    VertexCredentialsFileUnreadable
    | VertexCredentialsFileInvalid
    | VertexCredentialsInlineNotJson
    | VertexCredentialsUnusable
)
VertexCredentialsSource: TypeAlias = VertexCredentialsJson | VertexCredentialsFailure
_VertexCredentialsFile: TypeAlias = (
    VertexCredentialsJson | VertexCredentialsFileUnreadable | VertexCredentialsFileInvalid
)
_ParsedJson: TypeAlias = Mapping[str, object] | _InvalidJson | _JsonNotAnObject
_Credentials = TypeVar("_Credentials")


_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object])
_AWS_ENVIRONMENT_ID_PATTERN: Final = re.compile(r"^aws\d+$")
_MAX_CREDENTIAL_SOURCE_DEPTH: Final = 8
_UNTRUSTED_INLINE_VERTEX_CREDENTIALS: Final[ContextVar[frozenset[str]]] = ContextVar(
    "litellm_untrusted_inline_vertex_credentials",
    default=frozenset(),
)


_INLINE_JSON_LEADING_NOISE: Final = " \t\r\n﻿\"'"
_BASE64_PREFIX: Final = "base64:"
_MAX_LOGGED_PATH_LENGTH: Final = 260
_MAX_CREDENTIALS_FILE_CHARACTERS: Final = 1 << 20
_NOT_A_JSON_OBJECT: Final = "is JSON but not a JSON object, it may be quoted or encoded twice"
_PRIVATE_KEY_HINT: Final = "Check for unescaped newlines in private_key."
_LEADING_NOISE_HINT: Final = "Remove the quotes or byte-order mark before the opening `{`."
_FILE_FAILURE_MESSAGE: Final = (
    "Unable to load the vertex credentials file. LiteLLM's log names the path and the reason."
)


def _parse_json_object(raw: str | bytes) -> _ParsedJson:
    try:
        return _JSON_OBJECT_ADAPTER.validate_json(raw)
    except RecursionError:
        return _InvalidJson("JSON nesting exceeds maximum depth")
    except ValidationError as e:
        errors: Final = e.errors()
        if any(error["type"] == "json_invalid" for error in errors):
            return _InvalidJson("; ".join(error["msg"] for error in errors))
        return _JsonNotAnObject()


def _read_json_file(path: str) -> _VertexCredentialsFile:
    try:
        with open(path, encoding="utf-8") as f:
            contents: Final = f.read(_MAX_CREDENTIALS_FILE_CHARACTERS + 1)
    except OSError as e:
        return VertexCredentialsFileUnreadable(path, f"{e.strerror or 'OS error'} ({type(e).__name__})")
    except UnicodeDecodeError:
        return VertexCredentialsFileInvalid(path, "is not UTF-8 text")
    except ValueError as e:
        return VertexCredentialsFileUnreadable(path, f"{e} ({type(e).__name__})")

    if len(contents) > _MAX_CREDENTIALS_FILE_CHARACTERS:
        return VertexCredentialsFileInvalid(
            path, f"is over {_MAX_CREDENTIALS_FILE_CHARACTERS} characters, larger than any credentials file"
        )
    parsed: Final = _parse_json_object(contents)
    match parsed:
        case _InvalidJson(detail=detail):
            return VertexCredentialsFileInvalid(path, f"is not valid JSON: {detail}. {_PRIVATE_KEY_HINT}")
        case _JsonNotAnObject():
            return VertexCredentialsFileInvalid(path, _NOT_A_JSON_OBJECT)
        case _:
            return VertexCredentialsJson(parsed, path)


def _is_inline_credentials_json(credentials: str) -> bool:
    return credentials.lstrip(_INLINE_JSON_LEADING_NOISE).startswith("{")


def _is_base64_encoded_json(credentials: str) -> bool:
    encoded: Final = "".join(credentials.split()).strip("\"'").removeprefix(_BASE64_PREFIX)
    standard_alphabet: Final = encoded.replace("-", "+").replace("_", "/")
    try:
        decoded: Final = base64.b64decode(standard_alphabet + "=" * (-len(encoded) % 4), validate=True)
    except ValueError:
        return False
    return isinstance(_parse_json_object(decoded), Mapping)


def _load_inline_credentials(credentials: str) -> VertexCredentialsSource:
    inline: Final = _parse_json_object(credentials)
    if isinstance(inline, Mapping):
        return VertexCredentialsJson(inline, None)
    if os.path.isfile(credentials):
        return _read_json_file(credentials)

    match inline:
        case _JsonNotAnObject():
            return VertexCredentialsUnusable(_NOT_A_JSON_OBJECT)
        case _InvalidJson(detail=detail) if credentials.lstrip().startswith("{"):
            return VertexCredentialsInlineNotJson(detail, _PRIVATE_KEY_HINT)
        case _InvalidJson(detail=detail):
            return VertexCredentialsInlineNotJson(detail, _LEADING_NOISE_HINT)
        case _:  # pragma: no cover - exhaustiveness guard, unreachable while the union holds
            assert_never(inline)  # pragma: no cover


def load_vertex_credentials_source(credentials: str) -> VertexCredentialsSource:
    if not credentials.strip():
        return VertexCredentialsUnusable("is empty")

    inline_first: Final = _is_inline_credentials_json(credentials)
    verbose_logger.debug(
        "Vertex: Loading vertex credentials, is_file_path=%s, current dir %s", not inline_first, os.getcwd()
    )
    if inline_first:
        return _load_inline_credentials(credentials)
    if _is_base64_encoded_json(credentials):
        return VertexCredentialsUnusable("is base64-encoded JSON, not the JSON itself")
    return _read_json_file(credentials)


def vertex_credentials_file_version(path: str) -> str | None:
    try:
        stat: Final = os.stat(path)
    except (OSError, ValueError):
        return None
    return f"{stat.st_ino}:{stat.st_mtime_ns}:{stat.st_size}"


def _file_credential_rejection(field_name: str, detail: str) -> ValueError:
    return ValueError(
        f"Rejected Request: {field_name} {detail}. "
        f"Set it in the proxy config.yaml, or set {field_name} to the path of a credentials file on the proxy host."
    )


def _mapping_object(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return _JSON_OBJECT_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _canonical_credentials_digest(credentials: Mapping[str, object]) -> str:
    try:
        serialized: Final = json.dumps(dict(credentials), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        fallback: Final = repr(sorted((str(k), repr(v)) for k, v in credentials.items()))
        return hashlib.sha256(fallback.encode("utf-8")).hexdigest()


def _inline_credentials_mapping(credentials: object) -> Mapping[str, object] | None:
    if isinstance(credentials, str):
        parsed: Final = _parse_json_object(credentials) if _is_inline_credentials_json(credentials) else None
        return parsed if isinstance(parsed, Mapping) else None
    return _mapping_object(credentials)


def set_caller_supplied_vertex_credentials(values: Iterable[object]) -> Token[frozenset[str]]:
    digests: Final = frozenset(
        _canonical_credentials_digest(mapping)
        for value in values
        if (mapping := _inline_credentials_mapping(value)) is not None
    )
    return _UNTRUSTED_INLINE_VERTEX_CREDENTIALS.set(digests)


def reset_caller_supplied_vertex_credentials(token: Token[frozenset[str]]) -> None:
    _UNTRUSTED_INLINE_VERTEX_CREDENTIALS.reset(token)


def is_caller_supplied_vertex_credentials(credentials: Mapping[str, object]) -> bool:
    active: Final = _UNTRUSTED_INLINE_VERTEX_CREDENTIALS.get()
    return bool(active) and _canonical_credentials_digest(credentials) in active


def _validate_external_account_source(credential_source: object, *, field_name: str) -> None:
    source: Final = _mapping_object(credential_source)
    if source is None:
        raise _file_credential_rejection(
            field_name,
            "has a missing or malformed external_account credential_source",
        )
    if "file" in source or "certificate" in source:
        raise _file_credential_rejection(
            field_name,
            "names a credential_source.file or credential_source.certificate, "
            "a file on the proxy host, and cannot be set in a request body or through the API",
        )
    if "executable" in source:
        executable: Final = _mapping_object(source["executable"])
        if executable is None or "environment_id" in source:
            raise _file_credential_rejection(
                field_name,
                "has a malformed external_account credential_source.executable",
            )
        if executable.get("output_file") is not None:
            raise _file_credential_rejection(
                field_name,
                "names a credential_source.executable.output_file, "
                "a file on the proxy host, and cannot be set in a request body or through the API",
            )
        command: Final = executable.get("command")
        if not isinstance(command, str) or not command.strip():
            raise _file_credential_rejection(
                field_name,
                "has a malformed external_account credential_source.executable",
            )
        return
    if "environment_id" in source:
        environment_id: Final = source["environment_id"]
        if isinstance(environment_id, str) and _AWS_ENVIRONMENT_ID_PATTERN.match(environment_id):
            return
        raise _file_credential_rejection(
            field_name,
            "has an unsupported external_account credential_source.environment_id",
        )
    if "url" in source:
        url: Final = source["url"]
        if isinstance(url, str) and url.strip():
            return
        raise _file_credential_rejection(
            field_name,
            "has a malformed external_account credential_source.url",
        )
    raise _file_credential_rejection(
        field_name,
        "has an unsupported or undecidable external_account credential_source",
    )


def _resolve_inline_credentials_root(credentials: object, *, field_name: str) -> Mapping[str, object] | None:
    if isinstance(credentials, str):
        if not _is_inline_credentials_json(credentials):
            return None
        parsed: Final = _parse_json_object(credentials)
        if not isinstance(parsed, Mapping):
            raise _file_credential_rejection(
                field_name,
                "contains malformed or undecidable inline Vertex credentials JSON",
            )
        return parsed
    if isinstance(credentials, Mapping):
        try:
            return _JSON_OBJECT_ADAPTER.validate_python(credentials)
        except ValidationError:
            raise _file_credential_rejection(
                field_name,
                "contains malformed inline Vertex credentials mapping",
            ) from None
    return None


def validate_inline_vertex_credentials(credentials: object, *, field_name: str = "vertex_credentials") -> None:
    root: Final = _resolve_inline_credentials_root(credentials, field_name=field_name)
    if root is None:
        return

    current: Mapping[str, object] = root  # rebind-ok: iteratively unwraps impersonation chain
    for _ in range(_MAX_CREDENTIAL_SOURCE_DEPTH + 1):
        cred_type = current.get("type")
        if cred_type == "external_account":
            _validate_external_account_source(current.get("credential_source"), field_name=field_name)
            return
        if cred_type == "impersonated_service_account":
            nested_source = _mapping_object(current.get("source_credentials"))
            if nested_source is None:
                raise _file_credential_rejection(
                    field_name,
                    "has a missing or malformed impersonated_service_account source_credentials",
                )
            current = nested_source
            continue
        return

    raise _file_credential_rejection(field_name, "exceeds the allowed credential nesting depth")


def names_proxy_file_credential_source(credentials: object) -> bool:
    try:
        validate_inline_vertex_credentials(credentials)
    except ValueError:
        return True
    return False


def credentials_use_proxy_file(creds: object) -> bool:
    try:
        from google.auth import (
            aws,
            external_account,
            external_account_authorized_user,
            identity_pool,
            impersonated_credentials,
            pluggable,
        )
        from google.auth.credentials import Credentials as GoogleCredentials
        from google.oauth2 import credentials as authorized_user_credentials
        from google.oauth2 import gdch_credentials, service_account
    except ImportError:
        return False

    current: object = creds  # rebind-ok: iteratively unwraps impersonation chain
    for _ in range(_MAX_CREDENTIAL_SOURCE_DEPTH + 1):
        if not isinstance(current, GoogleCredentials):
            return False
        if isinstance(current, impersonated_credentials.Credentials):
            current = getattr(current, "_source_credentials", None)
            continue
        if isinstance(current, identity_pool.Credentials):
            supplier = getattr(current, "_subject_token_supplier", None)
            url_supplier_type = getattr(identity_pool, "_UrlSupplier", None)
            return not (isinstance(url_supplier_type, type) and isinstance(supplier, url_supplier_type))
        if isinstance(current, pluggable.Credentials):
            return getattr(current, "_credential_source_executable_output_file", None) is not None
        if isinstance(
            current,
            (
                aws.Credentials,
                service_account.Credentials,
                authorized_user_credentials.Credentials,
                external_account_authorized_user.Credentials,
                gdch_credentials.ServiceAccountCredentials,
            ),
        ):
            return False
        return isinstance(current, external_account.Credentials)

    return True


def build_vertex_credentials(
    source: VertexCredentialsJson,
    build: Callable[[Mapping[str, object]], _Credentials],
    *,
    allow_inline_file_source: bool | None = None,
) -> _Credentials:
    import litellm

    enforce_inline: Final = (
        source.path is None
        and litellm.vertex_file_credential_source_config_only is not False
        and (
            allow_inline_file_source is False
            or (allow_inline_file_source is None and is_caller_supplied_vertex_credentials(source.value))
        )
    )
    if enforce_inline:
        validate_inline_vertex_credentials(source.value)
    if source.path is None:
        creds: Final = build(source.value)
        if enforce_inline and credentials_use_proxy_file(creds):
            raise _file_credential_rejection(
                "vertex_credentials",
                "resolves to a credential_source.file or credential_source.certificate on the proxy host",
            )
        return creds
    try:
        return build(source.value)
    except ValueError as e:
        rejected: Final = VertexCredentialsFileInvalid(source.path, f"holds credentials that cannot be used: {e}")
    raise_vertex_credentials_failure(rejected)


def _path_for_log(path: str) -> str:
    if len(path) > _MAX_LOGGED_PATH_LENGTH:
        return f"<a {len(path)}-character value>"
    return repr(redact_string(path))


def raise_vertex_credentials_failure(failure: VertexCredentialsFailure) -> NoReturn:
    match failure:
        case VertexCredentialsFileUnreadable():
            verbose_logger.error(
                "Vertex: cannot read the credentials file at %s: %s", _path_for_log(failure.path), failure.reason
            )
            raise ValueError(_FILE_FAILURE_MESSAGE)
        case VertexCredentialsFileInvalid():
            verbose_logger.error("Vertex: the credentials file at %s %s", _path_for_log(failure.path), failure.problem)
            raise ValueError(_FILE_FAILURE_MESSAGE)
        case VertexCredentialsInlineNotJson():
            raise ValueError(
                f"The inline `vertex_credentials` value is not valid JSON: {failure.detail}. {failure.hint}"
            )
        case VertexCredentialsUnusable():
            raise ValueError(
                f"The `vertex_credentials` value {failure.problem}. "
                "Set it to a readable file path, or to the credentials JSON itself."
            )
        case _:  # pragma: no cover - exhaustiveness guard, unreachable while the union holds
            assert_never(failure)  # pragma: no cover
