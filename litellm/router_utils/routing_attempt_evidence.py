"""Router-layer, request-scoped, bounded, sanitized routing attempt evidence for non-streaming calls.

Safe identifier contract and trust assumptions:
- ``deployment_id``: stable deployment attribution (non-URL string <= 256 chars without
  whitespace, control chars, forbidden delimiters, scheme prefixes, or credential-like
  segments). Treated as operator-configured deployment identity and preserved whenever
  structurally valid; otherwise omitted (``None``).
- ``provider``: ASCII provider slug (``[A-Za-z0-9._-]+``, max 64 chars, no credential
  prefix or scheme keywords); arbitrary/URL/control values are omitted.
- ``routed_model``, ``model_group``, ``original_model_group``: for URL-like endpoints
  (``://``), retains ONLY ``[provider_prefix/]<scheme>://<hostport>`` while excluding
  userinfo, arbitrary URL paths (including percent-encoded segments), query strings,
  fragments, and malformed/percent-encoded hosts or prefixes. Non-URL model strings
  exclude whitespace, control chars, forbidden delimiters, and segments with recognized
  credential prefixes. Heuristic filtering cannot establish that arbitrary caller- or
  operator-controlled identifiers are secret-free; it excludes known unsafe shapes.
- ``response_id``: arbitrary provider response IDs are conservatively omitted (``None``)
  in this scoped contribution because allowlist syntax checks alone cannot guarantee
  that an opaque provider-supplied string does not contain tokens or credentials.
- Raw API keys, auth headers, prompts, and upstream error bodies are never stored.

Ordering and completeness semantics:
- ``attempt_number`` assigns 1-based attempt **initiation order** within a single logical
  request. Within ``_Driver``, retries and fallbacks execute sequentially one step at a
  time (overlapping speculative attempts within one request are unsupported/out of scope).
  Excluded cache hits roll back the trailing initiation counter.
- ``routing_attempts_truncated`` is ``True`` only when intentional bounded retention
  (``max_retained=20``) dropped finalized records, never due to a recording failure.
- ``routing_attempts_complete`` is ``True`` only when every executed attempt in the request
  was recorded and published cleanly with zero bounded truncation and zero swallowed
  observability errors; otherwise ``False`` (best-effort across reachable metadata targets).
- ``routing_attempts_total`` is ``int`` when complete or when only clean bounded truncation
  occurred, and ``None`` when any observability error leaves the ledger incomplete so an
  uncertain partial count is never presented as the exact count of executed attempts.
"""

import copy
import time
from collections.abc import Sequence
from typing import Final, Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import BaseModel
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.hidden_params import (
    HiddenParamsModelView,
    get_hidden_params,
    get_hidden_params_storage,
    served_from_cache,
    set_hidden_param,
    set_hidden_params,
)
from litellm.types.llms.base import HiddenParams

ROUTING_ATTEMPTS_KEY: Final = "routing_attempts"
ROUTING_ATTEMPTS_TRUNCATED_KEY: Final = "routing_attempts_truncated"
ROUTING_ATTEMPTS_TOTAL_KEY: Final = "routing_attempts_total"
ROUTING_ATTEMPTS_COMPLETE_KEY: Final = "routing_attempts_complete"
MAX_ROUTING_ATTEMPTS_RETAINED: Final = 20

_RESERVED_EVIDENCE_KEYS: Final = frozenset(
    {
        ROUTING_ATTEMPTS_KEY,
        ROUTING_ATTEMPTS_TRUNCATED_KEY,
        ROUTING_ATTEMPTS_TOTAL_KEY,
        ROUTING_ATTEMPTS_COMPLETE_KEY,
    }
)
_MIN_HTTP_STATUS: Final = 100
_MAX_HTTP_STATUS: Final = 599
_MIN_PRINTABLE_ORD: Final = 32
_MAX_PROVIDER_LEN: Final = 64
_MAX_DEPLOYMENT_ID_LEN: Final = 256
_FORBIDDEN_IDENTIFIER_CHARS: Final = frozenset("@?#%=;\\")
_FORBIDDEN_SCHEME_PREFIXES: Final = ("http:", "https:", "ws:", "wss:", "ftp:")
_SECRET_PREFIXES_LOWER: Final = (
    "sk-",
    "sk_",
    "pk_live_",
    "pk_test_",
    "rk_live_",
    "rk_test_",
    "bearer ",
    "token-",
    "token_",
    "tok-",
    "tok_",
    "secret-",
    "secret_",
    "api-key-",
    "api_key_",
    "apikey-",
    "apikey_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "xoxb-",
    "xoxp-",
)
_SECRET_PREFIXES_EXACT: Final = ("eyJ", "AIza", "AKIA", "ASIA")

RoutingAttemptType: TypeAlias = Literal["initial", "retry", "fallback"]
RoutingAttemptOutcome: TypeAlias = Literal["success", "error", "blocked", "cancelled"]


class RoutingAttemptRecord(TypedDict):
    attempt_number: ReadOnly[int]
    attempt_type: ReadOnly[RoutingAttemptType]
    model_group: ReadOnly[str | None]
    original_model_group: ReadOnly[NotRequired[str | None]]
    deployment_id: ReadOnly[str | None]
    provider: ReadOnly[str | None]
    routed_model: ReadOnly[str | None]
    retry_count: ReadOnly[int]
    fallback_depth: ReadOnly[int]
    outcome: ReadOnly[RoutingAttemptOutcome]
    error_class: ReadOnly[str | None]
    http_status_code: ReadOnly[int | None]
    response_id: ReadOnly[str | None]
    duration_ms: ReadOnly[float]


class RoutingAttemptSnapshot(TypedDict):
    routing_attempts: ReadOnly[tuple[RoutingAttemptRecord, ...]]
    routing_attempts_truncated: ReadOnly[bool]
    routing_attempts_total: ReadOnly[int | None]
    routing_attempts_complete: ReadOnly[bool]


def _has_unsafe_chars(value: str) -> bool:
    return any(ord(ch) < _MIN_PRINTABLE_ORD or ch.isspace() for ch in value)


def _is_ascii_slug_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._-")


def _segment_looks_like_secret(segment: str) -> bool:
    trimmed: Final = segment.strip()
    if not trimmed:
        return False
    if trimmed.startswith(_SECRET_PREFIXES_EXACT):
        return True
    return trimmed.lower().startswith(_SECRET_PREFIXES_LOWER)


def _looks_like_secret_token(value: str) -> bool:
    trimmed: Final = value.strip()
    if not trimmed:
        return False
    return any(_segment_looks_like_secret(part) for part in trimmed.split("/"))


def _is_valid_scheme(scheme: str) -> bool:
    if not scheme or not scheme[0].isascii() or not scheme[0].isalpha():
        return False
    return all(ch.isascii() and (ch.isalnum() or ch in "+-.") for ch in scheme)


def _is_valid_provider_prefix(prefix: str) -> bool:
    if not prefix:
        return True
    if len(prefix) > _MAX_PROVIDER_LEN or _has_unsafe_chars(prefix) or _looks_like_secret_token(prefix):
        return False
    return all(_is_ascii_slug_char(ch) for ch in prefix)


def _sanitize_url_component(prefix: str, candidate_url: str) -> str | None:
    try:
        parts: Final = urlsplit(candidate_url)
        hostname: Final = parts.hostname
        _ = parts.port
    except ValueError:
        return None
    if not parts.scheme or not _is_valid_scheme(parts.scheme):
        return None
    if not parts.netloc or not hostname:
        return None
    if "%" in parts.scheme or "%" in parts.netloc or "%" in hostname:
        return None
    _, _, hostport = parts.netloc.rpartition("@")
    if not hostport or "@" in hostport or _has_unsafe_chars(hostport):
        return None
    if _looks_like_secret_token(hostport) or any(ch in hostport for ch in _FORBIDDEN_IDENTIFIER_CHARS):
        return None
    # Intentionally exclude URL path, query, and fragment to prevent retaining encoded path secrets.
    clean_url: Final = f"{parts.scheme}://{hostport}"
    return f"{prefix}/{clean_url}" if prefix else clean_url


def sanitize_routed_model(raw_model: object) -> str | None:
    if not isinstance(raw_model, str):
        return None
    stripped: Final = raw_model.strip()
    if not stripped or _has_unsafe_chars(stripped):
        return None
    if "://" in stripped:
        before, _, after = stripped.partition("://")
        prefix, _, scheme = before.rpartition("/") if "/" in before else ("", "", before)
        if not _is_valid_provider_prefix(prefix) or not _is_valid_scheme(scheme):
            return None
        return _sanitize_url_component(prefix, f"{scheme}://{after}")
    if _looks_like_secret_token(stripped):
        return None
    lowered: Final = stripped.lower()
    if any(ch in _FORBIDDEN_IDENTIFIER_CHARS for ch in stripped) or lowered.startswith(_FORBIDDEN_SCHEME_PREFIXES):
        return None
    return stripped


def sanitize_provider(raw_provider: object) -> str | None:
    if not isinstance(raw_provider, str):
        return None
    stripped: Final = raw_provider.strip()
    if not _is_valid_provider_prefix(stripped) or not stripped:
        return None
    if stripped.lower() in {"http", "https", "ws", "wss", "ftp"}:
        return None
    return stripped


def sanitize_deployment_id(raw_id: object) -> str | None:
    if not isinstance(raw_id, str):
        return None
    stripped: Final = raw_id.strip()
    if not stripped or len(stripped) > _MAX_DEPLOYMENT_ID_LEN:
        return None
    if _has_unsafe_chars(stripped) or _looks_like_secret_token(stripped):
        return None
    if "://" in stripped or any(ch in _FORBIDDEN_IDENTIFIER_CHARS for ch in stripped):
        return None
    if stripped.lower().startswith(_FORBIDDEN_SCHEME_PREFIXES):
        return None
    return stripped


def extract_http_status_code(source: object) -> int | None:
    try:
        mapped: Final = as_str_mapping(source)
        candidates: Final[tuple[object, ...]] = (
            getattr(source, "status_code", None),
            getattr(getattr(source, "response", None), "status_code", None),
            mapped.get("status_code") if mapped is not None else None,
        )
        for code in candidates:
            if isinstance(code, int) and not isinstance(code, bool) and _MIN_HTTP_STATUS <= code <= _MAX_HTTP_STATUS:
                return code
    except Exception:  # noqa: BLE001  # observability must never fail on custom error/response attributes
        return None
    return None


def extract_response_id(response: object) -> str | None:
    """Conservatively omit arbitrary provider response IDs (syntax checks cannot exclude embedded secrets)."""
    _ = response
    return None


def classify_attempt_type(*, retry_count: int, fallback_depth: int, is_fallback: bool) -> RoutingAttemptType:
    if retry_count > 0:
        return "retry"
    if is_fallback or fallback_depth > 0:
        return "fallback"
    return "initial"


def bounded_records(
    records: Sequence[RoutingAttemptRecord], max_retained: int = MAX_ROUTING_ATTEMPTS_RETAINED
) -> tuple[tuple[RoutingAttemptRecord, ...], bool]:
    if max_retained < 1:
        return (), bool(records)
    if len(records) <= max_retained:
        return tuple(records), False
    if max_retained == 1:
        return (records[-1],), True
    return (records[0], *records[-(max_retained - 1) :]), True


def _clone_record(record: RoutingAttemptRecord) -> RoutingAttemptRecord:
    original: Final = record.get("original_model_group")
    if "original_model_group" in record:
        return {
            "attempt_number": record["attempt_number"],
            "attempt_type": record["attempt_type"],
            "model_group": record["model_group"],
            "original_model_group": original,
            "deployment_id": record["deployment_id"],
            "provider": record["provider"],
            "routed_model": record["routed_model"],
            "retry_count": record["retry_count"],
            "fallback_depth": record["fallback_depth"],
            "outcome": record["outcome"],
            "error_class": record["error_class"],
            "http_status_code": record["http_status_code"],
            "response_id": record["response_id"],
            "duration_ms": record["duration_ms"],
        }
    return {
        "attempt_number": record["attempt_number"],
        "attempt_type": record["attempt_type"],
        "model_group": record["model_group"],
        "deployment_id": record["deployment_id"],
        "provider": record["provider"],
        "routed_model": record["routed_model"],
        "retry_count": record["retry_count"],
        "fallback_depth": record["fallback_depth"],
        "outcome": record["outcome"],
        "error_class": record["error_class"],
        "http_status_code": record["http_status_code"],
        "response_id": record["response_id"],
        "duration_ms": record["duration_ms"],
    }


def _clone_snapshot(snapshot: RoutingAttemptSnapshot) -> RoutingAttemptSnapshot:
    return {
        "routing_attempts": tuple(_clone_record(record) for record in snapshot["routing_attempts"]),
        "routing_attempts_truncated": snapshot["routing_attempts_truncated"],
        "routing_attempts_total": snapshot["routing_attempts_total"],
        "routing_attempts_complete": snapshot["routing_attempts_complete"],
    }


def _logged_exception_class(error: BaseException) -> str:
    try:
        from litellm.exceptions import logged_class_name

        return logged_class_name(error)
    except Exception:  # noqa: BLE001  # observability must never fail while classifying exceptions
        return type(error).__name__


def clear_routing_evidence_from_metadata(bucket: object) -> None:
    if not isinstance(bucket, dict):
        return
    for key in _RESERVED_EVIDENCE_KEYS:
        if key in bucket:
            del bucket[key]  # rebind-ok: clear stale router-owned keys


def _write_snapshot_to_metadata(bucket: object, snapshot: RoutingAttemptSnapshot) -> None:
    if not isinstance(bucket, dict):
        return
    bucket[ROUTING_ATTEMPTS_KEY] = snapshot[ROUTING_ATTEMPTS_KEY]  # rebind-ok: metadata target
    bucket[ROUTING_ATTEMPTS_TRUNCATED_KEY] = snapshot[ROUTING_ATTEMPTS_TRUNCATED_KEY]  # rebind-ok: metadata target
    bucket[ROUTING_ATTEMPTS_TOTAL_KEY] = snapshot[ROUTING_ATTEMPTS_TOTAL_KEY]  # rebind-ok: metadata target
    bucket[ROUTING_ATTEMPTS_COMPLETE_KEY] = snapshot[ROUTING_ATTEMPTS_COMPLETE_KEY]  # rebind-ok: metadata target


def _write_snapshot_to_response(response: object, snapshot: RoutingAttemptSnapshot) -> None:
    if response is None:
        return
    set_hidden_param(response, ROUTING_ATTEMPTS_KEY, snapshot[ROUTING_ATTEMPTS_KEY])
    set_hidden_param(response, ROUTING_ATTEMPTS_TRUNCATED_KEY, snapshot[ROUTING_ATTEMPTS_TRUNCATED_KEY])
    set_hidden_param(response, ROUTING_ATTEMPTS_TOTAL_KEY, snapshot[ROUTING_ATTEMPTS_TOTAL_KEY])
    set_hidden_param(response, ROUTING_ATTEMPTS_COMPLETE_KEY, snapshot[ROUTING_ATTEMPTS_COMPLETE_KEY])


def _has_evidence_keys(bucket: object) -> bool:
    return isinstance(bucket, dict) and any(key in bucket for key in _RESERVED_EVIDENCE_KEYS)


def _set_metadata_incomplete(bucket: object) -> None:
    if not isinstance(bucket, dict):
        return
    bucket[ROUTING_ATTEMPTS_COMPLETE_KEY] = False  # rebind-ok: downgrade completeness
    bucket[ROUTING_ATTEMPTS_TOTAL_KEY] = None  # rebind-ok: uncertain attempt total


def _downgrade_metadata_target(bucket: object, fallback_snapshot: RoutingAttemptSnapshot) -> None:
    try:
        if _has_evidence_keys(bucket):
            _set_metadata_incomplete(bucket)
        else:
            _write_snapshot_to_metadata(bucket, fallback_snapshot)
    except Exception:  # noqa: BLE001  # best-effort downgrade only
        return


def _downgrade_response_target(response: object, fallback_snapshot: RoutingAttemptSnapshot) -> None:
    if response is None:
        return
    try:
        hidden: Final = get_hidden_params(response)
        if _has_evidence_keys(hidden):
            set_hidden_param(response, ROUTING_ATTEMPTS_COMPLETE_KEY, False)
            set_hidden_param(response, ROUTING_ATTEMPTS_TOTAL_KEY, None)
        else:
            _write_snapshot_to_response(response, fallback_snapshot)
    except Exception:  # noqa: BLE001  # best-effort downgrade only
        return


def mark_targets_incomplete(*, metadata_targets: tuple[object, ...] = (), response: object = None) -> None:
    """Downgrade completeness on reachable targets when normal publication fails."""
    fallback_snapshot: Final[RoutingAttemptSnapshot] = {
        "routing_attempts": (),
        "routing_attempts_truncated": False,
        "routing_attempts_total": None,
        "routing_attempts_complete": False,
    }
    for target in metadata_targets:
        _downgrade_metadata_target(target, fallback_snapshot)
    _downgrade_response_target(response, fallback_snapshot)


def _shallow_clone_response(response: object) -> object:
    if isinstance(response, BaseModel):
        return response.model_copy(deep=False)
    mapped: Final = as_str_mapping(response)
    if mapped is not None:
        return dict(mapped)
    return copy.copy(response)


def _clone_response_without_shared_hidden_params(response: object, *, keep_evidence: bool) -> object:
    storage: Final = get_hidden_params_storage(response)
    if storage is None:
        return response
    cloned: Final = _shallow_clone_response(response)
    if isinstance(storage, HiddenParams):
        copied_model: Final = storage.model_copy(deep=False)
        view: Final = HiddenParamsModelView(copied_model)
        existing_headers: Final = as_str_mapping(view.get("additional_headers"))
        if existing_headers is not None:
            view["additional_headers"] = dict(existing_headers)
        if not keep_evidence:
            for key in _RESERVED_EVIDENCE_KEYS:
                if key in view:
                    del view[key]
        set_hidden_params(cloned, copied_model)
        return cloned

    copied_dict: Final[dict[str, object]] = {}  # mutable-ok: isolated hidden params dict for cloned response
    for key, val in storage.items():
        if not keep_evidence and key in _RESERVED_EVIDENCE_KEYS:
            continue
        copied_headers = as_str_mapping(val) if key == "additional_headers" else None
        copied_dict[key] = dict(copied_headers) if copied_headers is not None else val
    set_hidden_params(cloned, copied_dict)
    return cloned


def prepare_cached_response_for_evidence(response: object, *, keep_evidence: bool) -> object:
    if response is None:
        return None
    if not served_from_cache(response):
        return response
    hidden: Final = get_hidden_params(response)
    has_reserved: Final = hidden is not None and any(key in hidden for key in _RESERVED_EVIDENCE_KEYS)
    if not has_reserved and not keep_evidence:
        return response
    return _clone_response_without_shared_hidden_params(response, keep_evidence=keep_evidence)


class ActiveRoutingAttempt:
    def __init__(
        self,
        ledger: "RoutingAttemptLedger",
        *,
        attempt_number: int,
        attempt_type: RoutingAttemptType,
        model_group: str | None,
        original_model_group: str | None,
        deployment_id: str | None,
        provider: str | None,
        routed_model: str | None,
        retry_count: int,
        fallback_depth: int,
        metadata_targets: tuple[object, ...] = (),
    ) -> None:
        self._ledger: Final = ledger
        self._attempt_number: Final = attempt_number
        self._attempt_type: Final = attempt_type
        self._model_group: Final = model_group
        self._original_model_group: Final = original_model_group
        self._deployment_id: Final = deployment_id
        self._provider: Final = provider
        self._routed_model: Final = routed_model
        self._retry_count: Final = retry_count
        self._fallback_depth: Final = fallback_depth
        self._metadata_targets: Final = metadata_targets
        self._started_ns: Final = time.monotonic_ns()
        self._finalized: bool = False
        self._discarded: bool = False

    def _duration_ms(self) -> float:
        return round(max(0, time.monotonic_ns() - self._started_ns) / 1_000_000.0, 3)

    def _finish(
        self,
        *,
        outcome: RoutingAttemptOutcome,
        error_class: str | None = None,
        http_status_code: int | None = None,
        response_id: str | None = None,
        response: object = None,
    ) -> bool:
        if self._finalized or self._discarded:
            return False
        self._finalized = True
        duration_ms: Final = self._duration_ms()
        record: Final[RoutingAttemptRecord] = (
            {
                "attempt_number": self._attempt_number,
                "attempt_type": self._attempt_type,
                "model_group": self._model_group,
                "original_model_group": self._original_model_group,
                "deployment_id": self._deployment_id,
                "provider": self._provider,
                "routed_model": self._routed_model,
                "retry_count": self._retry_count,
                "fallback_depth": self._fallback_depth,
                "outcome": outcome,
                "error_class": error_class,
                "http_status_code": http_status_code,
                "response_id": response_id,
                "duration_ms": duration_ms,
            }
            if self._original_model_group is not None
            else {
                "attempt_number": self._attempt_number,
                "attempt_type": self._attempt_type,
                "model_group": self._model_group,
                "deployment_id": self._deployment_id,
                "provider": self._provider,
                "routed_model": self._routed_model,
                "retry_count": self._retry_count,
                "fallback_depth": self._fallback_depth,
                "outcome": outcome,
                "error_class": error_class,
                "http_status_code": http_status_code,
                "response_id": response_id,
                "duration_ms": duration_ms,
            }
        )
        self._ledger.record_finalized(record)
        self._ledger.publish_snapshot(
            response=response,
            metadata_targets=self._metadata_targets,
        )
        return True

    def discard_cache_hit(self) -> bool:
        if self._finalized or self._discarded:
            return False
        self._discarded = True
        self._ledger.rollback_attempt_number(self._attempt_number)
        return True

    def finalize_success(self, response: object) -> bool:
        return self._finish(
            outcome="success",
            http_status_code=extract_http_status_code(response),
            response_id=extract_response_id(response),
            response=response,
        )

    def finalize_blocked(self, response: object) -> bool:
        return self._finish(
            outcome="blocked",
            http_status_code=extract_http_status_code(response),
            response_id=extract_response_id(response),
            response=response,
        )

    def finalize_error(self, error: BaseException) -> bool:
        return self._finish(
            outcome="error",
            error_class=_logged_exception_class(error),
            http_status_code=extract_http_status_code(error),
        )

    def finalize_cancelled(self, error: BaseException | None = None) -> bool:
        error_class: Final = _logged_exception_class(error) if error is not None else "CancelledError"
        return self._finish(outcome="cancelled", error_class=error_class)


class RoutingAttemptLedger:
    """Request-scoped, bounded, copy-on-publish ledger of sequential router attempts."""

    def __init__(self, max_retained: int = MAX_ROUTING_ATTEMPTS_RETAINED) -> None:
        self._max_retained: Final = max_retained
        self._records: tuple[RoutingAttemptRecord, ...] = ()
        self._recorded_count: int = 0
        self._next_attempt_number: int = 1
        self._truncated: bool = False
        self._incomplete: bool = False

    @property
    def total_count(self) -> int | None:
        return None if self._incomplete else self._recorded_count

    @property
    def is_truncated(self) -> bool:
        return self._truncated

    @property
    def is_incomplete(self) -> bool:
        return self._incomplete

    @property
    def has_evidence(self) -> bool:
        return self._recorded_count > 0 or self._incomplete or self._truncated

    def mark_incomplete(self) -> None:
        self._incomplete = True

    def start_attempt(
        self,
        *,
        attempt_type: RoutingAttemptType,
        model_group: str | None,
        original_model_group: str | None,
        deployment_id: str | None,
        provider: str | None,
        routed_model: str | None,
        retry_count: int,
        fallback_depth: int,
        metadata_targets: tuple[object, ...] = (),
    ) -> ActiveRoutingAttempt:
        number: Final = self._next_attempt_number
        self._next_attempt_number += 1
        return ActiveRoutingAttempt(
            self,
            attempt_number=number,
            attempt_type=attempt_type,
            model_group=model_group,
            original_model_group=original_model_group,
            deployment_id=deployment_id,
            provider=provider,
            routed_model=routed_model,
            retry_count=retry_count,
            fallback_depth=fallback_depth,
            metadata_targets=metadata_targets,
        )

    def rollback_attempt_number(self, number: int) -> None:
        if number == self._next_attempt_number - 1:
            self._next_attempt_number = number

    def record_finalized(self, record: RoutingAttemptRecord) -> RoutingAttemptSnapshot:
        try:
            cloned: Final = _clone_record(record)
            retained, did_truncate = bounded_records((*self._records, cloned), self._max_retained)
        except Exception:
            self.mark_incomplete()
            raise
        self._records = retained
        self._recorded_count += 1
        if did_truncate:
            self._truncated = True
        try:
            return self._build_snapshot()
        except Exception:
            self.mark_incomplete()
            raise

    def _build_snapshot(self) -> RoutingAttemptSnapshot:
        truncated: Final = self._truncated
        complete: Final = not self._incomplete and not truncated
        total: Final[int | None] = None if self._incomplete else self._recorded_count
        cloned_records: Final = tuple(_clone_record(record) for record in self._records)
        return {
            "routing_attempts": cloned_records,
            "routing_attempts_truncated": truncated,
            "routing_attempts_total": total,
            "routing_attempts_complete": complete,
        }

    def snapshot(self) -> RoutingAttemptSnapshot | None:
        if not self.has_evidence:
            return None
        return self._build_snapshot()

    def publish_snapshot(
        self,
        snapshot: RoutingAttemptSnapshot | None = None,
        *,
        response: object = None,
        metadata_targets: tuple[object, ...] = (),
    ) -> RoutingAttemptSnapshot | None:
        if snapshot is None and not self.has_evidence:
            for target in metadata_targets:
                clear_routing_evidence_from_metadata(target)
            return None
        try:
            seen_ids: Final[set[int]] = set()  # mutable-ok: deduplicates shared metadata dicts per publish call
            for target in metadata_targets:
                if not _is_dict_target(target):
                    continue
                target_id = id(target)
                if target_id in seen_ids:
                    continue
                seen_ids.add(target_id)
                target_snapshot = self._build_snapshot() if snapshot is None else _clone_snapshot(snapshot)
                _write_snapshot_to_metadata(target, target_snapshot)
            if response is not None:
                response_snapshot: Final = self._build_snapshot() if snapshot is None else _clone_snapshot(snapshot)
                _write_snapshot_to_response(response, response_snapshot)
            return self._build_snapshot() if snapshot is None else _clone_snapshot(snapshot)
        except Exception:
            self.mark_incomplete()
            raise


def _is_dict_target(target: object) -> bool:
    return isinstance(target, dict)
