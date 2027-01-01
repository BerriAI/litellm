import re
from collections.abc import Callable, ItemsView, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Final

from pydantic import BaseModel

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.secret_redaction import REDACTED

_DEFAULT_SENSITIVE_PATTERNS: Final = frozenset(
    (
        "password",
        "passphrase",
        "passwd",
        "pwd",
        "secret",
        "key",
        "token",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "credential",
        "dsn",
        # Plural forms: Vertex uses ``vertex_credentials`` and key lists use
        # ``api_keys``; segment-exact matching otherwise misses both because
        # "credential" != "credentials" and "key" != "keys".
        "passwords",
        "passphrases",
        "secrets",
        "keys",
        "authorizations",
        "cookies",
        "credentials",
        "access",
        "private",
        "certificate",
        "certificates",
        "fingerprint",
        "fingerprints",
        "tenancy",
        # Whole key names whose segments are not secret-shaped on their own,
        # but whose values routinely embed a password or a signing secret.
        "database_url",
        "db_url",
        "webhook_url",
        "slack_webhook_url",
    )
)


_CAMEL_BOUNDARY: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _object_items(data: Mapping[str, object]) -> ItemsView[str, object]:
    return data.items()


class SensitiveDataMasker:
    def __init__(
        self,
        sensitive_patterns: AbstractSet[str] | None = None,
        non_sensitive_overrides: AbstractSet[str] | None = None,
        visible_prefix: int = 4,
        visible_suffix: int = 4,
        mask_char: str = "*",
        mask_short_values: bool = True,
        extra_sensitive_patterns: AbstractSet[str] | None = None,
        split_camel_case: bool = False,
    ):
        self.sensitive_patterns = (sensitive_patterns or _DEFAULT_SENSITIVE_PATTERNS) | (
            extra_sensitive_patterns or frozenset()
        )
        # If any key segment matches one of these, the key is not considered sensitive
        # even if it also matches a sensitive pattern. For example, "input_cost_per_token"
        # contains "token" but "cost" overrides that — it's a pricing field, not a secret.
        self.non_sensitive_overrides = (
            non_sensitive_overrides if non_sensitive_overrides is not None else frozenset(("cost",))
        )

        self.visible_prefix = visible_prefix
        self.visible_suffix = visible_suffix
        self.mask_char = mask_char
        self.mask_short_values = mask_short_values
        self.split_camel_case = split_camel_case

    def mask_value(self, value: str) -> str:
        value_str: Final = str(value)
        if not value_str:
            return value
        if len(value_str) <= (self.visible_prefix + self.visible_suffix):
            return self.mask_char * len(value_str) if self.mask_short_values else value_str

        masked_length: Final = len(value_str) - (self.visible_prefix + self.visible_suffix)

        # Handle the case where visible_suffix is 0 to avoid showing the entire string
        if self.visible_suffix == 0:
            return f"{value_str[: self.visible_prefix]}{self.mask_char * masked_length}"
        else:
            return (
                f"{value_str[: self.visible_prefix]}{self.mask_char * masked_length}{value_str[-self.visible_suffix :]}"
            )

    _mask_value = mask_value

    def is_sensitive_key(self, key: str, excluded_keys: set[str] | None = None) -> bool:
        # Check if key is in excluded_keys first (exact match)
        if excluded_keys and key in excluded_keys:
            return False

        key_lower: Final = str(key).lower().replace("-", "_")
        camel_lower: Final = (
            _CAMEL_BOUNDARY.sub("_", str(key)).lower().replace("-", "_") if self.split_camel_case else key_lower
        )
        key_segments: Final = frozenset(key_lower.split("_")) | frozenset(camel_lower.split("_"))

        # If any segment matches a non-sensitive override, the key is not sensitive.
        # For example, "input_cost_per_token" contains "token" but also "cost",
        # so it should not be masked — it's a pricing field, not a secret.
        if any(override in key_segments for override in self.non_sensitive_overrides):
            return False

        result: Final = any(
            pattern in key_segments or pattern in (key_lower, camel_lower) for pattern in self.sensitive_patterns
        )
        return result

    def _mask_sequence(
        self,
        values: Sequence[object],
        depth: int,
        max_depth: int,
        excluded_keys: set[str] | None,
        key_is_sensitive: bool,
    ) -> Sequence[object]:
        masked_items: Final[list[object]] = []
        if depth >= max_depth:
            return values

        for item in values:
            if isinstance(item, Mapping):
                masked_items.append(self.mask_dict(dict(item), depth + 1, max_depth, excluded_keys))
            elif isinstance(item, list):
                masked_items.append(self._mask_sequence(item, depth + 1, max_depth, excluded_keys, key_is_sensitive))
            elif key_is_sensitive and isinstance(item, str):
                masked_items.append(self.mask_value(item))
            else:
                masked_items.append(
                    item if item is None or isinstance(item, (int, float, bool, str, list)) else str(item)
                )
        return masked_items

    def mask_dict(
        self,
        data: dict[str, Any],
        depth: int = 0,
        max_depth: int = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER,
        excluded_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        if depth >= max_depth:
            return data

        masked_data: Final[dict[str, object]] = {}
        for k, v in _object_items(data):
            try:
                key_is_sensitive = self.is_sensitive_key(k, excluded_keys)
                if isinstance(v, Mapping):
                    masked_data[k] = self.mask_dict(dict(v), depth + 1, max_depth, excluded_keys)
                elif isinstance(v, list):
                    masked_data[k] = self._mask_sequence(v, depth + 1, max_depth, excluded_keys, key_is_sensitive)
                elif hasattr(v, "__dict__") and not isinstance(v, type):
                    masked_data[k] = self.mask_dict(vars(v), depth + 1, max_depth, excluded_keys)
                elif key_is_sensitive:
                    str_value = str(v) if v is not None else ""
                    masked_data[k] = self.mask_value(str_value)
                else:
                    masked_data[k] = v if v is None or isinstance(v, (int, float, bool, str, list)) else str(v)
            except Exception:
                masked_data[k] = "<unable to serialize>"

        return masked_data

    def mask(self, data: object) -> object:
        if isinstance(data, Mapping):
            return self.mask_dict(dict(data))
        if isinstance(data, list):
            return self._mask_sequence(
                data,
                0,
                DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER,
                None,
                False,
            )
        return data


_default_masker: Final = SensitiveDataMasker()
_error_masker: Final = SensitiveDataMasker(visible_prefix=4, visible_suffix=0)


def mask_sensitive_structure(data: object) -> object:
    return _error_masker.mask(data)


def mask_credentials_in_payload(
    data: object,
    masker: SensitiveDataMasker = _default_masker,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER,
) -> object:
    """Return a copy of ``data`` where string values under sensitive-named keys
    are masked but every other value (``None``, ``int``, ``float``, ``bool``,
    ``bytes``, ``datetime``, tuples, sets, typed objects) is preserved by
    identity, and dicts/lists are rebuilt structurally.

    Use this for logging payloads that carry response data through to
    SpendLogs / OTel / Langfuse, where :meth:`SensitiveDataMasker.mask`'s
    config-dump semantics (``None`` -> ``"None"``, tuples stringified,
    objects flattened via ``__dict__``) would silently distort the record.

    A container referenced from several places in ``data`` is rebuilt once and
    referenced from the same places in the copy, so a shared subtree never
    fans out into independent copies, and a reference back into a container
    still being rebuilt (a cycle) becomes ``REDACTED``. A container nested past
    ``max_depth`` (``DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER`` by default) is replaced by
    ``REDACTED`` rather than returned unmasked.

    Sensitive-key detection is delegated to the shared
    :class:`SensitiveDataMasker` so pattern updates stay in one place.
    """
    return _PayloadWalker(masker, max_depth).walk(data, key_is_sensitive=False, depth=0)


@dataclass(frozen=True, slots=True)
class _PayloadWalker:
    masker: SensitiveDataMasker = _default_masker
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
    _memo: dict[tuple[int, bool], tuple[object, object]] = field(  # mutable-ok: memo of one walk, pins each keyed node
        default_factory=dict
    )

    def walk(self, node: object, key_is_sensitive: bool, depth: int) -> object:
        if not isinstance(node, (Mapping, list, tuple, BaseModel)):
            return self.masker.mask_value(node) if key_is_sensitive and isinstance(node, str) and node else node
        if depth >= self.max_depth:
            return REDACTED
        memo_key: Final = (id(node), key_is_sensitive and not isinstance(node, Mapping))
        cached: Final = self._memo.get(memo_key)
        if cached is not None:
            return cached[1]
        self._memo[memo_key] = (node, REDACTED)
        rebuilt: Final = self._rebuild(node, key_is_sensitive, depth)
        self._memo[memo_key] = (node, rebuilt)
        return rebuilt

    def _rebuild(
        self, node: Mapping[str, object] | Sequence[object] | BaseModel, key_is_sensitive: bool, depth: int
    ) -> object:
        if isinstance(node, BaseModel):
            return self.walk(node.model_dump(), key_is_sensitive, depth)
        if isinstance(node, Mapping):
            return {k: self.walk(v, self.masker.is_sensitive_key(k), depth + 1) for k, v in node.items()}
        if isinstance(node, tuple):
            return tuple(self.walk(item, key_is_sensitive, depth + 1) for item in node)
        return [self.walk(item, key_is_sensitive, depth + 1) for item in node]


def mask_sensitive_keys(data: Mapping[str, object], sensitive_fields: set[str]) -> dict[str, object]:
    """Return a new dict with values masked for keys listed in ``sensitive_fields``.

    Unlike :meth:`SensitiveDataMasker.mask_dict`, this does exact key-name
    matching (not segment matching), so callers explicitly enumerate which
    fields to mask. Non-string and None values are passed through unchanged.

    Values shorter than ``visible_prefix + visible_suffix`` (8 by default)
    fall outside :meth:`SensitiveDataMasker._mask_value`'s partial-reveal
    range and are replaced with a fixed-length all-mask string, so a short
    credential is never returned verbatim.
    """
    masked: Final[dict[str, object]] = {}
    mask_char: Final = _default_masker.mask_char
    min_visible: Final = _default_masker.visible_prefix + _default_masker.visible_suffix
    for key, value in data.items():
        if value is not None and key in sensitive_fields and isinstance(value, str):
            if len(value) < min_visible:
                masked[key] = mask_char * len(value) if value else value
            else:
                masked[key] = _default_masker.mask_value(value)
        else:
            masked[key] = value
    return masked


def redact_credentials_in_payload(
    data: Mapping[str, object],
    masker: SensitiveDataMasker = _default_masker,
    *,
    dropped_keys: AbstractSet[str] = frozenset(),
    is_credential: Callable[[str, object], bool] = lambda _key, _value: False,
) -> Mapping[str, object]:
    """Return a copy of ``data`` where every value under a credential-named key is
    replaced by the shared ``REDACTED`` marker, every entry whose key is in
    ``dropped_keys`` is removed outright at any depth, nested mappings are recursed
    into, and every other value is preserved by identity.

    Sensitive-key detection is delegated to the shared :class:`SensitiveDataMasker`,
    so the credential names stay in one place. Unlike
    :func:`mask_credentials_in_payload`, no prefix or suffix of the secret survives
    and non-string secrets are covered too, which is what a payload rendered
    straight to stdout needs. ``None`` is preserved so an unset credential still
    reads as unset, and lists and tuples are rebuilt element by element so a
    credential nested inside one is caught as well. The walk is bounded only to stop
    runaway recursion, and a container sitting at that bound is replaced wholesale
    rather than passed through, so burying a credential deeper than the walk goes
    hides it instead of exposing it. ``is_credential`` lets a caller also redact by
    value shape or by key names the masker does not know; list items reach it with
    an empty key.
    """
    return _PayloadRedactor(masker, frozenset(dropped_keys), is_credential).mapping(data, 0)


@dataclass(frozen=True, slots=True)
class _PayloadRedactor:
    masker: SensitiveDataMasker
    dropped_keys: frozenset[str]
    is_credential: Callable[[str, object], bool]

    def mapping(self, data: Mapping[str, object], depth: int) -> Mapping[str, object]:
        return {key: self.entry(key, value, depth) for key, value in data.items() if key not in self.dropped_keys}

    def entry(self, key: str, value: object, depth: int) -> object:
        if value is not None and (self.masker.is_sensitive_key(key) or self.is_credential(key, value)):
            return REDACTED
        if not isinstance(value, (Mapping, list, tuple)):
            return value
        if depth >= DEFAULT_MAX_RECURSE_DEPTH:
            return REDACTED
        if isinstance(value, Mapping):
            return self.mapping(value, depth + 1)
        return self.sequence(value, depth + 1)

    def sequence(self, values: Sequence[object], depth: int) -> Sequence[object]:
        redacted: Final = tuple(self.entry("", item, depth) for item in values)
        return redacted if isinstance(values, tuple) else list(redacted)


# Usage example:
"""
masker = SensitiveDataMasker()
data = {
    "api_key": "sk-9876543210abcdef",
    "redis_password": "very_secret_pass",
    "port": 6379,
    "tags": ["East US 2", "production", "test"]
}
masked = masker.mask_dict(data)
# Result: {
#    "api_key": "sk-1****cdef",
#    "redis_password": "very****pass",
#    "port": 6379,
#    "tags": ["East US 2", "production", "test"]
# }
"""
