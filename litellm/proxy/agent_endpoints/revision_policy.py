from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Iterator, Mapping
from ipaddress import IPv6Address, ip_address
from types import MappingProxyType
from typing import Final, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlsplit

from pydantic import TypeAdapter

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.litellm_core_utils.url_utils import (
    SSRFError,
    async_validate_outbound_url,
    is_local_host,
    is_url_destination_allowed_by_host,
)
from litellm.proxy.agent_endpoints.agent_revision import FrozenJsonValue, ManagedAgentSnapshot, Refused

DestinationValidator: TypeAlias = Callable[[str], str | None]
Projection: TypeAlias = Mapping[str, FrozenJsonValue]
_MASKER: Final = SensitiveDataMasker()
_HOSTS: Final = TypeAdapter(list[str])
_HEADER_FIELDS: Final = frozenset(("headers", "extra_headers", "static_headers"))
_SENSITIVE: Final = frozenset(
    "sig sas apikey x-amz-signature tokens refresh_tokens access_tokens api_keys passwords secrets cookies".split()
)
_CAMEL: Final = re.compile(r"(?<=[a-z])(?=[A-Z])")
_URL: Final = re.compile(r"\S+://\S+")


def is_protected(key: str) -> bool:
    name: Final = _CAMEL.sub("_", key).lower()
    return name != "auth_mode" and (
        name in _SENSITIVE or name in _HEADER_FIELDS or "credential" in name or _MASKER.is_sensitive_key(name)
    )


def _url_part(value: str) -> str:
    return value[value.partition("://")[0].rfind("/") + 1 :]


def _clean(url: str, *, path_only: bool) -> str:
    raw: Final = _url_part(url)
    try:
        parts: Final = urlsplit(raw)
        port: Final = parts.port
    except ValueError:
        return REDACTED_BY_LITELM_STRING
    if not parts.hostname or parts.scheme not in ("http", "https"):
        return REDACTED_BY_LITELM_STRING
    host: Final = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname.rstrip(".")
    address: Final = host if port is None else f"{host}:{port}"
    base: Final = f"{parts.scheme}://{address}{parts.path}"
    if path_only:
        return base
    params: Final = parse_qsl(parts.query.replace(";", "&"), keep_blank_values=True)
    public: Final = tuple(
        (
            key,
            REDACTED_BY_LITELM_STRING
            if is_protected(key) or "signature" in key.lower() or "?" in value or "://" in value
            else value,
        )
        for key, value in params
    )
    if parts.username is None and not parts.fragment and public == tuple(params):
        return url
    query: Final = f"?{urlencode(public)}" if public else ""
    fragment: Final = f"#{REDACTED_BY_LITELM_STRING}" if parts.fragment else ""
    return url.removesuffix(raw) + base + query + fragment


def public_text(text: str) -> str:
    return _URL.sub(lambda match: _clean(match.group(0), path_only=False), text) if "://" in text else text


def destination_path(url: str | None) -> str | None:
    return None if url is None else _clean(url, path_only=True)


def _interfaces(card: Projection, key: str) -> Iterator[tuple[str, FrozenJsonValue]]:
    items: Final = card.get(key)
    if isinstance(items, tuple):
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                yield f"agent_card_params.{key}[{index}].url", item.get("url")


def destinations(snapshot: ManagedAgentSnapshot | None) -> Mapping[str, str]:
    if snapshot is None:
        return MappingProxyType({})
    params, card = snapshot.litellm_params or {}, snapshot.agent_card_params or {}
    base, oauth, model = params.get("api_base"), params.get("databricks_oauth"), params.get("model")
    fallback: Final = base if params.get("client_id") or params.get("client_secret") else None
    candidates: Final = (
        ("agent_card_params.url", card.get("url")),
        ("litellm_params.api_base", base),
        ("litellm_params.base_url", params.get("base_url")),
        ("litellm_params.cp4d_host", params.get("cp4d_host")),
        ("litellm_params.workspace_url", params.get("workspace_url", fallback)),
        (
            "litellm_params.databricks_oauth.workspace_url",
            oauth.get("workspace_url", base) if isinstance(oauth, Mapping) else None,
        ),
        ("litellm_params.model", _url_part(model) if isinstance(model, str) and "://" in model else None),
        *_interfaces(card, "supportedInterfaces"),
        *_interfaces(card, "additionalInterfaces"),
    )
    return MappingProxyType({key: value for key, value in candidates if isinstance(value, str)})


def _origin(url: str) -> tuple[str, str, int] | None:
    try:
        parts: Final = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
            return None
        if any(c.isspace() or c in "\\\x00" for c in url) or parts.port == 0:
            return None
        return parts.scheme, parts.hostname.lower().rstrip("."), parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None


def _blocked(host: str) -> bool:
    try:
        address: Final = ip_address(host)
    except ValueError:
        return is_local_host(host) or all(part.isdigit() or part.startswith("0x") for part in host.split("."))
    effective: Final = (address.ipv4_mapped or address) if isinstance(address, IPv6Address) else address
    return (
        not effective.is_global
        or effective.is_multicast
        or str(effective) == "168.63.129.16"
        or str(effective).startswith("192.0.0.")
    )


def _provider(snapshot: ManagedAgentSnapshot) -> str | None:
    params: Final = snapshot.litellm_params or {}
    provider, model = params.get("custom_llm_provider"), params.get("model")
    if isinstance(provider, str):
        return provider
    return model.partition("/")[0] if isinstance(model, str) and "/" in model else None


def check_destinations(
    live: ManagedAgentSnapshot | None,
    candidate: ManagedAgentSnapshot,
    *,
    carries_secrets: bool,
    validate: DestinationValidator | None = None,
) -> Refused | None:
    old, new = destinations(live), destinations(candidate)
    old_origins: Final = frozenset(map(_origin, old.values()))
    allowed: Final = _HOSTS.validate_python(getattr(litellm, "user_url_allowed_hosts", None) or [])
    for field, url in new.items():
        if url == old.get(field):
            continue
        origin = _origin(url)
        enforce_policy = getattr(litellm, "user_url_validation", True) and not is_url_destination_allowed_by_host(
            url, allowed
        )
        if origin is None or (enforce_policy and _blocked(origin[1])):
            return Refused(400, "invalid_destination", "Destination not allowed.", field)
        if validate is not None and (error := validate(url)) is not None:
            return Refused(400, "invalid_destination", error, field)
        if carries_secrets and (origin != _origin(old[field]) if field in old else origin not in old_origins):
            return Refused(
                400, "destination_incompatible", "Replace inherited credentials before changing origin.", field
            )
    if live is not None and carries_secrets:
        new_origins: Final = frozenset(map(_origin, new.values()))
        removed: Final = any(new_origins != frozenset((_origin(old[key]),)) for key in old.keys() - new.keys())
        if removed or _provider(live) != _provider(candidate):
            return Refused(
                400, "destination_incompatible", "The new destination requires fresh credentials.", "litellm_params"
            )
    return None


async def validate_changed_destinations(
    live: ManagedAgentSnapshot | None, candidate: ManagedAgentSnapshot
) -> Refused | None:
    old: Final = destinations(live)
    changes: Final = tuple(
        (key, url)
        for key, url in destinations(candidate).items()
        if old.get(key) != url and not key.startswith("agent_card_params.supportedInterfaces[")
    )

    async def resolve() -> Refused | None:
        for key, url in changes:
            try:
                await async_validate_outbound_url(url)
            except (SSRFError, ValueError):
                return Refused(400, "invalid_destination", "Destination not allowed.", key)
        return None

    try:
        return await asyncio.wait_for(resolve(), timeout=5)
    except (OSError, asyncio.TimeoutError):
        return Refused(503, "store_unavailable", "Destination validation unavailable.")
