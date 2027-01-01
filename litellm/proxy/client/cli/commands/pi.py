"""Sync a LiteLLM provider into pi's models.json.

pi ignores ANTHROPIC_BASE_URL/OPENAI_BASE_URL, so `lite pi` routes it through the
proxy by writing a provider entry instead. The key is stored as a $-reference so
the short-lived login token never lands on disk.
"""

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

import requests
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, model_validator
from pydantic.types import StringConstraints

from litellm.types.llms.base_model import LiteLLMBaseModel

PI_CONFIG_DIR_ENV: Final = "PI_CODING_AGENT_DIR"
PI_PROVIDER_NAME: Final = "litellm"
LITELLM_PROXY_API_KEY_ENV: Final = "LITELLM_PROXY_API_KEY"
ALL_PROXY_MODELS: Final = "all-proxy-models"
_REJECTED_STATUSES: Final = frozenset((401, 403))


class ListingFailure(str, Enum):
    """Why a proxy could not be listed, decided once where the HTTP outcome is classified.

    `unreachable` means no response at all; the other kinds prove the proxy answered, so callers
    must not suggest checking whether it is running.
    """

    UNREACHABLE = "unreachable"
    REJECTED = "rejected"
    BAD_BODY = "bad_body"
    EMPTY = "empty"
    UNNAMED = "unnamed"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class PiSyncError:
    message: str
    status: int | None = None
    kind: ListingFailure | None = None


@dataclass(frozen=True, slots=True)
class ModelLimits:
    """What /model_group/info says about one model group; `supported_reasoning_efforts` is None when unknown."""

    context_window: int | None
    max_tokens: int | None
    supported_reasoning_efforts: tuple[str, ...] | None = None


_NonEmptyString = Annotated[str, StringConstraints(min_length=1)]


class ListedModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: _NonEmptyString
    source_model: _NonEmptyString | None = None


class _ModelList(LiteLLMBaseModel):
    data: tuple[ListedModel, ...]

    @model_validator(mode="after")
    def unique_id_mappings(self) -> "_ModelList":
        mappings: Final = frozenset((model.id, model.source_model or model.id) for model in self.data)
        if len(frozenset(model.id for model in self.data)) != len(mappings):
            raise ValueError("model ids must not map to multiple source models")
        return self


class _ModelGroup(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    model_group: str
    max_input_tokens: float | None = None
    max_output_tokens: float | None = None
    supported_reasoning_efforts: tuple[str, ...] | None = None


class _ModelGroupList(LiteLLMBaseModel):
    data: tuple[_ModelGroup, ...]


def get_listing(
    base_url: str,
    path: str,
    what: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response],
    headers: Mapping[str, str] = MappingProxyType({}),
) -> requests.Response | PiSyncError:
    try:
        resp: Final = get(
            base_url.rstrip("/") + path,
            headers={"Authorization": f"Bearer {api_key}", **headers},
            timeout=10,
        )
    except requests.RequestException as e:
        return PiSyncError(f"Could not list {what} from the proxy: {e}", kind=ListingFailure.UNREACHABLE)
    if resp.status_code != 200:
        return PiSyncError(
            f"The proxy returned HTTP {resp.status_code} for {path}; cannot list {what}.",
            resp.status_code,
            ListingFailure.REJECTED if resp.status_code in _REJECTED_STATUSES else ListingFailure.OTHER,
        )
    return resp


def fetch_model_listing(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
    headers: Mapping[str, str] = MappingProxyType({}),
) -> tuple[ListedModel, ...] | PiSyncError:
    resp: Final = get_listing(base_url, "/v1/models", "models", api_key, get=get, headers=headers)
    if isinstance(resp, PiSyncError):
        return resp
    try:
        listing: Final = _ModelList.model_validate(resp.json())
    except (ValueError, ValidationError) as e:
        return PiSyncError(f"Unexpected /v1/models response from the proxy: {e}", kind=ListingFailure.BAD_BODY)
    models: Final = tuple(dict.fromkeys(model for model in listing.data if model.id != ALL_PROXY_MODELS))
    if not models:
        return PiSyncError(
            "The proxy returned no models for your key.",
            kind=ListingFailure.UNNAMED if listing.data else ListingFailure.EMPTY,
        )
    return models


def fetch_model_ids(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
    headers: Mapping[str, str] = MappingProxyType({}),
) -> tuple[str, ...] | PiSyncError:
    listed: Final = fetch_model_listing(base_url, api_key, get=get, headers=headers)
    return listed if isinstance(listed, PiSyncError) else tuple(dict.fromkeys(model.id for model in listed))


_NO_LIMITS: Final[Mapping[str, ModelLimits]] = MappingProxyType({})


def fetch_model_limits(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
) -> Mapping[str, ModelLimits]:
    """Best effort: pi, OpenCode and Codex fall back to their own defaults for models without
    limits or reasoning efforts, so an unavailable /model_group/info must not block the launch."""
    url: Final = base_url.rstrip("/") + "/model_group/info"
    try:
        resp: Final = get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code != 200:
            return _NO_LIMITS
        listing: Final = _ModelGroupList.model_validate(resp.json())
    except (requests.RequestException, ValueError, ValidationError):
        return _NO_LIMITS
    return MappingProxyType(
        {
            group.model_group: ModelLimits(
                context_window=int(group.max_input_tokens) if group.max_input_tokens else None,
                max_tokens=int(group.max_output_tokens) if group.max_output_tokens else None,
                supported_reasoning_efforts=group.supported_reasoning_efforts,
            )
            for group in listing.data
        }
    )


def models_json_path(env: Mapping[str, str]) -> Path:
    override: Final = env.get(PI_CONFIG_DIR_ENV)
    root: Final = Path(override) if override else Path.home() / ".pi" / "agent"
    return root / "models.json"


_PI_LADDER_LEVELS: Final = ("minimal", "low", "medium", "high")
_PI_OPT_IN_LEVELS: Final = ("xhigh", "max")
_REASONING_OFF_EFFORT: Final = "none"


def _thinking_level_map(efforts: tuple[str, ...]) -> dict[str, JsonValue]:  # mutable-ok: JSON object is serialized
    """Each level pi offers maps to a value: pi drops a level mapped to null and shows xhigh and max only when set."""
    return {
        "off": _REASONING_OFF_EFFORT if _REASONING_OFF_EFFORT in efforts else None,
        **{level: level if level in efforts else None for level in _PI_LADDER_LEVELS},
        **{level: level for level in _PI_OPT_IN_LEVELS if level in efforts},
    }


def _reasoning_fields(limit: ModelLimits | None) -> Mapping[str, JsonValue]:
    efforts: Final = limit.supported_reasoning_efforts if limit else None
    if not efforts:
        return MappingProxyType({})
    return MappingProxyType(
        {
            "reasoning": True,
            "thinkingLevelMap": _thinking_level_map(efforts),
            "compat": {"supportsDeveloperRole": False},
        }
    )


def _model_entry(
    model_id: str, limits: Mapping[str, ModelLimits]
) -> dict[str, JsonValue]:  # mutable-ok: JSON object is serialized
    limit: Final = limits.get(model_id)
    context: Final[dict[str, JsonValue]] = (  # mutable-ok: JSON field
        {"contextWindow": limit.context_window} if limit and limit.context_window else {}
    )
    output: Final[dict[str, JsonValue]] = (  # mutable-ok: JSON field
        {"maxTokens": limit.max_tokens} if limit and limit.max_tokens else {}
    )
    return {"id": model_id, **context, **output, **_reasoning_fields(limit)}


def provider_block(
    base_url: str,
    model_ids: tuple[str, ...],
    limits: Mapping[str, ModelLimits] = _NO_LIMITS,
) -> dict[str, JsonValue]:  # mutable-ok: JSON object is serialized
    """openai-completions is the one API shape every LiteLLM model serves.

    Real contextWindow/maxTokens matter: pi otherwise assumes 128k/16384, which
    breaks compaction thresholds and over-asks models with smaller output caps.
    pi sniffs compat from the base URL, and one gateway URL fronts models with
    different capabilities, so the store and long-cache flags are pinned off.
    """
    return {
        "baseUrl": base_url.rstrip("/") + "/v1",
        "api": "openai-completions",
        "compat": {
            "supportsStore": False,
            "supportsLongCacheRetention": False,
            "sendSessionAffinityHeaders": True,
            "sessionAffinityFormat": "openrouter",
        },
        "apiKey": f"${LITELLM_PROXY_API_KEY_ENV}",
        "models": [_model_entry(model_id, limits) for model_id in model_ids],
    }


_MODELS_FILE_ADAPTER: Final = TypeAdapter(dict[str, JsonValue])


def sync_models_json(
    path: Path,
    base_url: str,
    model_ids: tuple[str, ...],
    limits: Mapping[str, ModelLimits] = _NO_LIMITS,
) -> PiSyncError | None:
    """Replace only the litellm provider entry, leaving the rest of the file intact."""
    try:
        current: Final = _MODELS_FILE_ADAPTER.validate_json(path.read_text()) if path.exists() else {}
    except (OSError, ValidationError) as e:
        return PiSyncError(f"Could not read {path} as a JSON object: {e}. Fix or move the file, then retry.")
    existing_providers: Final = current.get("providers", {})
    if not isinstance(existing_providers, dict):
        return PiSyncError(f'"providers" in {path} is not an object; fix or move the file, then retry.')
    updated: Final = {
        **current,
        "providers": {
            **existing_providers,
            PI_PROVIDER_NAME: provider_block(base_url, model_ids, limits),
        },
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return PiSyncError(f"Could not write {path}: {e}")
    try:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    except OSError as e:
        return PiSyncError(f"Could not write {path}: {e}")
    try:
        with os.fdopen(fd, "w") as file:
            file.write(json.dumps(updated, indent=2) + "\n")
        os.replace(tmp_name, path)
    except OSError as e:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        return PiSyncError(f"Could not write {path}: {e}")
    return None


__all__ = (
    "ALL_PROXY_MODELS",
    "LITELLM_PROXY_API_KEY_ENV",
    "PI_CONFIG_DIR_ENV",
    "PI_PROVIDER_NAME",
    "ListedModel",
    "ListingFailure",
    "ModelLimits",
    "PiSyncError",
    "fetch_model_ids",
    "fetch_model_limits",
    "fetch_model_listing",
    "models_json_path",
    "provider_block",
    "sync_models_json",
)
