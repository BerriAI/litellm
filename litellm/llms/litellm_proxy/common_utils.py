"""
Per-model metadata discovered from an upstream LiteLLM proxy's ``/model/info``.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict

import litellm
from litellm import verbose_logger
from litellm.constants import (
    FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS,
    NON_LLM_CONNECTION_TIMEOUT,
)
from litellm.utils import add_path_to_api_base

UPSTREAM_MODEL_INFO_TTL_SECONDS: Final = 300.0


class _UpstreamModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    model_info: Mapping[str, object] | None = None


class _UpstreamModelList(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_UpstreamModel, ...] = ()


@dataclass(frozen=True, slots=True)
class _CachedCatalog:
    models: Mapping[str, Mapping[str, object]] | None
    expires_at: float


_catalog_cache: Final[dict[tuple[str, str | None], _CachedCatalog]] = {}  # mutable-ok: TTL cache shared by all threads


def _discovered_model_info(model_name: str, upstream: Mapping[str, object]) -> Mapping[str, object]:
    input_cost: Final = upstream.get("input_cost_per_token")
    output_cost: Final = upstream.get("output_cost_per_token")
    # The local provider config owns supported_openai_params, so the upstream's copy is dropped.
    verbatim: Final = {field: value for field, value in upstream.items() if field != "supported_openai_params"}
    return {
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        **verbatim,
        "key": f"litellm_proxy/{model_name}",
        "litellm_provider": "litellm_proxy",
        "input_cost_per_token": input_cost if input_cost is not None else 0.0,
        "output_cost_per_token": output_cost if output_cost is not None else 0.0,
    }


def _first_info_per_model(entries: tuple[_UpstreamModel, ...]) -> Mapping[str, Mapping[str, object]]:
    # Iterating in reverse keeps the first entry with a non-empty model_info for each name.
    return {entry.model_name: entry.model_info for entry in reversed(entries) if entry.model_info}


def _fetch_catalog(api_base: str, api_key: str | None) -> Mapping[str, Mapping[str, object]] | None:
    try:
        response: Final = litellm.module_level_client.client.get(
            url=add_path_to_api_base(api_base, "/model/info"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=NON_LLM_CONNECTION_TIMEOUT,
        )
        response.raise_for_status()
        upstream: Final = _UpstreamModelList.model_validate_json(response.content)
    except (httpx.HTTPError, ValueError) as e:
        verbose_logger.warning(
            "Could not fetch model info from the LiteLLM proxy at %s, using the static cost map instead: %s",
            api_base,
            e,
        )
        return None
    return _first_info_per_model(upstream.data)


def _upstream_catalog(api_base: str, api_key: str | None) -> Mapping[str, Mapping[str, object]] | None:
    key: Final = (api_base, api_key)
    cached: Final = _catalog_cache.get(key)
    if cached is not None and cached.expires_at > time.monotonic():
        return cached.models
    fetched: Final = _fetch_catalog(api_base, api_key)
    ttl: Final = UPSTREAM_MODEL_INFO_TTL_SECONDS if fetched is not None else FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
    _catalog_cache[key] = _CachedCatalog(models=fetched, expires_at=time.monotonic() + ttl)
    return fetched


def discovered_model_info(
    model: str,
    api_base: str | None,
    api_key: str | None,
) -> Mapping[str, object] | None:
    """The upstream proxy's ModelInfo for one model, or None when it cannot be discovered."""
    if api_base is None:
        return None
    bare_model: Final = model.split("/", 1)[1] if model.startswith("litellm_proxy/") else model
    catalog: Final = _upstream_catalog(api_base, api_key)
    upstream: Final = catalog.get(bare_model) if catalog is not None else None
    return _discovered_model_info(bare_model, upstream) if upstream is not None else None
