"""
EcoLogits observability callback.

Computes the environmental footprint of every successful LLM call (energy, GWP,
ADPe, PE, WCF) locally with the ``ecologits`` SDK, attaches the impacts under
the ``ecologits`` key in both ``litellm_params["metadata"]`` (consumed by
Langfuse) and ``standard_logging_object["metadata"]`` (consumed by Datadog,
SpendLogs, and other downstream loggers), and increments Prometheus Counters
for each impact value so users can graph energy, CO2eq, water, etc., for
example, in Grafana the same way they graph token counts.

Everything is computed from the JSON repositories bundled in the SDK; there
are no network calls and no request cancellation can lose enrichment. The
optional package must be installed explicitly:

    pip install "litellm[ecologits]"

EcoLogits' own instrumentation (``EcoLogits.init()``) is deliberately not
used: it monkey-patches the module-level ``litellm.completion`` entrypoints in
consumer apps, which duplicates what a callback already does and would
re-instrument litellm here. Models absent from the SDK's registry and
providers other than the first-party ones in ``ECOLOGITS_PROVIDER_MAP`` are
skipped rather than estimated with wrong architectures' factors.

The hook used is ``async_logging_hook``. ``async_log_success_event`` runs two
sequential loops over the callback list: the first calls ``async_logging_hook``
on every callback, the second calls ``async_log_success_event`` on every
callback. The first loop completes before the second begins, so this
enrichment is in place before any downstream logger (Langfuse, Prometheus,
Datadog, SpendLogs) reads the data in its success handler. Order in the
callbacks list does not matter, though listing ecologits first can help convey
the mental model:

    litellm_settings:
      callbacks: ["ecologits", "prometheus", "langfuse"]

The ``electricity_mix_zone`` request field is a property of the deployment
(it reflects where the model physically runs), so it is set per model in
the proxy YAML under ``model_list[].model_info.ecologits_electricity_mix_zone``.
Falls back to env var ``ECOLOGITS_ELECTRICITY_MIX_ZONE``; if neither is set
the SDK estimates with the provider's datacenter zone (``WOR`` world average
as last resort) and the Prometheus counter is labeled accordingly.

Failures (missing SDK, unregistered model, serialization) NEVER propagate —
at worst the call is logged without ecologits enrichment.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from ecologits.tracers.utils import ImpactsOutput
    from ecologits.tracers.utils import _ProviderConfig as EcoLogitsProviderConfig
    from prometheus_client import Counter

ECOLOGITS_ZONE_METADATA_KEY = "ecologits_electricity_mix_zone"
ECOLOGITS_KWARGS_RESULT_KEY = "ecologits"
ECOLOGITS_DEFAULT_ZONE_LABEL = "WOR"

ECOLOGITS_PROMETHEUS_LABELS = (
    "model",
    "custom_llm_provider",
    "electricity_mix_zone",
    "bound",  # one of "value" | "min" | "max"
)

# litellm custom_llm_provider -> ecologits hosting-service name (the `provider`
# argument of text_impacts). Strictly first-party vendors: the SDK registry only
# carries vendor-published architectures, so marketplaces serving third-party
# weights (azure_ai, groq, together_ai, openrouter, bedrock, ollama, ...) are
# skipped instead of being billed to another vendor's factors. azure (Azure
# OpenAI) is excluded too because the model name alone cannot guarantee OpenAI
# weights on every deployment.
ECOLOGITS_PROVIDER_MAP: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "mistral": "mistralai",
    "codestral": "mistralai",
    "cohere": "cohere",
    "cohere_chat": "cohere",
    "vertex_ai": "google",
    "vertex_ai_beta": "google",
    "gemini": "google",
}

# ecologits hosting-service name -> key of the SDK's PROVIDER_CONFIG_MAP, which
# still uses internal provider ids. Names other than "google" match directly.
_PROVIDER_CONFIG_KEYS: dict[str, str] = {"google": "google_genai"}

ECOLOGITS_IMPACT_FIELDS: tuple[str, ...] = ("energy", "gwp", "adpe", "pe", "wcf", "usage", "embodied")

# Impacts attached to the metadata. Each entry is (json_key, prom_metric_suffix, unit, description).
ECOLOGITS_IMPACTS = (
    ("energy", "energy_kwh", "kWh", "electrical energy consumed"),
    ("gwp", "gwp_kgco2eq", "kgCO2eq", "global warming potential"),
    ("adpe", "adpe_kgsbeq", "kgSbeq", "abiotic depletion potential (elements)"),
    ("pe", "pe_mj", "MJ", "primary energy consumed"),
    ("wcf", "wcf_l", "L", "water consumption footprint"),
)


class _TextImpactsFunction(Protocol):
    def __call__(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        *,
        provider: str | None = None,
        cache_read_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        datacenter_location: str | None = None,
        request_latency: float | None = None,
    ) -> ImpactsOutput: ...


@dataclass(frozen=True, slots=True)
class EcoLogitsSdk:
    """The pieces of the ecologits SDK the callback needs, loaded once.

    Injected into ``EcoLogitsLogger`` so tests can stub it, and ``None`` when
    the package is not installed (the callback then logs without enrichment).
    """

    text_impacts: _TextImpactsFunction
    provider_config: Mapping[str, EcoLogitsProviderConfig]


def _load_ecologits_sdk() -> EcoLogitsSdk | None:
    try:
        from ecologits.estimations.text import text_impacts
        from ecologits.tracers.utils import PROVIDER_CONFIG_MAP
    except ImportError:
        return None
    return EcoLogitsSdk(text_impacts=text_impacts, provider_config=PROVIDER_CONFIG_MAP)


@dataclass(frozen=True, slots=True)
class _CallPayload:
    provider: str
    model_name: str | None
    candidates: tuple[str, ...]
    input_tokens: int
    output_token_count: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    request_latency: float | None
    datacenter_location: str | None

    def to_dict(self) -> dict:
        payload = {
            "provider": self.provider,
            "model_name": self.model_name,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_token_count,
        }
        if self.cache_read_tokens is not None:
            payload["cache_read_tokens"] = self.cache_read_tokens
        if self.cache_write_tokens is not None:
            payload["cache_write_tokens"] = self.cache_write_tokens
        if self.request_latency is not None:
            payload["request_latency"] = self.request_latency
        if self.datacenter_location:
            payload["datacenter_location"] = self.datacenter_location
        return payload


def _build_ecologits_counters() -> dict[str, Counter] | None:
    """Build one Prometheus Counter per impact, or ``None`` if prometheus_client
    is not installed.

    Guarding the import (rather than importing it at module level) means users
    who only want the Langfuse/Datadog enrichment can enable the ``ecologits``
    callback without installing ``prometheus-client``; they simply get no
    Prometheus metrics.
    """
    try:
        from prometheus_client import Counter
    except ImportError:
        verbose_logger.warning(
            "Missing prometheus_client. Run `pip install prometheus-client` to "
            "emit EcoLogits Prometheus metrics. EcoLogits enrichment "
            "(Langfuse/Datadog/SpendLogs) still works without it."
        )
        return None

    counters: dict[str, Counter] = {}
    for json_key, suffix, unit, description in ECOLOGITS_IMPACTS:
        counters[json_key] = Counter(
            name=f"litellm_ecologits_{suffix}_total",
            documentation=f"Cumulative {description} ({unit}) attributed to LLM calls, from EcoLogits.",
            labelnames=ECOLOGITS_PROMETHEUS_LABELS,
        )
    return counters


_ECOLOGITS_COUNTERS = _build_ecologits_counters()


class EcoLogitsLogger(CustomLogger):
    def __init__(
        self,
        default_electricity_mix_zone: str | None = None,
        sdk_loader: Callable[[], EcoLogitsSdk | None] = _load_ecologits_sdk,
    ) -> None:
        super().__init__()
        self.default_electricity_mix_zone = default_electricity_mix_zone or os.getenv("ECOLOGITS_ELECTRICITY_MIX_ZONE")
        self._sdk = sdk_loader()
        if self._sdk is None:
            verbose_logger.warning(
                "Missing ecologits package. Run `pip install 'litellm[ecologits]'` to "
                "emit EcoLogits impact data. Calls will be logged without enrichment."
            )

    async def async_logging_hook(self, kwargs: dict, result: object, call_type: str) -> tuple[dict, object]:
        try:
            # Respect the `no-log` gate. This hook runs in the FIRST loop of
            # async_log_success_event, BEFORE should_run_callback() applies the
            # no-log gate to the regular success handlers, so we must re-apply
            # it here — otherwise a no-log request would still carry model,
            # provider, token count, latency, and zone into the enrichment.
            if kwargs.get("litellm_params", {}).get("no-log") is True and not litellm.global_disable_no_log_param:
                return kwargs, result

            sdk = self._sdk
            if sdk is None:
                return kwargs, result

            payload = self._build_payload(kwargs=kwargs, result=result)
            if payload is None:
                return kwargs, result

            estimated = self._estimate(sdk=sdk, payload=payload)
            if estimated is None:
                return kwargs, result

            payload, output = estimated
            if output.has_errors or output.energy is None:
                verbose_logger.debug(
                    "EcoLogits: no impact estimation for model=%s provider=%s errors=%s",
                    payload.model_name,
                    payload.provider,
                    [error.message for error in (output.errors or [])],
                )
                return kwargs, result

            # The SDK engine is pure in-memory arithmetic over its bundled JSON
            # (no I/O), so it runs on the event loop; a thread hop would cost
            # more than the computation itself.
            ecologits_data = self._build_response_dict(payload=payload, output=output)
            self._attach_to_metadata(kwargs, ecologits_data)
            self._emit_prometheus_counters(
                ecologits_data=ecologits_data,
                model=payload.model_name,
                custom_llm_provider=kwargs.get("custom_llm_provider"),
                zone=self._prometheus_zone_label(payload=payload, sdk=sdk),
            )
        except Exception as e:
            verbose_logger.warning(
                "EcoLogits enrichment skipped for model=%s: %s",
                kwargs.get("model"),
                e,
            )

        return kwargs, result

    @staticmethod
    def _estimate(sdk: EcoLogitsSdk, payload: _CallPayload) -> tuple[_CallPayload, ImpactsOutput] | None:
        """Try each candidate model ID until one registers.

        Only ``model-not-registered`` errors advance to the next candidate;
        anything else (zone errors, real estimations) wins immediately.
        ``ValueError`` means litellm handed the SDK an out-of-contract number,
        which the payload builder should already have normalized.
        """
        for candidate in payload.candidates:
            try:
                output = sdk.text_impacts(
                    model_name=candidate,
                    input_tokens=payload.input_tokens,
                    output_tokens=payload.output_token_count,
                    provider=payload.provider,
                    cache_read_tokens=payload.cache_read_tokens,
                    cache_write_tokens=payload.cache_write_tokens,
                    datacenter_location=payload.datacenter_location,
                    request_latency=payload.request_latency,
                )
            except ValueError as e:
                verbose_logger.debug("EcoLogits: estimation rejected inputs for %s: %s", candidate, e)
                return None
            if output.has_errors and all(
                getattr(error, "code", None) == "model-not-registered" for error in (output.errors or [])
            ):
                continue
            return replace(payload, model_name=candidate), output

        verbose_logger.debug(
            "EcoLogits: no registered model among %s for provider=%s",
            list(payload.candidates),
            payload.provider,
        )
        return None

    @staticmethod
    def _attach_to_metadata(kwargs: dict, ecologits_data: object) -> None:
        litellm_params = kwargs.setdefault("litellm_params", {})
        metadata = litellm_params.get("metadata") or {}
        metadata[ECOLOGITS_KWARGS_RESULT_KEY] = ecologits_data
        litellm_params["metadata"] = metadata

        litellm_metadata = litellm_params.get("litellm_metadata")
        if isinstance(litellm_metadata, dict):
            litellm_metadata[ECOLOGITS_KWARGS_RESULT_KEY] = ecologits_data

        standard_logging_object = kwargs.get("standard_logging_object")
        if isinstance(standard_logging_object, dict):
            slo_metadata = standard_logging_object.get("metadata") or {}
            slo_metadata[ECOLOGITS_KWARGS_RESULT_KEY] = ecologits_data
            standard_logging_object["metadata"] = slo_metadata

    @staticmethod
    def _emit_prometheus_counters(
        ecologits_data: object,
        model: str | None,
        custom_llm_provider: str | None,
        zone: str,
    ) -> None:
        if _ECOLOGITS_COUNTERS is None:
            return
        if not isinstance(ecologits_data, dict):
            return
        impacts = ecologits_data.get("impacts")
        if not isinstance(impacts, dict):
            return

        base_labels = {
            "model": model or "",
            "custom_llm_provider": custom_llm_provider or "",
            "electricity_mix_zone": zone,
        }
        for json_key, _suffix, _unit, _doc in ECOLOGITS_IMPACTS:
            entry = impacts.get(json_key)
            if not isinstance(entry, dict):
                continue
            counter = _ECOLOGITS_COUNTERS[json_key]
            for bound, bound_value in EcoLogitsLogger._iter_impact_bounds(entry):
                if not isinstance(bound_value, (int, float)) or bound_value < 0:
                    continue
                counter.labels(**base_labels, bound=bound).inc(float(bound_value))

    @staticmethod
    def _iter_impact_bounds(entry: dict) -> Iterator[tuple[str, object]]:
        """Yield ``(bound, numeric_value)`` pairs from one impact entry.

        Impacts come in two shapes depending on whether the model has
        deterministic factors or a range (models with undisclosed MoE
        parameters, dumped from the SDK's ``RangeValue``):

        * deterministic: ``{"value": 1.3e-5, "unit": "kWh"}``
        * range:         ``{"value": {"min": 1e-5, "max": 2e-5}, "unit": "kWh"}``
        """
        raw_value = entry.get("value")
        if isinstance(raw_value, (int, float)):
            yield "value", raw_value
        elif isinstance(raw_value, dict):
            for bound in ("min", "max"):
                if bound in raw_value:
                    yield bound, raw_value[bound]

    def _build_payload(self, kwargs: dict, result: object) -> _CallPayload | None:
        provider = kwargs.get("custom_llm_provider") or kwargs.get("litellm_params", {}).get("custom_llm_provider")
        ecologits_provider = ECOLOGITS_PROVIDER_MAP.get(provider) if isinstance(provider, str) else None
        if ecologits_provider is None:
            verbose_logger.debug(
                "EcoLogits: provider %s has no first-party match in the SDK registry; skipping enrichment",
                provider,
            )
            return None

        candidates = self._build_candidates(
            model=kwargs.get("model"),
            result=result,
            hosting_provider=ecologits_provider,
        )
        input_tokens, output_token_count, cache_read_tokens, cache_write_tokens = self._extract_token_counts(result)
        request_latency = self._extract_request_latency_seconds(kwargs)

        if not candidates or input_tokens is None or output_token_count is None:
            return None

        if (
            cache_read_tokens is not None
            and cache_write_tokens is not None
            and cache_read_tokens + cache_write_tokens > input_tokens
        ):
            cache_read_tokens = None
            cache_write_tokens = None

        return _CallPayload(
            provider=ecologits_provider,
            model_name=None,
            candidates=candidates,
            input_tokens=input_tokens,
            output_token_count=output_token_count,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            request_latency=request_latency,
            datacenter_location=self._resolve_zone(kwargs),
        )

    @staticmethod
    def _build_candidates(model: object, result: object, hosting_provider: str) -> tuple[str, ...]:
        """Namespaced EcoLogits model IDs to try, in order.

        The SDK checks registration itself, so this only shapes IDs: one
        leading litellm-provider prefix is stripped (only when that segment
        names a mapped litellm provider), then a bare name is namespaced with
        the hosting service. A remainder that already carries a namespace
        (``zai/glm-5.3`` under mistralai) is kept whole — the SDK resolves
        Mistral-hosted third-party deployments itself. The transform is
        idempotent, so one candidate per source suffices.
        """
        candidates: list[str] = []
        for source in (model, getattr(result, "model", None)):
            if not isinstance(source, str) or not source:
                continue
            prefix, sep, base = source.partition("/")
            stripped = base if sep and prefix in ECOLOGITS_PROVIDER_MAP else source
            candidate = stripped if "/" in stripped else f"{hosting_provider}/{stripped}"
            if candidate not in candidates:
                candidates.append(candidate)
        return tuple(candidates)

    def _resolve_zone(self, kwargs: dict) -> str | None:
        """Resolve the electricity-mix zone for this call.

        The zone reflects where the model physically runs, so it's a
        property of the deployment, not of the caller. Two sources:

        1. ``model_list[].model_info`` in the proxy YAML — at hook time the
           proxy router has stashed this under
           ``kwargs["litellm_params"]["metadata"]["model_info"]`` (the
           top-level ``kwargs["model_info"]`` is ``None`` on the logging
           path, verified against runtime kwargs dump). Custom keys placed
           directly under ``litellm_params`` get forwarded to the provider
           and rejected (Mistral/OpenAI return 422 on unknown body fields),
           so ``model_info`` is the right home in the YAML.
        2. ``self.default_electricity_mix_zone`` — env-var fallback set at
           ``EcoLogitsLogger`` construction, or omitted entirely (the SDK
           then estimates with the provider's datacenter zone).
        """
        model_info = self._extract_model_info(kwargs)
        zone = model_info.get(ECOLOGITS_ZONE_METADATA_KEY)
        if zone:
            return zone
        return self.default_electricity_mix_zone

    @staticmethod
    def _prometheus_zone_label(payload: _CallPayload, sdk: EcoLogitsSdk) -> str:
        if payload.datacenter_location:
            return payload.datacenter_location
        provider_config = sdk.provider_config.get(_PROVIDER_CONFIG_KEYS.get(payload.provider, payload.provider))
        if provider_config is not None:
            return provider_config.datacenter_location
        return ECOLOGITS_DEFAULT_ZONE_LABEL

    @staticmethod
    def _extract_model_info(kwargs: dict) -> dict:
        """Find the deployment ``model_info`` block.

        Checked in order: top-level ``kwargs["model_info"]`` (some call
        paths populate it), then the canonical location
        ``kwargs["litellm_params"]["metadata"]["model_info"]`` used by the
        proxy router.
        """
        top_level = kwargs.get("model_info")
        if isinstance(top_level, dict) and top_level:
            return top_level

        litellm_params = kwargs.get("litellm_params") or {}
        metadata = litellm_params.get("metadata") or {}
        nested = metadata.get("model_info")
        if isinstance(nested, dict):
            return nested
        return {}

    @staticmethod
    def _build_response_dict(payload: _CallPayload, output: ImpactsOutput) -> dict:
        """Serialize SDK output into the shape downstream consumers already read.

        Range-valued impacts (models with undisclosed parameters) dump as
        ``{"value": {"min": .., "max": ..}, "unit": ..}`` and deterministic
        ones as ``{"value": x, "unit": ..}``; both are what
        ``_iter_impact_bounds`` and the Langfuse/Datadog metadata consumers
        expect.
        """
        data: dict = {
            "ecologits_payload": payload.to_dict(),
            "impacts": {
                field: impact.model_dump(mode="json")
                for field in ECOLOGITS_IMPACT_FIELDS
                if (impact := getattr(output, field)) is not None
            },
        }
        if output.has_warnings:
            data["warnings"] = [warning.model_dump() for warning in output.warnings or []]
        return data

    @staticmethod
    def _extract_token_counts(result: object) -> tuple[int | None, int | None, int | None, int | None]:
        """Pull ``(input_tokens, output_tokens, cache_read, cache_write)`` from the response usage.

        ``prompt_tokens`` is litellm's normalized global input total, already
        inclusive of cached tokens for every provider, which is exactly what
        text_impacts expects for ``input_tokens``. Cache reads live on
        ``prompt_tokens_details.cached_tokens`` (OpenAI shape) and cache writes
        on its ``cache_write_tokens`` (Anthropic populates it).
        """
        if result is None:
            return None, None, None, None
        if isinstance(result, (litellm.ModelResponse, litellm.EmbeddingResponse)) and hasattr(result, "usage"):
            usage = result["usage"]
        elif isinstance(result, dict):
            usage = result.get("usage")
        else:
            usage = getattr(result, "usage", None)

        if usage is None:
            return None, None, None, None

        def _attr_or_key(container: object, name: str) -> object:
            if isinstance(container, dict):
                return container.get(name)
            return getattr(container, name, None)

        input_tokens = _attr_or_key(usage, "prompt_tokens")
        output_tokens = _attr_or_key(usage, "completion_tokens")
        details = _attr_or_key(usage, "prompt_tokens_details")
        cache_read_tokens = _attr_or_key(details, "cached_tokens") if details is not None else None
        cache_write_tokens = _attr_or_key(details, "cache_write_tokens") if details is not None else None

        def _as_count(value: object) -> int | None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            return value

        return (
            _as_count(input_tokens),
            _as_count(output_tokens),
            _as_count(cache_read_tokens),
            _as_count(cache_write_tokens),
        )

    @staticmethod
    def _extract_request_latency_seconds(kwargs: dict) -> float | None:
        start = kwargs.get("start_time")
        end = kwargs.get("end_time") or kwargs.get("completion_start_time")
        if start is None or end is None:
            return None
        try:
            delta = end - start
        except TypeError:
            return None
        seconds: float | None = None
        if hasattr(delta, "total_seconds"):
            seconds = delta.total_seconds()
        else:
            try:
                seconds = float(delta)
            except (TypeError, ValueError):
                return None
        if seconds is None or not math.isfinite(seconds) or seconds <= 0:
            return None
        return seconds