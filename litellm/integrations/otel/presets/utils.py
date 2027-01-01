"""Shared helpers for the integration presets."""

from collections.abc import Hashable, Iterable, Mapping
from typing import Final

from pydantic import ValidationError

from litellm._logging import verbose_logger
from litellm.integrations.otel.model.config import (
    ExporterOwner,
    ExporterSpec,
    OpenTelemetryV2Config,
    is_unconfigured_placeholder,
    otel_v2_yaml_settings,
)

_BAGGAGE_KEY_SETTINGS: Final = ("baggage_promoted_keys", "baggage_metadata_keys", "baggage_team_metadata_keys")


def config_with_yaml_baggage_keys(yaml_settings: object) -> OpenTelemetryV2Config:
    """The environment's config plus the baggage key lists of ``callback_settings.otel``. A list set by env var wins."""
    env_config: Final = OpenTelemetryV2Config()
    settings: Final = otel_v2_yaml_settings(yaml_settings)
    overrides: Final = {
        name: settings[name]
        for name in _BAGGAGE_KEY_SETTINGS
        if settings.get(name) is not None and name not in env_config.model_fields_set
    }
    if not overrides:
        return env_config
    try:
        return OpenTelemetryV2Config.model_validate(overrides)
    except ValidationError as e:
        verbose_logger.warning("OTel V2: ignoring invalid baggage keys in callback_settings.otel: %s", e)
        rejected: Final = frozenset(error["loc"][0] for error in e.errors())
        return OpenTelemetryV2Config.model_validate(
            {name: value for name, value in overrides.items() if name not in rejected}
        )


def ensure_mappers(mapper_names: Iterable[str], *names: str) -> list[str]:
    """Return ``mapper_names`` with each of ``names`` appended if not already present.

    Order is preserved and duplicates are skipped, so composing several presets
    (or re-applying one) never double-adds a vocabulary.
    """
    result: Final = list(mapper_names)
    for name in names:
        if name not in result:
            result.append(name)
    return result


class UnhashableDynamicParamError(TypeError):
    pass


def dynamic_param_text(params: Mapping[str, object], key: str) -> str | None:
    value: Final = params.get(key)
    if not value:
        return None
    if isinstance(value, Hashable):
        return str(value)
    raise UnhashableDynamicParamError(f"{key} must be a hashable value, got {type(value).__name__}")


def dynamic_param_str_or_raise(params: Mapping[str, object], key: str) -> str | None:
    value: Final = params.get(key)
    if not value:
        return None
    if isinstance(value, str):
        return value
    raise TypeError(f"{key} must be a string, got {type(value).__name__}")


def credential_gated_exporters(
    exporters: "Iterable[ExporterSpec]", owner: "ExporterOwner"
) -> "tuple[ExporterSpec, ...]":
    """``exporters`` with the operator's destination replaced by a header-gated one.

    Used when a credential-mandatory backend is asked to build without the operator's
    own credentials, so only key/team destinations receive spans. Two things have to
    happen for that to mean "export nowhere": the placeholder console spec that
    ``OpenTelemetryV2Config`` folds in for an empty exporter list is dropped, or every
    span would be printed to stdout, and the gated spec keeps the owner so the
    override filter still recognises which backend this provider speaks for.
    """
    return (
        *(spec for spec in exporters if not is_unconfigured_placeholder(spec)),
        ExporterSpec(owner=owner, requires_headers=True),
    )
