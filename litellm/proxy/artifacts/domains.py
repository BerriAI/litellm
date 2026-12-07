"""Validate viewer destinations independently of storage and other gateway settings."""

import re
from collections.abc import Mapping
from typing import Final

from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from litellm._logging import verbose_proxy_logger
from litellm.types.llms.base_model import LiteLLMBaseModel

_LABEL: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_HTTPS_ORIGIN: Final = re.compile(r"https://([a-z0-9.-]+)(?::([1-9][0-9]{0,4}))?/?")


def _valid_domain(pattern: str) -> bool:
    host: Final = pattern.removeprefix("*.")
    labels: Final = host.split(".")
    return (
        len(host) <= 253
        and len(labels) >= 2
        and not re.fullmatch(r"[0-9]+|0x[0-9a-f]*", labels[-1])
        and all(_LABEL.fullmatch(label) for label in labels)
    )


def _data_origin(value: str) -> str:
    """Only a literal HTTPS origin can enter connect-src. Never expand a path to its whole host."""
    match: Final = _HTTPS_ORIGIN.fullmatch(value.strip().lower())
    if not match or not _valid_domain(match[1]):
        raise ValueError("Enter an exact HTTPS origin without a path or wildcard.")
    port: Final = match[2]
    if port and int(port) > 65535:
        raise ValueError("Enter a valid HTTPS port.")
    return f"https://{match[1]}" if not port or port == "443" else f"https://{match[1]}:{port}"


class ArtifactDomains(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_link_domains: tuple[str, ...] = Field(default=(), max_length=100)
    allowed_image_domains: tuple[str, ...] = Field(default=(), max_length=100)
    allowed_data_origins: tuple[str, ...] = Field(default=(), max_length=100)

    @field_validator("allowed_data_origins")
    @classmethod
    def validate_data_origins(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(_data_origin(value) for value in values))

    def with_saved_defaults(self, stored: Mapping[str, object]) -> "ArtifactDomains":
        """An explicit YAML list, including an empty one, takes precedence over the saved field."""
        configured: Final = self.model_dump(exclude_unset=True)
        return ArtifactDomains.model_validate(
            {
                key: configured[key] if key in configured else _saved_field(key, stored)
                for key in ArtifactDomains.model_fields
            }
        )

    @field_validator("allowed_link_domains", "allowed_image_domains")
    @classmethod
    def validate_domains(cls, values: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        if values == ("*",) and info.field_name == "allowed_link_domains":
            return values
        normalized: Final = tuple(dict.fromkeys(value.strip().lower() for value in values))
        if not all(_valid_domain(value) for value in normalized):
            raise ValueError("Enter a domain or *.example.org. Only links can use * by itself.")
        return normalized


def _saved_field(key: str, stored: Mapping[str, object]) -> object:
    saved: Final = stored.get(f"artifact_{key}", ())
    try:
        ArtifactDomains.model_validate({key: saved})
    except ValidationError:
        verbose_proxy_logger.warning(
            "Ignoring invalid stored artifact viewer setting %s; defaulting to empty",
            f"artifact_{key}",
        )
        return ()
    return saved


_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
DOMAIN_KEYS: Final = frozenset(f"artifact_{name}" for name in ArtifactDomains.model_fields)


def domain_updates(body: Mapping[str, object]) -> Mapping[str, JsonValue]:
    changes: Final = ArtifactDomains.model_validate(
        {key.removeprefix("artifact_"): body[key] for key in DOMAIN_KEYS if key in body}
    )
    values: Final = _JSON_OBJECT.validate_python(changes.model_dump(mode="json", exclude_unset=True))
    return {f"artifact_{key}": value for key, value in values.items()}
