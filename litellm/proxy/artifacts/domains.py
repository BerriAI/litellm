"""The viewer receives only validated domain names, never storage or other gateway settings."""

import re
from collections.abc import Mapping
from typing import Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
)

_LABEL: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _valid_domain(pattern: str) -> bool:
    host: Final = pattern.removeprefix("*.")
    labels: Final = host.split(".")
    return (
        len(host) <= 253
        and len(labels) >= 2
        and not labels[-1].isdigit()
        and all(_LABEL.fullmatch(label) for label in labels)
    )


class ArtifactDomains(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_link_domains: tuple[str, ...] = Field(default=(), max_length=100)
    allowed_image_domains: tuple[str, ...] = Field(default=(), max_length=100)

    def with_saved_defaults(self, stored: Mapping[str, object]) -> "ArtifactDomains | None":
        """An explicit YAML list, including an empty one, takes precedence over the saved field."""
        try:
            return ArtifactDomains.model_validate(
                {
                    **{key: stored.get(f"artifact_{key}", ()) for key in ArtifactDomains.model_fields},
                    **self.model_dump(exclude_unset=True),
                }
            )
        except ValidationError:
            return None

    @field_validator("allowed_link_domains", "allowed_image_domains")
    @classmethod
    def validate_domains(cls, values: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        if values == ("*",) and info.field_name == "allowed_link_domains":
            return values
        normalized: Final = tuple(dict.fromkeys(value.strip().lower() for value in values))
        if not all(_valid_domain(value) for value in normalized):
            raise ValueError("Enter a domain or *.example.org. Only links can use * by itself.")
        return normalized


_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
DOMAIN_KEYS: Final = frozenset(f"artifact_{name}" for name in ArtifactDomains.model_fields)


def domain_updates(body: Mapping[str, object]) -> Mapping[str, JsonValue]:
    changes: Final = ArtifactDomains.model_validate(
        {key.removeprefix("artifact_"): body[key] for key in DOMAIN_KEYS if key in body}
    )
    values: Final = _JSON_OBJECT.validate_python(changes.model_dump(mode="json", exclude_unset=True))
    return {f"artifact_{key}": value for key, value in values.items()}
