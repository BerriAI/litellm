from __future__ import annotations

import base64
import hmac
from dataclasses import dataclass, field
from typing import Final

from pydantic import BaseModel, ConfigDict

_PREFIX: Final = base64.urlsafe_b64encode(b"litellm_proxy:vertex_interaction;").decode("ascii")


class VertexInteractionId(BaseModel):
    model_config = ConfigDict(frozen=True)
    project: str
    location: str
    raw_id: str


@dataclass(frozen=True, slots=True)
class InvalidInteractionId:
    detail: str = "Invalid Vertex interaction ID. Use the ID returned by this proxy."


def _base64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


@dataclass(frozen=True, slots=True)
class InteractionIdCodec:
    signing_key: bytes = field(repr=False)

    def _signature(self, payload: str) -> str:
        return _base64url(hmac.digest(self.signing_key, payload.encode(), "sha256"))

    def encode(self, project: str, location: str, raw_id: str) -> str:
        interaction: Final = VertexInteractionId(project=project, location=location, raw_id=raw_id)
        payload: Final = _PREFIX + _base64url(interaction.model_dump_json().encode())
        return f"{payload}.{self._signature(payload)}"

    def decode(self, value: str) -> VertexInteractionId | InvalidInteractionId | None:
        if not value.startswith(_PREFIX):
            return None
        payload, _, signature = value.partition(".")
        if not signature.isascii() or not hmac.compare_digest(signature, self._signature(payload)):
            return InvalidInteractionId()
        encoded: Final = payload.removeprefix(_PREFIX)
        try:
            data: Final = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
            return VertexInteractionId.model_validate_json(data)
        except ValueError:
            return InvalidInteractionId()
