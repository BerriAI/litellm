from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from typing_extensions import ReadOnly, TypedDict


@dataclass(frozen=True, slots=True)
class ModelCooldownId:
    """One wildcard deployment's cooldown for one served model, kept apart from every deployment ID.

    Its keys are the compact ``json.dumps`` of ``[deployment_id, model]`` with ``ensure_ascii``, which
    writes a surrogate code point the way it writes the astral character the pair spells, so both
    fields must be Unicode text: that keeps the encoding injective, and the native store can carry
    nothing else."""

    deployment_id: str
    model: str
    batch: bool = False

    def __post_init__(self) -> None:
        for name, text in (("deployment_id", self.deployment_id), ("model", self.model)):
            try:
                text.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError(f"ModelCooldownId.{name} is not Unicode text: {text!r}") from error


CooldownId: TypeAlias = str | ModelCooldownId


class CooldownCacheValue(TypedDict):
    exception_received: ReadOnly[str]
    status_code: ReadOnly[str]
    timestamp: ReadOnly[float]
    cooldown_time: ReadOnly[float]


ROUTER_COOLDOWNS_TARGET: Final = "router_cooldowns"
ActiveCooldowns: TypeAlias = Sequence[tuple[CooldownId, CooldownCacheValue]]
