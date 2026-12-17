from __future__ import annotations

import binascii
import hmac
import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, StrictStr, ValidationError

from litellm.proxy.agent_endpoints.agent_revision import HistoryKeyUnavailable, Refused, UnreadableRevision
from litellm.proxy.agent_endpoints.change_request_reads import (
    AGENT_REVISIONS,
    NOT_FOUND,
    Actor,
    AgentChangeSummary,
    Status,
    Version,
)
from litellm.proxy.agent_endpoints.revision_shape import PROPOSAL_KINDS
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_BAD_CURSOR: Final = Refused(400, "invalid_page", "Reload the list to start again.", "cursor")
_SELECT: Final = f"SELECT {','.join(AgentChangeSummary.model_fields)} {AGENT_REVISIONS}"
_QUEUE_ORDER: Final = "ORDER BY created_at DESC,id DESC LIMIT $1"


class AgentChangePage(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: tuple[AgentChangeSummary, ...]
    next_cursor: str | None


class _Position(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: StrictStr
    created_at: AwareDatetime
    version: Version | None


@dataclass(frozen=True, slots=True)
class Listing:
    actor: Actor
    status: Status | None = None
    resource_id: str | None = None
    limit: int = 50
    cursor: str | None = None

    @property
    def history(self) -> bool:
        return self.status == "deployed" and self.resource_id is not None

    def _signature(self, data: bytes) -> bytes:
        key: Final = get_salt_key()
        if not key:
            raise HistoryKeyUnavailable
        scope: Final = json.dumps(("acr-page-v1", self.actor.user_id, self.actor.admin, self.status, self.resource_id))
        return hmac.digest(key.encode(), scope.encode() + data, "sha256")

    def _encode(self, row: AgentChangeSummary) -> str:
        data: Final = _Position(id=row.id, created_at=row.created_at, version=row.version).model_dump_json().encode()
        return urlsafe_b64encode(self._signature(data) + data).decode()

    def _decode(self, cursor: str) -> _Position | Refused:
        try:
            raw: Final = urlsafe_b64decode(cursor)
            if urlsafe_b64encode(raw).decode() != cursor or not hmac.compare_digest(
                raw[:32], self._signature(raw[32:])
            ):
                return _BAD_CURSOR
            return _Position.model_validate_json(raw[32:])
        except (ValueError, ValidationError, binascii.Error):
            return _BAD_CURSOR

    async def _history(self, tx: PrismaTransaction, position: _Position | None) -> Sequence[Mapping[str, object]]:
        seek: Final = " AND version < $3" if position else ""
        args: Final = (position.version,) if position else ()
        return await tx.query_raw(
            f"{_SELECT} AND resource_id=$2 AND status='deployed' AND version IS NOT NULL{seek} "
            "ORDER BY version DESC LIMIT $1",
            self.limit + 1,
            self.resource_id,
            *args,
        )

    async def _queue(self, tx: PrismaTransaction, position: _Position | None) -> Sequence[Mapping[str, object]]:
        scope: Final = (
            ("created_by", None if self.actor.admin else self.actor.user_id),
            ("status", self.status),
            ("resource_id", self.resource_id),
        )
        filters: Final = tuple((name, value) for name, value in scope if value is not None)
        where: Final = "".join(f" AND {name}=${i}" for i, (name, _) in enumerate(filters, start=2))
        offset: Final = len(filters) + 2
        seek: Final = f" AND (created_at,id)<(${offset}::timestamptz,${offset + 1})" if position else ""
        start: Final = (position.created_at.isoformat(), position.id) if position else ()
        # Each kind can seek its own index prefix. The final merge sees at most two pages plus lookahead.
        arms: Final = " UNION ALL ".join(
            f"({_SELECT} AND kind='{kind}'{where}{seek} {_QUEUE_ORDER})" for kind in sorted(PROPOSAL_KINDS)
        )
        return await tx.query_raw(f"{arms} {_QUEUE_ORDER}", self.limit + 1, *(value for _, value in filters), *start)

    async def page(self, tx: PrismaTransaction) -> AgentChangePage | Refused:
        if self.history and not self.actor.admin:
            return NOT_FOUND
        position: Final = self._decode(self.cursor) if self.cursor is not None else None
        if isinstance(position, Refused):
            return position
        rows: Final = await (self._history(tx, position) if self.history else self._queue(tx, position))
        try:
            items: Final = tuple(AgentChangeSummary.model_validate(item) for item in rows[: self.limit])
        except ValidationError as exc:
            raise UnreadableRevision from exc
        return AgentChangePage(items=items, next_cursor=self._encode(items[-1]) if len(rows) > self.limit else None)
