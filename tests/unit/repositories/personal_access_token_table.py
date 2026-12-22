"""An in-memory `LiteLLM_PersonalAccessToken` table behind the Prisma actions the repository calls."""

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final

FIRST_CREATED_AT: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TokenTable:
    def __init__(self) -> None:
        self.records = ()
        self.finds = 0
        self.set_reads = 0
        self.failure = None
        self.answer_read: Final = asyncio.Event()
        self.answers_released: Final = asyncio.Event()
        self.answers_released.set()

    @staticmethod
    def _holds(stored: object, wanted: object) -> bool:
        return stored in wanted["in"] if isinstance(wanted, Mapping) else stored == wanted

    def _matching(self, where: Mapping[str, object]) -> tuple[SimpleNamespace, ...]:
        return tuple(
            record
            for record in self.records
            if all(self._holds(getattr(record, name), value) for name, value in where.items())
        )

    async def find_unique(self, where: Mapping[str, object]) -> SimpleNamespace | None:
        self.finds += 1
        if self.failure is not None:
            raise self.failure
        found: Final = next(iter(self._matching(where)), None)
        self.answer_read.set()
        await self.answers_released.wait()
        return found

    def hold_answers(self) -> None:
        """Every find from now on reads its row at once and returns it only after `answers_released` is set."""
        self.answer_read.clear()
        self.answers_released.clear()

    async def find_many(
        self, where: Mapping[str, object], order: Mapping[str, str] | None = None
    ) -> Sequence[SimpleNamespace]:
        self.set_reads += 1
        if order is None:
            return self._matching(where)
        assert order == {"created_at": "desc"}
        return sorted(self._matching(where), key=lambda record: record.created_at, reverse=True)

    async def create(self, data: Mapping[str, object]) -> SimpleNamespace:
        record: Final = SimpleNamespace(
            **{**data, "grants": data["grants"].data},
            created_at=FIRST_CREATED_AT + timedelta(minutes=len(self.records)),
        )
        self.records = (*self.records, record)
        return record

    async def delete(self, where: Mapping[str, object]) -> SimpleNamespace | None:
        deleted: Final = self._matching(where)
        self.records = tuple(record for record in self.records if record not in deleted)
        return next(iter(deleted), None)


class TokenDatabase:
    """The Prisma client a repository is built over. Only the writer holds the table, as the repository is used."""

    def __init__(self) -> None:
        self.table = TokenTable()
        self.writer_db = SimpleNamespace(litellm_personalaccesstoken=self.table)
