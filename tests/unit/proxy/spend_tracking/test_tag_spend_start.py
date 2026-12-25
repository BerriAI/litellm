from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest

import litellm.proxy.proxy_server as ps
from litellm.models.tag import LiteLLM_TagTable
from litellm.proxy.auth import auth_checks
from litellm.proxy.spend_tracking.tag_spend_start import tags_counting_spend

_FINISHED: Final = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def _serve(monkeypatch: pytest.MonkeyPatch, answer: Mapping[str, datetime | None] | Exception) -> None:
    async def read(*_: object) -> Mapping[str, LiteLLM_TagTable] | Exception:
        if isinstance(answer, Exception):
            return answer
        return {name: LiteLLM_TagTable(tag_name=name, created_at=created) for name, created in answer.items()}

    monkeypatch.setattr(ps, "prisma_client", object())
    monkeypatch.setattr(auth_checks, "read_tag_objects_batch", read)


@pytest.mark.asyncio
async def test_only_tags_created_before_the_request_finished_count_its_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch,
        {
            "earlier": _FINISHED - timedelta(seconds=1),
            "same-moment": _FINISHED,
            "earlier-stored-without-zone": (_FINISHED - timedelta(seconds=1)).replace(tzinfo=None),
            "undated": None,
            "later": _FINISHED + timedelta(milliseconds=1),
        },
    )

    counted: Final = await tags_counting_spend(
        ["earlier", "same-moment", "earlier-stored-without-zone", "undated", "later", "no-row"], _FINISHED
    )

    assert counted == ["earlier", "same-moment", "earlier-stored-without-zone", "undated"]


@pytest.mark.asyncio
async def test_a_naive_finish_time_is_read_as_local_time(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, {"earlier": _FINISHED - timedelta(seconds=1), "later": _FINISHED + timedelta(seconds=1)})

    counted: Final = await tags_counting_spend(["earlier", "later"], _FINISHED.astimezone().replace(tzinfo=None))

    assert counted == ["earlier"]


@pytest.mark.asyncio
async def test_every_tag_counts_when_their_rows_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, ConnectionError("database is down"))

    assert await tags_counting_spend(["a", "b"], _FINISHED) == ["a", "b"]


@pytest.mark.asyncio
async def test_every_tag_counts_without_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ps, "prisma_client", None)

    assert await tags_counting_spend(["a"], _FINISHED) == ["a"]
    assert await tags_counting_spend(None, _FINISHED) is None
