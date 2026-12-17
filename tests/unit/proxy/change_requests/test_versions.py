import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import pairwise
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import LiteralString

from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.proxy.change_requests.versions import (
    DeployFailed,
    Version,
    VersionConflict,
    record_version,
    record_version_updates,
    require_deploy,
)

EARLIER: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)
LIVE: Final[SnapshotConfig] = {"agent_name": "support", "tpm_limit": 5}
NEXT: Final[SnapshotConfig] = {"agent_name": "support", "tpm_limit": 6}


class _Tx:
    def __init__(self, matched: int | None = None) -> None:
        self.rows: tuple[Mapping[str, object], ...] = ()
        self.matched = matched

    async def execute_raw(self, query: LiteralString, *args: object) -> int:
        if query.startswith("UPDATE"):
            return self.matched if self.matched is not None else 1
        payload, resource_type = args
        assert resource_type == "agent" and isinstance(payload, str)
        batch: Final[Sequence[Mapping[str, object]]] = json.loads(payload)
        self.rows += tuple(batch)
        return self.matched if self.matched is not None else len(batch)


def _recorded(tx: _Tx) -> Sequence[tuple[object, object, object]]:
    return [(row["version"], row["made_from"], row["config"]) for row in tx.rows]


@pytest.mark.asyncio
@pytest.mark.parametrize(("old", "new"), [(None, None), (None, 0), (None, 2), (-1, 0), (0, 2), (3, 2), (3, 3), (3, 5)])
async def test_an_invalid_successor_records_neither_a_baseline_nor_a_write(old: int | None, new: int | None) -> None:
    tx: Final = _Tx()
    before: Final = None if old is None else Version(old, LIVE, "zed", EARLIER)
    after: Final = None if new is None else Version(new, NEXT, "ana", EARLIER)
    with pytest.raises(ValueError, match="version"):
        await record_version(tx, "agent", "a1", before=before, after=after, by="ana")
    assert not _recorded(tx)


@pytest.mark.asyncio
@pytest.mark.parametrize("after", [{"a": 1}, {"a": 1, "c": 4}, {"a": 1, "b": 3}, {"a": 1, "b": 5}, {"a": 4, "b": 1}])
async def test_a_batch_checks_every_predecessor_before_writing_any_history(after: Mapping[str, int]) -> None:
    tx: Final = _Tx()
    before: Final = {"a": Version(0, LIVE, "zed", EARLIER), "b": Version(3, LIVE, "zed", EARLIER)}
    written: Final = {key: Version(number, NEXT, "ana", EARLIER) for key, number in after.items()}
    with pytest.raises(ValueError, match=r"Missing updated resources|Expected version"):
        await record_version_updates(tx, "agent", before, written, "ana")
    assert not _recorded(tx)


@pytest.mark.asyncio
async def test_a_create_records_its_first_version() -> None:
    tx: Final = _Tx()
    await record_version(tx, "agent", "a1", before=None, after=Version(1, LIVE, "ana", EARLIER), by="ana")
    assert _recorded(tx) == [(1, None, LIVE)]
    assert (tx.rows[0]["resource_id"], tx.rows[0]["actor"]) == ("a1", "ana")


@pytest.mark.asyncio
async def test_a_reordered_batch_pairs_versions_by_resource_and_cannot_silently_skip_a_write() -> None:
    before: Final = {"a": Version(1, LIVE, "zed", EARLIER), "b": Version(3, NEXT, "zed", EARLIER)}
    after: Final = {"b": Version(4, LIVE, "ana", EARLIER), "a": Version(2, NEXT, "ana", EARLIER)}
    tx: Final = _Tx()
    await record_version_updates(tx, "agent", before, after, "ana")
    assert {row["resource_id"]: (row["version"], row["made_from"], row["config"]) for row in tx.rows} == {
        "a": (2, 1, NEXT),
        "b": (4, 3, LIVE),
    }
    with pytest.raises(VersionConflict):
        await record_version_updates(_Tx(matched=1), "agent", before, after, "ana")


@pytest.mark.asyncio
async def test_an_update_records_the_written_version() -> None:
    tx: Final = _Tx()
    await record_version(
        tx, "agent", "a1", before=Version(3, LIVE, "zed", EARLIER), after=Version(4, NEXT, "ana", EARLIER), by="ana"
    )
    assert _recorded(tx) == [(4, 3, NEXT)]


@pytest.mark.asyncio
async def test_the_first_write_to_a_version_0_resource_also_records_version_0_unless_present() -> None:
    tx: Final = _Tx()
    await record_version(
        tx, "agent", "a1", before=Version(0, LIVE, "zed", EARLIER), after=Version(1, NEXT, "ana", EARLIER), by="ana"
    )
    assert _recorded(tx) == [(0, 0, LIVE), (1, 0, NEXT)]
    authors: Final = [(row["actor"], row["decided_at"] == EARLIER.isoformat()) for row in tx.rows]
    assert authors == [("zed", True), ("ana", False)]


@pytest.mark.asyncio
async def test_a_delete_records_the_next_version_with_no_config() -> None:
    tx: Final = _Tx()
    await record_version(tx, "agent", "a1", before=Version(4, LIVE, "zed", EARLIER), after=None, by="ana")
    assert _recorded(tx) == [(5, 4, None)]


@pytest.mark.asyncio
@given(legacy=st.booleans(), limits=st.lists(st.integers(min_value=1, max_value=10000), max_size=20))
async def test_a_history_links_every_snapshot_and_delete_to_its_predecessor(
    legacy: bool, limits: Sequence[int]
) -> None:
    tx: Final = _Tx()
    first: Final = 0 if legacy else 1
    configs: Final[tuple[SnapshotConfig, ...]] = (LIVE, *({**LIVE, "tpm_limit": limit} for limit in limits))
    versions: Final = tuple(Version(i, config, "ana", EARLIER) for i, config in enumerate(configs, start=first))
    if not legacy:
        await record_version(tx, "agent", "a1", before=None, after=versions[0], by="ana")
    for before, after in pairwise(versions):
        await record_version(tx, "agent", "a1", before=before, after=after, by="ana")
    await record_version(tx, "agent", "a1", before=versions[-1], after=None, by="ana")
    assert _recorded(tx) == [
        (
            number,
            None if number == first and not legacy else max(0, number - 1),
            config,
        )
        for number, config in enumerate((*configs, None), start=first)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "matched"), [(3, 1), (4, 0)])
async def test_a_stale_deploy_returns_a_refusal_for_the_writer_to_roll_back(version: int, matched: int) -> None:
    tx: Final = _Tx(matched=matched)
    result: Final = await record_version(
        tx,
        "agent",
        "a1",
        before=Version(3, LIVE, "zed", EARLIER),
        after=Version(version, NEXT, "root", EARLIER),
        by="root",
        proposal_id="p1",
    )
    assert isinstance(result, Refusal)
    assert result == Refusal(status_code=409, detail="Change request p1 is out of date or already decided")
    with pytest.raises(DeployFailed) as failed:
        require_deploy(result)
    assert failed.value.status_code == 409
    assert str(failed.value) == result.detail
