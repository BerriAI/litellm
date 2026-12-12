import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import pairwise
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy.change_requests.types import Refusal, SnapshotConfig
from litellm.proxy.change_requests.versions import DeployFailed, Version, record_version

EARLIER: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)
LIVE: Final[SnapshotConfig] = {"agent_name": "support", "tpm_limit": 5}
NEXT: Final[SnapshotConfig] = {"agent_name": "support", "tpm_limit": 6}


class _VersionTable:
    def __init__(self, matched: int = 1) -> None:
        self.rows: tuple[tuple[str, Mapping[str, object]], ...] = ()
        self.updates: tuple[tuple[Mapping[str, object], Mapping[str, object]], ...] = ()
        self.matched = matched

    async def create(self, data: Mapping[str, object]) -> object:
        self.rows += (("create", data),)
        return data

    async def create_many(self, data: Sequence[Mapping[str, object]], *, skip_duplicates: bool) -> int:
        assert skip_duplicates
        self.rows += tuple(("create_many", row) for row in data)
        return len(data)

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        self.rows += (("update_many", data),)
        self.updates = (*self.updates, (where, data))
        return self.matched


class _Tx:
    def __init__(self, matched: int = 1) -> None:
        self.litellm_resourceversion = _VersionTable(matched)


def _recorded(tx: _Tx) -> Sequence[tuple[str, object, object, object]]:
    return [
        (
            call,
            row["version"],
            row["made_from"],
            json.loads(str(row["config"])) if "config" in row else None,
        )
        for call, row in tx.litellm_resourceversion.rows
    ]


@pytest.mark.asyncio
async def test_a_create_records_its_first_version() -> None:
    tx: Final = _Tx()
    await record_version(tx, "agent", "a1", before=None, after=Version(1, LIVE, "ana", EARLIER), by="ana")
    assert _recorded(tx) == [("create", 1, 0, LIVE)]
    assert {k: v for k, v in tx.litellm_resourceversion.rows[0][1].items() if k != "decided_at"} == {
        "resource_type": "agent",
        "resource_id": "a1",
        "made_from": 0,
        "version": 1,
        "status": "deployed",
        "created_by": "ana",
        "decided_by": "ana",
        "config": json.dumps(LIVE),
    }


@pytest.mark.asyncio
async def test_an_update_records_the_written_version() -> None:
    tx: Final = _Tx()
    await record_version(
        tx, "agent", "a1", before=Version(3, LIVE, "zed", EARLIER), after=Version(4, NEXT, "ana", EARLIER), by="ana"
    )
    assert _recorded(tx) == [("create", 4, 3, NEXT)]


@pytest.mark.asyncio
async def test_the_first_write_to_a_version_0_resource_also_records_version_0_unless_present() -> None:
    tx: Final = _Tx()
    await record_version(
        tx, "agent", "a1", before=Version(0, LIVE, "zed", EARLIER), after=Version(1, NEXT, "ana", EARLIER), by="ana"
    )
    assert _recorded(tx) == [("create_many", 0, 0, LIVE), ("create", 1, 0, NEXT)]
    authors: Final = [(row["created_by"], row["decided_at"] == EARLIER) for _, row in tx.litellm_resourceversion.rows]
    assert authors == [("zed", True), ("ana", False)]


@pytest.mark.asyncio
async def test_a_delete_records_the_next_version_with_no_config() -> None:
    tx: Final = _Tx()
    await record_version(tx, "agent", "a1", before=Version(4, LIVE, "zed", EARLIER), after=None, by="ana")
    assert _recorded(tx) == [("create", 5, 4, None)]
    assert "config" not in tx.litellm_resourceversion.rows[0][1]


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
        ("create_many" if number == 0 else "create", number, max(0, number - 1), config)
        for number, config in enumerate((*configs, None), start=first)
    ]


@pytest.mark.asyncio
async def test_a_deploy_marks_its_proposal_as_the_written_version_instead_of_inserting_one() -> None:
    tx: Final = _Tx()
    await record_version(
        tx,
        "agent",
        "a1",
        before=Version(3, LIVE, "zed", EARLIER),
        after=Version(4, NEXT, "ana", EARLIER),
        by="root",
        proposal_id="p1",
    )
    ((where, data),) = tx.litellm_resourceversion.updates
    assert tx.litellm_resourceversion.rows == (("update_many", data),)
    assert where == {"id": "p1", "status": "proposed", "made_from": 3}
    assert {key: value for key, value in data.items() if key != "decided_at"} == {
        "status": "deployed",
        "version": 4,
        "decided_by": "root",
        "config": json.dumps(NEXT),
    }


@pytest.mark.asyncio
async def test_a_deploy_of_a_create_lands_as_version_1_and_of_a_delete_as_the_next_version_with_no_config() -> None:
    created: Final = _Tx()
    await record_version(
        created, "agent", "a1", before=None, after=Version(1, LIVE, "root", EARLIER), by="root", proposal_id="p1"
    )
    deleted: Final = _Tx()
    await record_version(
        deleted, "agent", "a1", before=Version(4, LIVE, "zed", EARLIER), after=None, by="root", proposal_id="p2"
    )
    ((create_where, create_data),) = created.litellm_resourceversion.updates
    ((delete_where, delete_data),) = deleted.litellm_resourceversion.updates
    assert (create_where["made_from"], create_data["version"]) == (0, 1)
    assert (delete_where["made_from"], delete_data["version"], "config" in delete_data) == (4, 5, False)


@pytest.mark.asyncio
async def test_a_deploy_onto_a_version_0_resource_records_version_0_before_landing_the_proposal() -> None:
    tx: Final = _Tx()
    await record_version(
        tx,
        "agent",
        "a1",
        before=Version(0, LIVE, "zed", EARLIER),
        after=Version(1, NEXT, "root", EARLIER),
        by="root",
        proposal_id="p1",
    )
    ((where, data),) = tx.litellm_resourceversion.updates
    assert [call for call, _ in tx.litellm_resourceversion.rows] == ["create_many", "update_many"]
    assert (where["made_from"], data["version"]) == (0, 1)


@pytest.mark.asyncio
async def test_a_deploy_whose_proposal_no_longer_matches_raises_a_409_for_the_writer_to_roll_back() -> None:
    tx: Final = _Tx(matched=0)
    with pytest.raises(DeployFailed) as failed:
        await record_version(
            tx,
            "agent",
            "a1",
            before=Version(3, LIVE, "zed", EARLIER),
            after=Version(4, NEXT, "root", EARLIER),
            by="root",
            proposal_id="p1",
        )
    assert failed.value.refusal == Refusal(
        status_code=409, detail="Change request p1 is out of date or already decided"
    )
