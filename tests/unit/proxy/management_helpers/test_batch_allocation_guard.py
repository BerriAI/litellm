import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.constants import MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY
from litellm.proxy.management_helpers.batch_allocation_guard import reject_batch_allocations_over_pools

pytestmark = pytest.mark.usefixtures("row_stores")


_POOLS: Final = MappingProxyType({"gpt-5.5": 1000})


class _OtherTeams:
    def __init__(self, allocations: Sequence[Mapping[str, int]]) -> None:
        self._rows: Final = tuple({"allocations": json.dumps(allocation)} for allocation in allocations)
        self.queries = 0

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.queries += 1
        return self._rows


def _metadata(allocations: Mapping[str, int] | None) -> Mapping[str, object]:
    return {} if allocations is None else {MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY: allocations}


async def _save(requested: Mapping[str, int] | None, stored: Mapping[str, int] | None, db: _OtherTeams) -> None:
    await reject_batch_allocations_over_pools(
        _metadata(requested),
        _metadata(stored),
        owner="team",
        owner_id="team-a",
        db=db,
        pools=_POOLS,
        model_group_of=str,
        pool_group_of=str,
    )


@pytest.mark.parametrize(
    ("requested", "stored"),
    [
        ({"gpt-5.5": 400}, {"gpt-5.5": 900}),
        (None, {"gpt-5.5": 900}),
        ({"gpt-5.5": 900, "unpooled-model": 50}, {"gpt-5.5": 900}),
    ],
    ids=["lowering", "removing", "adding a model with no pool"],
)
@pytest.mark.asyncio
async def test_a_save_that_raises_no_pooled_allocation_never_reads_other_owners(requested, stored):
    db: Final = _OtherTeams(({"gpt-5.5": 800},))

    await _save(requested, stored, db)

    assert db.queries == 0


@pytest.mark.parametrize(
    ("requested", "stored"),
    [({"gpt-5.5": 300}, None), ({"gpt-5.5": 300}, {"gpt-5.5": 100})],
    ids=["adding", "raising"],
)
@pytest.mark.asyncio
async def test_a_save_that_raises_a_pooled_allocation_is_checked_against_other_owners(requested, stored):
    with pytest.raises(HTTPException) as refused:
        await _save(requested, stored, _OtherTeams(({"gpt-5.5": 800},)))

    assert refused.value.status_code == 400
    assert "would add up to 1100" in refused.value.detail

    await _save(requested, stored, _OtherTeams(({"gpt-5.5": 700},)))
