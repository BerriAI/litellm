from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final
from unittest.mock import AsyncMock, call

import pytest
from prisma import models as prisma_models
from prisma.builder import QueryBuilder

from litellm.repositories.chunked_in import (
    IN_LIST_CHUNK_SIZE,
    MAX_IN_LIST_CHUNK_SIZE,
    SameFieldFilterError,
    fetch_in_chunks,
    find_many_in,
    write_in_chunks,
)

SIZES: Final = (0, 1, 5_000, 5_001, 12_345)


def _matches(row: Mapping[str, object], where: Mapping[str, object]) -> bool:
    def clause(key: str, condition: object) -> bool:
        if key == "AND":
            return all(_matches(row, part) for part in condition)
        if isinstance(condition, Mapping):
            return row[key] in condition["in"]
        return row[key] == condition

    return all(clause(key, condition) for key, condition in where.items())


@dataclass
class FakeTable:
    """Evaluates the filters it is sent against in-memory rows, and records each one."""

    rows: list[dict[str, object]]
    filters: list[Mapping[str, object]] = field(default_factory=list)

    def _select(self, where: Mapping[str, object]) -> list[dict[str, object]]:
        self.filters.append(where)
        return [row for row in self.rows if _matches(row, where)]

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[dict[str, object]]:
        return self._select(where)

    def in_list_sizes(self) -> list[int]:
        return [len(_membership(where)["in"]) for where in self.filters]


def _membership(where: Mapping[str, object]) -> Mapping[str, Sequence[object]]:
    inner = where["AND"][1] if "AND" in where else where
    ((_, condition),) = inner.items()
    return condition


def _table(size: int) -> FakeTable:
    return FakeTable(rows=[{"id": f"id-{n}", "team": "even" if n % 2 == 0 else "odd"} for n in range(size + 10)])


def _ids(size: int) -> list[str]:
    return [f"id-{n}" for n in range(size)]


def _expected_chunks(size: int, chunk_size: int = IN_LIST_CHUNK_SIZE) -> list[int]:
    return [min(chunk_size, size - start) for start in range(0, size, chunk_size)]


async def test_array_queries_skip_empty_input_and_deduplicate_across_batches_in_first_seen_order() -> None:
    async def lookup(keys: list[str]) -> tuple[str, ...]:
        return ("|".join(keys),)

    assert await fetch_in_chunks((), lookup) == ()
    assert await fetch_in_chunks(iter(("b", "a", "b", "c", "a")), lookup, chunk_size=2) == ("b|a", "c")
    with pytest.raises(ValueError, match="chunk_size"):
        await fetch_in_chunks(("one",), lookup, chunk_size=0)


@pytest.mark.parametrize("size", SIZES)
async def test_find_many_in_returns_every_matching_row_in_bounded_chunks(size: int) -> None:
    table = _table(size)
    rows = await find_many_in(table, "id", _ids(size))
    assert [row["id"] for row in rows] == _ids(size)
    assert table.in_list_sizes() == _expected_chunks(size)


@pytest.mark.parametrize("size", SIZES)
async def test_writes_deduplicate_before_splitting_and_sum_only_affected_rows(size: int) -> None:
    values: Final = _ids(size)
    write: Final = AsyncMock(side_effect=lambda chunk: len(chunk) - 1)
    updated: Final = await write_in_chunks((*values, *values), write, atomicity="caller_transaction")
    assert updated == size - len(_expected_chunks(size))
    assert write.await_args_list == [
        call(values[start : start + IN_LIST_CHUNK_SIZE]) for start in range(0, size, IN_LIST_CHUNK_SIZE)
    ]


async def test_a_failed_chunk_stops_the_remaining_writes() -> None:
    write: Final = AsyncMock(side_effect=(1, RuntimeError("second write failed"), 1))
    with pytest.raises(RuntimeError, match="second write failed"):
        await write_in_chunks(("b", "a", "b", "c"), write, chunk_size=1, atomicity="per_chunk_ok")
    assert write.await_args_list == [call(["b"]), call(["a"])]


async def test_where_is_anded_with_each_chunk() -> None:
    table = _table(12_345)
    where = {"team": "even"}
    rows = await find_many_in(table, "id", _ids(12_345), where=where)
    assert [row["id"] for row in rows] == [f"id-{n}" for n in range(0, 12_345, 2)]
    assert [set(where_sent) for where_sent in table.filters] == [{"AND"}] * 3
    assert all(where_sent["AND"][0] == where for where_sent in table.filters)
    assert table.in_list_sizes() == _expected_chunks(12_345)


@pytest.mark.parametrize(
    "where",
    [
        {"id": "id-1"},
        {"id": {"not": "id-1"}},
        {"AND": [{"team": "even"}, {"id": {"in": ["id-1"]}}]},
        {"OR": ({"id": "id-1"},)},
        {"NOT": {"id": "id-1"}},
        {"AND": [{"OR": [{"NOT": {"id": "id-1"}}]}]},
    ],
)
async def test_where_filtering_the_chunked_field_is_refused_before_any_query(where: Mapping[str, object]) -> None:
    table = _table(3)
    with pytest.raises(SameFieldFilterError, match="`id`"):
        await find_many_in(table, "id", _ids(3), where=where)
    assert table.filters == []


def _find_many_query(where: Mapping[str, object]) -> str:
    return QueryBuilder(
        method="find_many", model=prisma_models.LiteLLM_Config, arguments={"where": where}
    ).build_query()


async def test_the_composed_filter_renders_like_a_hand_written_prisma_filter() -> None:
    table = FakeTable(rows=[{"param_name": "a", "param_value": 1}])
    await find_many_in(table, "param_name", ["a", "b", "a"], where={"param_value": 1})
    hand_written = {"AND": [{"param_value": 1}, {"param_name": {"in": ["a", "b"]}}]}
    assert _find_many_query(table.filters[0]) == _find_many_query(hand_written)


@pytest.mark.parametrize("chunk_size", [1, 7, 100, MAX_IN_LIST_CHUNK_SIZE])
async def test_custom_limits_apply_to_reads_and_writes(chunk_size: int) -> None:
    values: Final = _ids(chunk_size + 1)
    fetch: Final = AsyncMock(side_effect=lambda chunk: chunk)
    write: Final = AsyncMock(side_effect=len)
    assert await fetch_in_chunks(values, fetch, chunk_size=chunk_size) == tuple(values)
    assert await write_in_chunks(values, write, chunk_size=chunk_size, atomicity="per_chunk_ok") == len(values)
    assert write.await_args_list == fetch.await_args_list == [call(values[:-1]), call(values[-1:])]


@pytest.mark.parametrize("chunk_size", [-1, 0, MAX_IN_LIST_CHUNK_SIZE + 1])
@pytest.mark.parametrize("values", [[], ["id-0"]])
async def test_invalid_chunk_size_is_refused_before_any_query(chunk_size: int, values: list[str]) -> None:
    callback: Final = AsyncMock()
    with pytest.raises(ValueError, match="chunk_size"):
        await fetch_in_chunks(values, callback, chunk_size=chunk_size)
    with pytest.raises(ValueError, match="chunk_size"):
        await write_in_chunks(values, callback, atomicity="caller_transaction", chunk_size=chunk_size)
    callback.assert_not_awaited()
