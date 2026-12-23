import re
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.applied_budgets.entities import (
    MIGRATED,
    EntitySpec,
    LinkedBudget,
    OwnLimits,
    compound_entity_id,
)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("a:b", "c"), ("a", "b:c")),
        (("1:a", "b"), ("1", "a:b")),
        (("a", ""), ("", "a")),
    ],
)
def test_members_whose_ids_contain_separators_never_share_an_entity_id(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    assert compound_entity_id(*first) != compound_entity_id(*second)


def _row_columns(spec: EntitySpec) -> frozenset[str]:
    limits: Final = spec.limits
    windows: Final = ("budget_limits",) if spec.has_windows else ()
    spend: Final = () if spec.spend_stays_on_row else ("spend",)
    if isinstance(limits, OwnLimits):
        return frozenset((*limits.rule_columns, *limits.progress_columns, *windows, *spend))
    if isinstance(limits, LinkedBudget):
        links: Final = (limits.column, limits.override, limits.override_expires_at)
        return frozenset((*(link for link in links if link is not None), *windows, *spend))
    read_from_row: Final = tuple(
        column for column, value in zip(limits.own.rule_columns, limits.effective) if f"e.{column}" in value
    )
    return frozenset((*read_from_row, *limits.own.progress_columns, limits.column, *windows, *spend))


def _marked_legacy(schema: str) -> dict[str, frozenset[str]]:
    models: Final = re.findall(r"^model (\w+) \{\n(.*?)^\}", schema, re.MULTILINE | re.DOTALL)
    marked: Final = {
        model: frozenset(re.findall(r"^\s+(\w+)\s.*// applied-budgets-legacy$", body, re.MULTILINE))
        for model, body in models
    }
    return {model: columns for model, columns in marked.items() if columns}


@pytest.mark.parametrize(
    "schema",
    ["litellm/proxy/schema.prisma", "litellm/schema.prisma", "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"],
)
def test_the_schema_marks_exactly_the_columns_applied_budgets_take_over(schema: str) -> None:
    root: Final = Path(__file__).resolve().parents[4]
    assert _marked_legacy((root / schema).read_text(encoding="utf-8")) == {
        spec.table.strip('"'): _row_columns(spec) for spec in MIGRATED
    }
