"""Write the batch rates onto every cost map row that takes batches and leaves one unset.

Batch billing reads a cost map row's ``_batches`` fields, so a row of a provider LiteLLM runs
batches on has to carry them. This fills each one a row leaves out with the discounted standard rate, in both cost map
files, and touches no rate a row already sets. A row with a long-context rate or a scheduled price change is skipped,
and bills a batch at the discount as a row of any other provider does. Run it after adding or repricing such a row:

    uv run python litellm/scripts/ci_cd/fill_cost_map_batch_rates.py
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Final

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from litellm.cost.shared.batch_rates import DerivedRate, derived_batch_rates, takes_batches  # noqa: E402  # path first

COST_MAP_PATHS: Final = (
    REPO_ROOT / "model_prices_and_context_window.json",
    REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json",
)
_ROW_START: Final = re.compile(r'^    ("(?:[^"\\]|\\.)*"): \{$')
_FIELD: Final = re.compile(r'^        ("(?:[^"\\]|\\.)*"):')
_INPUT: Final = "input_cost_per_token"
_SCHEDULE: Final = "scheduled_pricing"


def _has_a_long_context_rate(row: Mapping[str, object]) -> bool:
    return any("_above_" in field and field.endswith("_tokens") and "cost" in field for field in row)


def missing_batch_rates(row: object) -> Mapping[str, DerivedRate]:
    """The batch rates ``row`` has to carry and leaves out. A row with a long-context rate is left alone: its batch
    price above the threshold is the provider's to state, and a flat batch rate written here would bill there too.
    So is a row with a scheduled price change, whose written batch rate would outlive the standard rate it discounts"""
    if not isinstance(row, dict) or not takes_batches(row) or _has_a_long_context_rate(row) or _SCHEDULE in row:
        return {}
    return derived_batch_rates(row)


def _anchor(fields: Mapping[str, int], rate: DerivedRate, start: int) -> int:
    return fields.get(rate.discounted_field, fields.get(f"{_INPUT}_batches", fields.get(_INPUT, start)))


def _with_comma(line: str) -> str:
    return line if line.endswith((",", "{")) else f"{line},"


def _written(lines: Sequence[str], index: int, new: Sequence[str], last_field: int) -> Sequence[str]:
    if not new:
        return (lines[index],)
    if index == last_field and not lines[index].endswith(","):
        return (_with_comma(lines[index]), *new[:-1], new[-1].removesuffix(","))
    return (lines[index], *new)


def _filled_row(lines: Sequence[str], missing: Mapping[str, DerivedRate]) -> Sequence[str]:
    fields: Final = {
        json.loads(match.group(1)): index for index, line in enumerate(lines) if (match := _FIELD.match(line))
    }
    anchored: Final = tuple(
        (_anchor(fields, rate, 0), f"        {json.dumps(field)}: {json.dumps(rate.rate)},")
        for field, rate in missing.items()
    )
    last_field: Final = max(fields.values())
    return tuple(
        chain.from_iterable(
            _written(lines, index, tuple(line for anchor, line in anchored if anchor == index), last_field)
            for index in range(len(lines))
        )
    )


def _filled_span(lines: Sequence[str], rows: Mapping[str, object]) -> Sequence[str]:
    match: Final = _ROW_START.match(lines[0])
    missing: Final = missing_batch_rates(rows.get(json.loads(match.group(1)))) if match else {}
    return _filled_row(lines, missing) if missing else lines


def filled(text: str) -> str:
    """``text``, a cost map file, with each missing batch rate written under the standard rate it discounts"""
    rows: Final = json.loads(text)
    lines: Final = text.split("\n")
    starts: Final = tuple(index for index, line in enumerate(lines) if _ROW_START.match(line))
    if not starts:
        return text
    spans: Final = zip(starts, (*starts[1:], len(lines)))
    return "\n".join(
        (*lines[: starts[0]], *chain.from_iterable(_filled_span(lines[start:end], rows) for start, end in spans))
    )


def main() -> int:
    for path in COST_MAP_PATHS:
        text: Final = path.read_text(encoding="utf-8")
        new: Final = filled(text)
        json.loads(new)
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"filled {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
