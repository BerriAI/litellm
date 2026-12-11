from typing import Final

import pytest

from litellm.cost.rerank.calculator import billed_search_units
from litellm.types.rerank import RerankBilledUnits


@pytest.mark.parametrize(
    ("billed_units", "queries"),
    [
        pytest.param(RerankBilledUnits(search_units=0), 0, id="explicit-zero"),
        pytest.param(RerankBilledUnits(search_units=4), 4, id="reported-count"),
        pytest.param(RerankBilledUnits(search_units=None), 0, id="null-count"),
        pytest.param(RerankBilledUnits(), 0, id="omitted-count"),
    ],
)
def test_a_rerank_is_not_counted_as_one_query_when_the_response_reports_none(
    billed_units: RerankBilledUnits, queries: int
) -> None:
    counted: Final = billed_search_units(billed_units)
    assert counted == queries
