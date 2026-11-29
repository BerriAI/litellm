from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry, write
from litellm.rust_bridge.host.model_cost import generation, published

pytestmark = pytest.mark.usefixtures("local_model_cost_map")


def test_generation_moves_with_a_table_write_and_keeps_the_published_table() -> None:
    before: Final = generation()

    write(published(), {"lit-generation-probe": {"input_cost_per_token": 1.0}})
    after: Final = generation()

    assert after[0] is published()
    assert (after[1][2], after[1][1]) == (before[1][2] + 1, before[1][1] + 1)


def test_generation_moves_when_the_generalization_rules_are_installed_again() -> None:
    previous_rules: Final = list(get_fallback_generalization_rules())
    rules: Final = [{"name": "probe", "pattern": "^probe-", "model_info": {"input_cost_per_token": 1.0}}]
    before: Final = generation()
    try:
        set_fallback_generalizations(rules)
        replaced: Final = generation()
        set_fallback_generalizations(rules)
        reinstalled: Final = generation()
    finally:
        set_fallback_generalizations(previous_rules)

    assert len({before[1], replaced[1], reinstalled[1]}) == 3
    assert replaced[2][2] == rules


def test_a_registration_over_a_shared_row_keeps_every_name_serving_the_written_row() -> None:
    owner, names = next(
        (key, row.names)
        for key, row in litellm.model_cost.items()
        if isinstance(row, AliasedCostEntry) and len(row.names) > 1
    )
    saved: Final = litellm.model_cost[owner]
    try:
        litellm.register_model({owner: {"output_cost_per_token": 0.123}}, persist_across_reloads=False)
        written: Final = litellm.model_cost[owner]

        assert (written.names, "output_cost_per_token" in written.registered_fields) == (names, True)
        assert all(litellm.model_cost[name] is written for name in names)
        assert written["output_cost_per_token"] == 0.123
    finally:
        write(published(), dict.fromkeys(names, saved))
