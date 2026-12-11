import json
from pathlib import Path
from typing import Final

import pytest

from litellm.integrations.custom_logger_v3.contract import HOOK_SPECS, V2_HOOKS, Hook, LifecycleKind, V2Hook
from litellm.scripts.generate_callbacks_v3_contract import CONTRACT_JSON, CONTRACT_PY, load_contract, render


def test_the_committed_contract_module_is_regenerated_from_contract_json():
    assert render(load_contract()) == CONTRACT_PY.read_text()


@pytest.mark.parametrize("v2", tuple(V2Hook), ids=lambda v2: v2.value)
def test_a_v2_lifecycle_hook_maps_to_lifecycle_event_with_its_own_kind(v2: V2Hook):
    kinds: Final = frozenset(kind.value for kind in LifecycleKind)
    hook, kind = V2_HOOKS[v2]
    if v2.value in kinds:
        assert (hook, kind) == (Hook.lifecycle_event, LifecycleKind(v2.value))
    else:
        assert kind is None
        assert hook is not Hook.lifecycle_event


def test_the_hooks_that_write_error_are_the_ones_the_error_record_names():
    rows: Final = json.loads(Path(CONTRACT_JSON).read_text())["records"]
    error_row: Final = next(row for row in rows if row["name"] == "error")
    assert {hook.value for hook, spec in HOOK_SPECS.items() if spec.writes_error} == set(error_row["writable_in"])
