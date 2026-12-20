import importlib
from itertools import chain, product
from pathlib import Path
from typing import Final

import pytest


@pytest.mark.parametrize("group", ("agent-and-end-user", "key-alone", "org"))
def test_the_fixed_seeds_notice_the_servers_or_the_tools_of_any_one_level_being_ignored(
    monkeypatch: pytest.MonkeyPatch, group: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    plans: Final = importlib.import_module("integration._support.mcp_grant_plan")
    seeds: Final = tuple(fixed for fixed in plans.FIXED_SEEDS if fixed.group == group)
    settled: Final = tuple(
        chain.from_iterable(plans.settles_on(plans.random_plan(fixed.seed, fixed.levels)) for fixed in seeds)
    )
    unnoticed: Final = tuple(
        (level, part)
        for level, part in product(seeds[0].levels, ("servers", "tools"))
        if not any(plans.notices(mix, level, part) for mix in settled)
    )
    assert not unnoticed, unnoticed
