import copy
from collections.abc import Callable
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final

import pytest

from litellm.litellm_core_utils.plain_copy import copy_plain


def test_nested_dicts_and_lists_are_copied_all_the_way_down() -> None:
    original: Final = {"rates": [{"input": 1e-6, "tiers": [1, None, True]}], "name": "gpt-5.6"}
    copied: Final = copy_plain(original)

    assert copied == original
    copied["rates"][0]["tiers"].append(2)
    copied["rates"][0]["input"] = 0
    assert original == {"rates": [{"input": 1e-6, "tiers": [1, None, True]}], "name": "gpt-5.6"}


def test_other_objects_are_copied_the_way_deepcopy_copies_them() -> None:
    class Counted(dict[str, int]):
        pass

    counted: Final = Counted(seen=1)
    original: Final = {"at": datetime(2026, 1, 1, tzinfo=timezone.utc), "pair": ([1], 2), "counted": counted}
    copied: Final = copy_plain(original)

    assert copied == copy.deepcopy(original)
    assert type(copied["counted"]) is Counted and copied["counted"] is not counted
    assert copied["pair"][0] is not original["pair"][0]


@pytest.mark.parametrize("copier", [copy.deepcopy, copy_plain])
def test_a_value_deepcopy_refuses_is_refused_here_too(copier: Callable[[object], object]) -> None:
    with pytest.raises(TypeError, match="mappingproxy"):
        copier({"view": MappingProxyType({"a": 1})})


def test_a_value_nested_past_the_depth_limit_is_still_copied() -> None:
    original: Final[dict[str, object]] = {}
    innermost: dict[str, object] = original
    for _ in range(150):
        deeper: dict[str, object] = {}
        innermost["next"] = deeper
        innermost = deeper
    innermost["rate"] = 1
    copied: Final = copy_plain(original)

    assert copied == original
    innermost["rate"] = 2
    assert copied != original


def test_a_value_that_refers_to_itself_does_not_recurse_forever() -> None:
    original: Final[dict[str, object]] = {"rate": 1}
    original["self"] = original

    assert copy_plain(original)["rate"] == 1
