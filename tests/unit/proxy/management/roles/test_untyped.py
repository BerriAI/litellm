from typing import Final

import pytest

from litellm.proxy.management.roles.untyped import is_list, is_mapping


@pytest.mark.parametrize(
    "value, mapping, array",
    [({"a": 1}, True, False), ([1], False, True), ((1,), False, True), ("ab", False, False), (None, False, False)],
)
def test_only_objects_and_arrays_are_narrowed(value: object, mapping: bool, array: bool) -> None:
    narrowed: Final = (is_mapping(value), is_list(value))
    assert narrowed == (mapping, array)
