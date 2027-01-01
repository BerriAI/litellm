import pytest

from litellm.litellm_core_utils import core_helpers, object_access


@pytest.mark.parametrize("name", ["SupportsGet", "as_object_list", "joined", "length_of", "require_get", "subscript"])
def test_core_helpers_still_serves_each_name_that_moved_to_object_access(name: str):
    assert getattr(core_helpers, name) is getattr(object_access, name)
