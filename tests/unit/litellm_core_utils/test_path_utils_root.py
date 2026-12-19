import os

import pytest

from litellm.litellm_core_utils.path_utils import is_within, join_within, safe_join, try_safe_join


def test_root_base_directory_is_not_treated_as_escape():
    root = os.path.abspath(os.sep)
    target = os.path.join(root, "tmp")
    assert safe_join(root, "tmp") == os.path.realpath(target)
    assert is_within(target, root)
    assert join_within(root, "tmp") == os.path.normpath(target)
    assert try_safe_join(root, "tmp") == os.path.realpath(target)
