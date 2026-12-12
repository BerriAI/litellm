from collections.abc import Mapping
from typing import Final

import pytest

from litellm.litellm_core_utils.model_flags import model_flag, stated_model_flags

FLAG: Final = "supports_stop_sequences"


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ((), None),
        ((None,), None),
        (({"mode": "chat"},), None),
        (({"supports_logit_bias": False},), None),
        (({FLAG: True},), True),
        (({FLAG: False},), False),
        ((None, {"mode": "chat"}, {FLAG: False}), False),
        (({FLAG: True}, {FLAG: False}), True),
        (({FLAG: False}, {FLAG: True}), False),
        (({FLAG: "false"}, {FLAG: 0}, {FLAG: None}), None),
        (({FLAG: "true"}, {FLAG: False}), False),
    ],
)
def test_model_flag_is_the_first_yes_or_no_a_row_states(
    rows: tuple[Mapping[str, object] | None, ...], expected: bool | None
) -> None:
    assert model_flag(FLAG, rows) is expected


def test_stated_model_flags_keeps_every_yes_and_no_in_row_order() -> None:
    rows: Final = ({FLAG: False}, None, {"mode": "chat"}, {FLAG: "true"}, {FLAG: 1}, {FLAG: True}, {FLAG: False})
    assert tuple(stated_model_flags(FLAG, rows)) == (False, True, False)
