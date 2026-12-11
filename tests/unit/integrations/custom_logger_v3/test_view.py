from types import MappingProxyType

import pytest

from litellm.integrations.custom_logger_v3.contract import Record, Surface
from litellm.integrations.custom_logger_v3.keys import OutputKey, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.view import (
    MappingSource,
    UndeclaredRead,
    UndeclaredReadError,
    Values,
    View,
)

MESSAGES = SurfaceKey(Surface.request_messages)
METADATA = SurfaceKey(Surface.metadata)
MODEL = RecordKey(Record.model)
VALUES = Values(MappingSource(MappingProxyType({MESSAGES: ("hi",), METADATA: "meta", MODEL: "gpt"})))


def test_an_undeclared_surface_read_returns_a_failure_value():
    view = View("guard", VALUES, frozenset({MESSAGES}))

    assert view.get(MESSAGES) == ("hi",)
    assert view.get(METADATA) == UndeclaredRead("guard", METADATA)


def test_an_undeclared_surface_read_by_subscript_raises():
    view = View("guard", VALUES, frozenset({MESSAGES}))

    with pytest.raises(UndeclaredReadError) as raised:
        _ = view[METADATA]

    assert raised.value.failure == UndeclaredRead("guard", METADATA)


def test_records_are_readable_without_declaring_them():
    assert View("guard", VALUES, frozenset())[MODEL] == "gpt"


def test_a_lazy_view_reads_every_key():
    view = View("guard", VALUES, None)

    assert (view[MESSAGES], view[METADATA]) == (("hi",), "meta")


def test_changed_values_shadow_the_source_without_touching_it():
    patched = VALUES.with_changes({METADATA: "new", OutputKey("guard", "seen"): 1})

    assert View("guard", patched, None)[METADATA] == "new"
    assert View("guard", VALUES, None)[METADATA] == "meta"
