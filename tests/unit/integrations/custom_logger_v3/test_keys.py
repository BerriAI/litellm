import pytest

from litellm.integrations.custom_logger_v3.contract import CapabilityKind, Record, Surface
from litellm.integrations.custom_logger_v3.keys import (
    HookValueKey,
    Key,
    KeyParseError,
    KeyParseFault,
    NamespaceKey,
    OutputKey,
    RecordKey,
    SurfaceKey,
    format_key,
    parse_key,
)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("request.messages", SurfaceKey(Surface.request_messages)),
        ("provider.response", SurfaceKey(Surface.provider_response)),
        ("route", SurfaceKey(Surface.route)),
        ("error", RecordKey(Record.error)),
        ("key_limits", RecordKey(Record.key_limits)),
        ("stream_chunk", HookValueKey("stream_chunk")),
        ("call_result", HookValueKey("call_result")),
        ("budgets.reservation", OutputKey("budgets", "reservation")),
        ("request.custom", OutputKey("request", "custom")),
        ("counters:team_daily", NamespaceKey(CapabilityKind.counters, "team_daily")),
        ("kv:budgets", NamespaceKey(CapabilityKind.kv, "budgets")),
    ],
)
def test_a_key_parses_from_and_formats_back_to_its_string_form(text: str, key: Key):
    assert parse_key(text) == key
    assert format_key(key) == text


@pytest.mark.parametrize(
    ("text", "fault"),
    [
        ("", KeyParseFault.unknown_name),
        ("unknown", KeyParseFault.unknown_name),
        ("budgets.", KeyParseFault.empty_part),
        (".reservation", KeyParseFault.empty_part),
        ("counters:", KeyParseFault.empty_part),
        (":team_daily", KeyParseFault.empty_part),
        ("queues:team_daily", KeyParseFault.unknown_capability),
    ],
)
def test_a_malformed_key_is_returned_as_a_parse_error(text: str, fault: KeyParseFault):
    assert parse_key(text) == KeyParseError(text, fault)
