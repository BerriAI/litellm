import importlib.util
import shutil
from collections import UserDict, UserList
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import Final, Union, cast, get_args, get_origin
from uuid import UUID

import pytest

from litellm.proxy.db import column_types
from litellm.proxy.db.column_types import (
    FALLBACK_SPEND_LOG_COLUMNS,
    conform_spend_log_columns,
    load_spend_log_scalar_columns,
)

EPOCH_UTC: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
EMPTY_BY_PYTHON_TYPE: Final = MappingProxyType(
    {
        "str": "",
        "int": 0,
        "float": 0,
        "bool": False,
        "datetime": EPOCH_UTC,
    }
)
SCALAR_PYTHON_TYPES: Final[tuple[type, ...]] = (str, int, float, bool, datetime)


def _scalar_kind(annotation: object) -> tuple[str, bool] | None:
    if get_origin(annotation) in (Union, UnionType):
        raw_args: Final[tuple[object, ...]] = get_args(annotation)
        members: Final = tuple(member for member in raw_args if member is not type(None))
        kind: Final = _scalar_kind(members[0]) if len(members) == 1 else None
        return None if kind is None else (kind[0], True)
    if isinstance(annotation, type) and annotation in SCALAR_PYTHON_TYPES:
        return (annotation.__name__, False)
    return None


def _load_scalar_columns() -> Mapping[str, tuple[str, bool]]:
    from prisma.models import LiteLLM_SpendLogs

    kinds: Final = {name: _scalar_kind(field.annotation) for name, field in LiteLLM_SpendLogs.model_fields.items()}
    return MappingProxyType({name: kind for name, kind in kinds.items() if kind is not None})


SCALAR_COLUMNS: Final = _load_scalar_columns()
JSON_COLUMNS: Final = ("messages", "response", "metadata", "request_tags", "proxy_server_request")
CONTAINERS: Final = (
    pytest.param([{"k": "v"}], id="list_of_dicts"),
    pytest.param([], id="empty_list"),
    pytest.param(("a", "b"), id="tuple"),
    pytest.param({"a"}, id="set"),
    pytest.param(frozenset({"a"}), id="frozenset"),
    pytest.param({"injected": 1}, id="dict"),
    pytest.param(MappingProxyType({"injected": 1}), id="mapping_proxy"),
)
SCALAR_VALUES: Final = (
    pytest.param("text", ("str",), id="str"),
    pytest.param(b"bytes", (), id="bytes"),
    pytest.param(7, ("int", "float"), id="int"),
    pytest.param(-2147483648, ("int", "float"), id="int32-min"),
    pytest.param(2147483647, ("int", "float"), id="int32-max"),
    pytest.param(-2147483649, ("float",), id="below-int32"),
    pytest.param(2147483648, ("float",), id="above-int32"),
    pytest.param(2**63, (), id="above-int64"),
    pytest.param(-(2**63) - 1, (), id="below-int64"),
    pytest.param(12.0, ("int", "float"), id="integral-float"),
    pytest.param(12.5, ("int", "float"), id="fractional-float"),
    pytest.param(float("nan"), (), id="nan"),
    pytest.param(float("inf"), (), id="infinite"),
    pytest.param(10**400, (), id="above-float-range"),
    pytest.param(Decimal("0.0042"), (), id="decimal"),
    pytest.param(True, ("bool",), id="bool"),
    pytest.param(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), ("datetime",), id="datetime"),
    pytest.param("2026-01-02T03:04:05.123Z", ("str", "datetime"), id="datetime-string"),
    pytest.param("2026-01-02t03:04:05.1z", ("str", "datetime"), id="lowercase-datetime"),
    pytest.param("2026-01-02T03:04:05.123456789Z", ("str", "datetime"), id="long-fraction-datetime"),
    pytest.param("2026-01-02T03:04:60Z", ("str", "datetime"), id="leap-second"),
    pytest.param("2026-01-02 03:04:05+00:00", ("str",), id="space-separated-date"),
    pytest.param("2026-02-30T03:04:05Z", ("str",), id="invalid-date"),
    pytest.param("2026-01-02T03:04:05+24:00", ("str",), id="invalid-offset"),
    pytest.param("2026-01-02T03:04:05", ("str",), id="date-without-offset"),
    pytest.param(None, (), id="none"),
)
BOOLEAN_EDGE_VALUES: Final[tuple[tuple[object, str], ...]] = (([], "list"), ({}, "dict"), (False, "false"))
FALLBACK_WARNING: Final = "No LiteLLM_SpendLogs schema found; using fallback spend-log columns"


@pytest.mark.parametrize("value", CONTAINERS)
def test_a_container_in_each_kind_of_scalar_column_is_replaced_by_that_columns_empty_value(value: object) -> None:
    row: Final = {
        "request_id": value,
        "agent_id": value,
        "total_tokens": value,
        "request_duration_ms": value,
        "spend": value,
        "startTime": value,
        "completionStartTime": value,
    }

    assert conform_spend_log_columns(row, containers_only=True) == {
        "request_id": "",
        "agent_id": None,
        "total_tokens": 0,
        "request_duration_ms": None,
        "spend": 0,
        "startTime": EPOCH_UTC,
        "completionStartTime": None,
    }


@pytest.mark.parametrize("column", sorted(SCALAR_COLUMNS))
@pytest.mark.parametrize("value", CONTAINERS)
def test_a_container_in_any_scalar_column_of_the_generated_model_is_replaced(column: str, value: object) -> None:
    kind, optional = SCALAR_COLUMNS[column]

    conformed: Final = conform_spend_log_columns({column: value}, containers_only=True)

    assert conformed == {column: None if optional else EMPTY_BY_PYTHON_TYPE[kind]}


def test_mapping_and_dict_in_datetime_column_are_sanitized() -> None:
    assert conform_spend_log_columns({"startTime": {"injected": 1}}) == {"startTime": EPOCH_UTC}
    assert conform_spend_log_columns({"completionStartTime": MappingProxyType({"injected": 1})}) == {
        "completionStartTime": None
    }


def test_conforming_returns_a_new_row_and_leaves_the_given_row_as_it_was() -> None:
    row: Final = {"agent_id": ["x"], "total_tokens": 3}

    conformed: Final = conform_spend_log_columns(row)

    assert row == {"agent_id": ["x"], "total_tokens": 3}
    assert conformed == {"agent_id": None, "total_tokens": 3}


@pytest.mark.parametrize("metadata", [{"b": 1, "a": [1]}, {"a": 1, 2: "b"}], ids=["string-keys", "mixed-keys"])
def test_recovered_request_id_is_the_same_after_a_redis_round_trip(metadata: dict[object, object]) -> None:
    from litellm.proxy.db.db_transaction_queue.redis_update_buffer import _decode_spend_log_row, _encode_spend_log_row

    row: Final = {"request_id": 7, "startTime": EPOCH_UTC, "total_tokens": 5, "metadata": metadata}
    replayed: Final = _decode_spend_log_row(_encode_spend_log_row(row))

    assert replayed is not None
    assert conform_spend_log_columns(replayed)["request_id"] == conform_spend_log_columns(row)["request_id"]


@pytest.mark.parametrize("column", sorted(SCALAR_COLUMNS))
@pytest.mark.parametrize("value, compatible_kinds", SCALAR_VALUES)
def test_scalar_columns_keep_only_compatible_values(
    column: str, value: object, compatible_kinds: tuple[str, ...]
) -> None:
    kind, optional = SCALAR_COLUMNS[column]
    row: Final = {column: value}

    if kind in compatible_kinds or (value is None and optional):
        assert conform_spend_log_columns(row) is row
    elif column == "request_id":
        conformed: Final = conform_spend_log_columns(row)
        request_id: Final = conformed["request_id"]
        assert isinstance(request_id, str) and request_id.startswith("recovered-")
        assert UUID(request_id.removeprefix("recovered-")).version == 5
        assert conform_spend_log_columns(row) == conformed
    else:
        assert conform_spend_log_columns(row) == {column: None if optional else EMPTY_BY_PYTHON_TYPE[kind]}


@pytest.mark.parametrize("column", JSON_COLUMNS)
@pytest.mark.parametrize("value", [[{"k": "v"}], ("a",), {"a"}, {"k": "v"}, '{"a": 1}'])
def test_a_json_column_is_not_touched(column: str, value: object) -> None:
    conformed: Final = conform_spend_log_columns({column: value})

    assert conformed[column] is value


def test_columns_the_row_lacks_are_left_alone() -> None:
    assert conform_spend_log_columns({"unrelated": ["kept"]}) == {"unrelated": ["kept"]}


def test_fallback_columns_match_schema_prisma() -> None:
    schema_path: Final = Path(column_types.__file__).resolve().parent.parent / "schema.prisma"
    assert FALLBACK_SPEND_LOG_COLUMNS == load_spend_log_scalar_columns((schema_path,))


def test_load_warns_once_when_no_schema_has_spend_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    other: Final = tmp_path / "other.prisma"
    other.write_text("model Other {\n  id Int @id\n}\n", encoding="utf-8")
    paths: Final = (tmp_path / "missing_a.prisma", other, tmp_path / "missing_b.prisma")
    assert load_spend_log_scalar_columns(paths) == FALLBACK_SPEND_LOG_COLUMNS
    assert caplog.messages == [FALLBACK_WARNING]


def test_load_respects_prisma_schema_path_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_schema: Final = tmp_path / "custom.prisma"
    custom_schema.write_text(
        "model LiteLLM_SpendLogs {\n"
        "  request_id String @id\n"
        "  custom_col Int?\n"
        "  is_cached Boolean\n"
        "  flag_opt Boolean?\n"
        "  started_at DateTime\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PRISMA_SCHEMA_PATH", str(custom_schema))
    assert load_spend_log_scalar_columns() == {
        "request_id": ("String", False),
        "custom_col": ("Int", True),
        "is_cached": ("Boolean", False),
        "flag_opt": ("Boolean", True),
        "started_at": ("DateTime", False),
    }


def _import_with_schema_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema: str, *, adjacent_schema: str | None = None
) -> Callable[[Mapping[str, object]], Mapping[str, object]]:
    override: Final = tmp_path / "override.prisma"
    override.write_text(schema, encoding="utf-8")
    monkeypatch.setenv("PRISMA_SCHEMA_PATH", str(override))
    if adjacent_schema is not None:
        (tmp_path / "schema.prisma").write_text(adjacent_schema, encoding="utf-8")
    isolated_path: Final = tmp_path / "db" / "column_types.py"
    isolated_path.parent.mkdir(parents=True)
    shutil.copy(Path(column_types.__file__), isolated_path)
    spec: Final = importlib.util.spec_from_file_location("isolated_column_types", isolated_path)
    assert spec is not None and spec.loader is not None
    module: Final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(  # cast-ok: dynamically loaded module attribute
        Callable[[Mapping[str, object]], Mapping[str, object]],
        module.__dict__["conform_spend_log_columns"],
    )


@pytest.mark.parametrize("with_adjacent_schema", (False, True))
@pytest.mark.parametrize(
    "override",
    (
        "model Other {\n  id Int @id\n}\n",
        "// model LiteLLM_SpendLogs {\nmodel Other {\n  id Int @id\n}\n",
        "  /// model LiteLLM_SpendLogs {\nmodel Other {\n  id Int @id\n}\n",
    ),
    ids=("absent", "comment", "documentation-comment"),
)
def test_import_skips_schema_override_without_spend_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_adjacent_schema: bool,
    override: str,
) -> None:
    conform: Final = _import_with_schema_override(
        tmp_path,
        monkeypatch,
        override,
        adjacent_schema="model LiteLLM_SpendLogs {\n  custom Int?\n}\n" if with_adjacent_schema else None,
    )
    row: Final = {"agent_id": ["bad"], "model": ["bad"], "custom": "bad"}
    assert conform(row) == ({**row, "custom": None} if with_adjacent_schema else {**row, "agent_id": None, "model": ""})
    assert caplog.messages == ([] if with_adjacent_schema else [FALLBACK_WARNING])


@pytest.mark.parametrize(
    "value, compatible_kinds",
    SCALAR_VALUES + tuple(pytest.param(value, (), id=value_id) for value, value_id in BOOLEAN_EDGE_VALUES),
)
def test_boolean_columns_keep_boolean_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object, compatible_kinds: tuple[str, ...]
) -> None:
    conform: Final = _import_with_schema_override(
        tmp_path, monkeypatch, "model LiteLLM_SpendLogs {\n  flag Boolean\n  optional_flag Boolean?\n}\n"
    )
    expected: Final = value if "bool" in compatible_kinds or value is False else None
    assert conform({"flag": value, "optional_flag": value}) == {
        "flag": False if expected is None else expected,
        "optional_flag": expected,
    }


def test_conform_spend_log_columns_returns_same_mapping_when_already_valid() -> None:
    valid_row: Final[dict[str, object]] = {
        "request_id": "req-123",
        "call_type": "acompletion",
        "api_key": "hashed-key",
        "spend": 0.0125,
        "total_tokens": 150,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "startTime": datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        "endTime": "2026-01-15T12:00:05.250Z",
        "completionStartTime": "2026-01-15T12:00:01+05:30",
        "model": "gpt-4o-mini",
        "agent_id": None,
        "request_duration_ms": 5250,
    }

    assert conform_spend_log_columns(valid_row) is valid_row
    assert conform_spend_log_columns(valid_row, containers_only=True) is valid_row


@pytest.mark.parametrize(
    ("raw_ts", "accepted"),
    [
        ("2026-01-15T12:00:00Z", True),
        ("2026-01-15T12:00:60Z", True),
        ("2026-01-15t23:59:59.123456-07:00", True),
        ("2026-02-30T12:00:00Z", False),
        ("2026-01-15T12:00:00", False),
        ("not-a-timestamp", False),
        (1700000000, False),
    ],
)
def test_conform_spend_log_columns_datetime_validation_edge_cases(raw_ts: object, accepted: bool) -> None:
    row: Final[dict[str, object]] = {"startTime": raw_ts}
    conformed: Final = conform_spend_log_columns(row)
    if accepted:
        assert conformed is row
    else:
        assert conformed["startTime"] == EPOCH_UTC


def test_conform_spend_log_columns_int_float_bounds_and_subclasses() -> None:
    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    valid: Final[dict[str, object]] = {
        "prompt_tokens": _IntSub(42),
        "completion_tokens": -(1 << 31),
        "total_tokens": (1 << 31) - 1,
        "spend": _FloatSub(0.5),
    }
    assert conform_spend_log_columns(valid) is valid

    invalid: Final[dict[str, object]] = {
        "prompt_tokens": 1 << 31,
        "completion_tokens": True,
        "total_tokens": float("nan"),
        "spend": float("inf"),
        "request_duration_ms": False,
    }
    conformed: Final = conform_spend_log_columns(invalid)
    assert conformed["prompt_tokens"] == 0
    assert conformed["completion_tokens"] == 0
    assert conformed["total_tokens"] == 0
    assert conformed["spend"] == 0
    assert conformed["request_duration_ms"] is None


def test_conform_spend_log_columns_containers_only_vs_full_request_id_recovery() -> None:
    row: Final[dict[str, object]] = {
        "request_id": {"nested": "bad"},
        "model": b"bytes-are-scalar",
        "agent_id": frozenset({"a"}),
    }

    containers_only: Final = conform_spend_log_columns(row, containers_only=True)
    assert containers_only["request_id"] == ""
    assert containers_only["model"] == b"bytes-are-scalar"
    assert containers_only["agent_id"] is None

    full: Final = conform_spend_log_columns(row, containers_only=False)
    assert isinstance(full["request_id"], str)
    assert full["request_id"].startswith("recovered-")
    assert full["model"] == ""
    assert full["agent_id"] is None


def test_conform_spend_log_columns_non_builtin_containers_and_float_int64_bounds() -> None:
    class _DateTimeSub(datetime):
        pass

    valid_upper: Final[dict[str, object]] = {
        "startTime": _DateTimeSub(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        "spend": (2**63) - 1,
        "request_duration_ms": -(1 << 31),
    }
    valid_lower: Final[dict[str, object]] = {
        "spend": -(2**63),
    }
    assert conform_spend_log_columns(valid_upper) is valid_upper
    assert conform_spend_log_columns(valid_lower) is valid_lower

    bad_row: Final[dict[str, object]] = {
        "model": UserDict({"nested": 1}),
        "api_key": UserList(["a", "b"]),
        "spend": 2**63,
        "request_duration_ms": float("-inf"),
    }
    containers_only: Final = conform_spend_log_columns(bad_row, containers_only=True)
    assert containers_only["model"] == ""
    assert containers_only["api_key"] == ""
    assert containers_only["spend"] == 2**63

    full: Final = conform_spend_log_columns(bad_row, containers_only=False)
    assert full["model"] == ""
    assert full["api_key"] == ""
    assert full["spend"] == 0
    assert full["request_duration_ms"] is None
    assert conform_spend_log_columns({"spend": -(2**63) - 1})["spend"] == 0
