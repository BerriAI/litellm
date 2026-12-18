import importlib.util
import shutil
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import Final, Union, cast, get_args, get_origin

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
LEGITIMATE_VALUES: Final = (
    pytest.param("text", id="str"),
    pytest.param(b"bytes", id="bytes"),
    pytest.param(7, id="int"),
    pytest.param(12.0, id="float"),
    pytest.param(Decimal("0.0042"), id="decimal"),
    pytest.param(True, id="bool"),
    pytest.param(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), id="datetime"),
    pytest.param(None, id="none"),
)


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

    assert conform_spend_log_columns(row) == {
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

    conformed: Final = conform_spend_log_columns({column: value})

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


@pytest.mark.parametrize("column", sorted(SCALAR_COLUMNS))
@pytest.mark.parametrize("value", LEGITIMATE_VALUES)
def test_a_value_that_is_not_a_container_is_kept_as_the_same_object(column: str, value: object) -> None:
    conformed: Final = conform_spend_log_columns({column: value})

    assert conformed[column] is value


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


def test_load_uses_fallback_when_no_schema_file_exists(tmp_path: Path) -> None:
    missing: Final = (tmp_path / "missing_a.prisma", tmp_path / "missing_b.prisma")
    assert load_spend_log_scalar_columns(missing) == FALLBACK_SPEND_LOG_COLUMNS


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


def test_import_succeeds_without_adjacent_schema_prisma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRISMA_SCHEMA_PATH", raising=False)
    isolated_path: Final = tmp_path / "db" / "column_types.py"
    isolated_path.parent.mkdir(parents=True)
    shutil.copy(Path(column_types.__file__), isolated_path)
    spec: Final = importlib.util.spec_from_file_location("isolated_column_types", isolated_path)
    assert spec is not None and spec.loader is not None
    module: Final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    conform: Final = cast(  # cast-ok: dynamically loaded module attribute
        Callable[[Mapping[str, object]], Mapping[str, object]],
        module.__dict__["conform_spend_log_columns"],
    )
    assert conform({"agent_id": ["bad"], "request_id": ["bad"]}) == {
        "agent_id": None,
        "request_id": "",
    }
