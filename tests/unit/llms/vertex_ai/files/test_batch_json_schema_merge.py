import json
from collections.abc import Mapping
from typing import Final

from litellm.llms.vertex_ai.files.batch_json_schema_merge import BatchJsonSchemaMerge

_COLUMN: Final = ("request", "generation_config", "response_json_schema")


def _problem(merge: BatchJsonSchemaMerge, schema: Mapping[str, object], lineno: int) -> str | None:
    return merge.clash_problem(_COLUMN, schema, json.dumps(schema), lineno)


def test_distinct_schemas_that_load_together_are_all_accepted() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    schemas: Final = tuple(
        {"type": "object", "properties": {"answer": {"type": "string"}}, f"x{index}": True} for index in range(200)
    )

    problems: Final = tuple(_problem(merge, schema, lineno) for lineno, schema in enumerate(schemas, 1))

    assert problems == (None,) * len(schemas)


def test_a_clash_is_found_against_every_earlier_schema_not_only_the_last() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    answer: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}

    assert _problem(merge, answer, 1) is None
    assert _problem(merge, {**answer, "x": True}, 2) is None
    problem: Final = _problem(merge, {"type": "object", "properties": {"city": {"type": "string"}}}, 3)

    assert problem is not None
    assert "json_schema on line 1," in problem
    assert "set properties.city to null in that json_schema," in problem


def test_every_row_clashing_with_a_wide_schema_is_refused_naming_that_line() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    wide: Final = {"type": "object", "properties": {f"p{index}": {"type": "string"} for index in range(300)}}
    small: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}
    distinct: Final = tuple({**small, f"x{index}": True} for index in range(50))

    assert _problem(merge, wide, 1) is None
    problems: Final = tuple(
        _problem(merge, schema, lineno) for lineno, schema in enumerate((*distinct, small, small), 2)
    )

    assert all(problem is not None and "json_schema on line 1," in problem for problem in problems)
    assert problems[-1] == problems[-2]


def test_list_items_do_not_count_toward_the_column_cap() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=9)
    enum_properties: Final = {
        "type": "object",
        "properties": {"a": {"type": "string", "enum": ["x"]}, "b": {"type": "string", "enum": ["y"]}},
    }

    assert _problem(merge, enum_properties, 1) is None
    assert _problem(merge, {"type": "object", "properties": {"c": {"type": "string"}}}, 2) is not None


def test_a_schema_seen_again_as_a_new_object_gets_the_same_answer() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    answer: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}
    clashing: Final = tuple(
        {"type": "object", "properties": {f"city{index}": {"type": "string"}}} for index in range(20)
    )

    assert _problem(merge, answer, 1) is None
    first_answers: Final = tuple(_problem(merge, schema, lineno) for lineno, schema in enumerate(clashing, 2))
    again: Final = tuple(_problem(merge, dict(schema), lineno) for lineno, schema in enumerate(clashing, 30))

    assert _problem(merge, dict(answer), 50) is None
    assert all(problem is not None for problem in first_answers)
    assert again == first_answers

