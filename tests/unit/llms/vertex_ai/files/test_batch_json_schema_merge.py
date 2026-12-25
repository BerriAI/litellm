from typing import Final

from litellm.llms.vertex_ai.files.batch_json_schema_merge import BatchJsonSchemaMerge

_COLUMN: Final = ("request", "generation_config", "response_json_schema")


def test_distinct_schemas_that_load_together_are_all_accepted() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    schemas: Final = tuple(
        {"type": "object", "properties": {"answer": {"type": "string"}}, f"x{index}": True} for index in range(200)
    )

    problems: Final = tuple(merge.clash_problem(_COLUMN, schema, lineno) for lineno, schema in enumerate(schemas, 1))

    assert problems == (None,) * len(schemas)


def test_a_clash_is_found_against_every_earlier_schema_not_only_the_last() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    answer: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}

    assert merge.clash_problem(_COLUMN, answer, 1) is None
    assert merge.clash_problem(_COLUMN, {**answer, "x": True}, 2) is None
    problem: Final = merge.clash_problem(_COLUMN, {"type": "object", "properties": {"city": {"type": "string"}}}, 3)

    assert problem is not None
    assert "json_schema on line 1," in problem
    assert "set properties.city to null in that json_schema," in problem


def test_every_row_clashing_with_a_wide_schema_is_refused_naming_that_line() -> None:
    merge: Final = BatchJsonSchemaMerge(max_tracked_fields=100_000)
    wide: Final = {"type": "object", "properties": {f"p{index}": {"type": "string"} for index in range(300)}}
    small: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}
    distinct: Final = tuple({**small, f"x{index}": True} for index in range(50))

    assert merge.clash_problem(_COLUMN, wide, 1) is None
    problems: Final = tuple(
        merge.clash_problem(_COLUMN, schema, lineno) for lineno, schema in enumerate((*distinct, small, small), 2)
    )

    assert all(problem is not None and "json_schema on line 1," in problem for problem in problems)
    assert problems[-1] == problems[-2]
