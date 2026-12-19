from litellm.litellm_core_utils.json_validation_rule import normalize_json_schema_types


def test_union_type_list_is_normalized() -> None:
    assert normalize_json_schema_types({"type": ["STRING", "NULL"]}) == {"type": ["string", "null"]}


def test_mixed_case_type_is_normalized() -> None:
    assert normalize_json_schema_types({"type": "String"}) == {"type": "string"}


def test_nested_union_type_list_is_normalized() -> None:
    schema = {"type": "OBJECT", "properties": {"n": {"type": ["INTEGER", "NULL"]}}}
    assert normalize_json_schema_types(schema) == {
        "type": "object",
        "properties": {"n": {"type": ["integer", "null"]}},
    }


def test_unknown_union_member_is_preserved() -> None:
    assert normalize_json_schema_types({"type": ["STRING", "custom"]}) == {"type": ["string", "custom"]}


def test_non_type_list_values_are_preserved() -> None:
    assert normalize_json_schema_types({"enum": ["STRING", "NULL"]}) == {"enum": ["STRING", "NULL"]}
