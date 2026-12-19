import json
from typing import Final

import pytest

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps, safe_json_structure, strip_null_bytes


def test_primitive_types():
    # Test basic primitive types
    assert safe_dumps("test") == '"test"'
    assert safe_dumps(123) == "123"
    assert safe_dumps(3.14) == "3.14"
    assert safe_dumps(True) == "true"
    assert safe_dumps(None) == "null"


def test_nested_structures():
    # Test nested dictionaries and lists
    data = {"name": "test", "numbers": [1, 2, 3], "nested": {"a": 1, "b": 2}}
    result = json.loads(safe_dumps(data))
    assert result["name"] == "test"
    assert result["numbers"] == [1, 2, 3]
    assert result["nested"] == {"a": 1, "b": 2}


def test_circular_reference():
    # Test circular reference detection
    d = {}
    d["self"] = d
    result = json.loads(safe_dumps(d))
    assert result["self"] == "CircularReference Detected"


def test_max_depth():
    # Test maximum depth handling
    deep_dict = {}
    current = deep_dict
    for i in range(15):
        current["deeper"] = {}
        current = current["deeper"]

    result = json.loads(safe_dumps(deep_dict, max_depth=5))
    assert "MaxDepthExceeded" in str(result)


def test_default_max_depth():
    # Test that default max depth still prevents infinite recursion
    deep_dict = {}
    current = deep_dict
    for i in range(1000):  # Create a very deep dictionary
        current["deeper"] = {}
        current = current["deeper"]

    result = json.loads(safe_dumps(deep_dict))  # No max_depth parameter provided
    assert "MaxDepthExceeded" in str(result)


def test_complex_types():
    # Test handling of sets and tuples
    data = {"set": {1, 2, 3}, "tuple": (4, 5, 6)}
    result = json.loads(safe_dumps(data))
    assert result["set"] == [1, 2, 3]  # Sets are converted to sorted lists
    assert result["tuple"] == [4, 5, 6]  # Tuples are converted to lists


def test_unserializable_object():
    # Test handling of unserializable objects
    class TestClass:
        def __str__(self):
            raise Exception("Cannot convert to string")

    obj = TestClass()
    result = json.loads(safe_dumps(obj))
    assert result == "Unserializable Object"


def test_non_standard_dict_keys():
    try:
        # Test handling of dictionaries with non-standard keys
        class GCCollector:
            def __str__(self):
                return "GCCollector"

        data = {GCCollector(): "value", "test": "test"}
        json_dump = safe_dumps(data)
        print(json_dump)
        result = json.loads(json_dump)
        assert result["test"] == "test"
    except Exception as e:
        print(e)
        import traceback

        traceback.print_exc()
        raise e


def test_non_standard_dict_keys_complex():
    try:
        # Test handling of dictionaries with non-standard keys
        class GCCollector:
            def __str__(self):
                return "GCCollector"

        data = [
            {"test": "test"},
            GCCollector(),
            {
                "bad_key": "bad_value",
            },
            {
                GCCollector(): "value",
            },
            {
                "bad_key": GCCollector(),
            },
            (GCCollector(), GCCollector()),
        ]
        json_dump = safe_dumps(data)
        print(json_dump)
        result = json.loads(json_dump)
        print("result=", json.dumps(result, indent=4))
        assert result[0]["test"] == "test"
        assert result[1] == "GCCollector"
        assert result[2]["bad_key"] == "bad_value"
        assert result[3] == {"GCCollector": "value"}  # non-str key is now stringified, not dropped
        assert result[4]["bad_key"] == "GCCollector"
        assert result[5][0] == "GCCollector"
        assert result[5][1] == "GCCollector"
    except Exception as e:
        print(e)
        import traceback

        traceback.print_exc()
        raise e


def test_strip_null_bytes_helper():
    assert strip_null_bytes("hello\x00world") == "helloworld"
    assert strip_null_bytes("\x00\x00abc\x00") == "abc"
    assert strip_null_bytes("no null here") == "no null here"


def test_null_byte_stripped_from_string():
    out = safe_dumps("hello\x00world")
    assert "\\u0000" not in out
    assert json.loads(out) == "helloworld"


def test_null_byte_stripped_in_nested_structure():
    data = {
        "messages": [{"role": "user", "content": "bad\x00content"}],
        "nested": {"k\x00ey": "v\x00alue"},
    }
    out = safe_dumps(data)
    assert "\\u0000" not in out
    result = json.loads(out)
    assert result["messages"][0]["content"] == "badcontent"
    assert result["nested"] == {"key": "value"}


def test_null_byte_stripped_in_fallback_str():
    class WithNullStr:
        def __str__(self):
            return "obj\x00repr"

    out = safe_dumps({"obj": WithNullStr()})
    assert "\\u0000" not in out
    assert json.loads(out)["obj"] == "objrepr"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_written_as_json_null(value: float) -> None:
    out = safe_dumps(
        {"cost_breakdown": {"total_cost": value, "output_cost": 0.006}, "costs": [value]}, non_finite_as_null=True
    )

    assert json.loads(out, parse_constant=lambda token: pytest.fail(f"non-JSON token {token}")) == {
        "cost_breakdown": {"total_cost": None, "output_cost": 0.006},
        "costs": [None],
    }


def test_a_set_holding_a_non_finite_float_sorts_its_finite_members_and_puts_null_last() -> None:
    assert json.loads(safe_dumps({"costs": {2.0, float("inf"), 1.0}}, non_finite_as_null=True)) == {
        "costs": [1.0, 2.0, None]
    }


def test_non_finite_floats_keep_their_value_unless_the_caller_asks_for_null() -> None:
    assert json.loads(safe_dumps({"timeout": float("inf"), "costs": [float("-inf")]})) == {
        "timeout": float("inf"),
        "costs": [float("-inf")],
    }


def test_clean_strings_are_not_run_through_replace():
    """Regression for LIT-3910.

    safe_dumps must not call ``str.replace`` on NUL-free strings. Running the
    NUL strip unconditionally on every value and dict key (the v1.89.x behavior)
    added per-request serialization overhead that scaled with payload size and
    showed up under ``store_prompts_in_spend_logs``. Clean strings, which are the
    overwhelming majority, must be returned untouched.
    """

    class ReplaceForbidden(str):
        def replace(self, *args, **kwargs):
            raise AssertionError("safe_dumps ran str.replace on a NUL-free string")

    data = {
        ReplaceForbidden("clean_key"): ReplaceForbidden("clean_value"),
        "nested": [ReplaceForbidden("a"), {"deep": ReplaceForbidden("b")}],
    }
    result = json.loads(safe_dumps(data))
    assert result["clean_key"] == "clean_value"
    assert result["nested"][0] == "a"
    assert result["nested"][1]["deep"] == "b"


def test_pydantic_base_model():
    from pydantic import BaseModel

    class InnerModel(BaseModel):
        value: int
        label: str

    class OuterModel(BaseModel):
        name: str
        inner: InnerModel
        tags: list

    outer = OuterModel(name="test", inner=InnerModel(value=42, label="hello"), tags=["a", "b"])

    # Test a pydantic model at the top level
    result = json.loads(safe_dumps(outer))
    assert result["name"] == "test"
    assert result["inner"] == {"value": 42, "label": "hello"}
    assert result["tags"] == ["a", "b"]

    # Test pydantic models nested inside dicts and lists
    data = {
        "healthy_endpoints": [outer, InnerModel(value=1, label="one")],
        "count": 2,
    }
    result = json.loads(safe_dumps(data))
    assert result["count"] == 2
    assert len(result["healthy_endpoints"]) == 2
    assert result["healthy_endpoints"][0]["name"] == "test"
    assert result["healthy_endpoints"][1] == {"value": 1, "label": "one"}


def test_tuple_dict_keys_are_stringified_not_dropped():
    """
    Regression for #32250.

    The OTel integration stores dedup markers in
    metadata["_otel_internal"]["spans_logged"] using tuple keys:

        spans_logged[("OpenTelemetry", id(self), *scope)] = True

    Previously safe_dumps silently dropped all non-str dict keys, turning
    spans_logged into {} in the serialized spend-log payload and causing
    unbounded growth of the in-memory spend_log_transactions queue.

    Non-str keys must now be converted via str() rather than discarded.
    """
    spans_logged = {
        ("OpenTelemetry", 12345, "success"): True,
        ("OpenTelemetry", 12346, "failure"): False,
    }
    metadata = {
        "_otel_internal": {
            "spans_logged": spans_logged,
        }
    }

    result = json.loads(safe_dumps({"metadata": metadata}))
    serialized_spans = result["metadata"]["_otel_internal"]["spans_logged"]

    # Keys must be preserved as their string representation, not silently dropped.
    assert serialized_spans != {}, "tuple keys must not be silently dropped"
    assert len(serialized_spans) == 2

    # Values must be preserved correctly.
    values = list(serialized_spans.values())
    assert True in values
    assert False in values


def test_integer_dict_keys_are_stringified():
    """Integer keys are valid JSON only as strings; safe_dumps must stringify them."""
    data = {1: "one", 2: "two", "three": 3}
    result = json.loads(safe_dumps(data))
    assert result["1"] == "one"
    assert result["2"] == "two"
    assert result["three"] == 3


def test_dict_key_with_raising_str_uses_placeholder():
    """A hashable key whose __str__ raises must not propagate the exception."""

    class RaisingKey:
        def __hash__(self):
            return 7

        def __eq__(self, other):
            return self is other

        def __str__(self):
            raise RuntimeError("intentional __str__ failure")

    data = {RaisingKey(): "value", "normal": 1}
    result = json.loads(safe_dumps(data))
    assert result.get("UnserializableKey") == "value", (
        "key whose __str__ raises should fall back to 'UnserializableKey'"
    )
    assert result["normal"] == 1


def test_safe_json_structure_keeps_tuples_and_stringifies_non_string_keys():
    data = {"models": ("a", "b"), "tags": {"y", "x"}, 1: "dropped", "nested": {"deep": ("c",)}}

    structure = safe_json_structure(data, value_transform=lambda key, value: value.upper())

    assert isinstance(structure, dict)
    assert structure == {
        "models": ("A", "B"),
        "tags": ["X", "Y"],
        "1": "DROPPED",
        "nested": {"deep": ("C",)},
    }
    assert type(structure["models"]) is tuple
    assert json.loads(safe_dumps(data)) == {
        "models": ["a", "b"],
        "tags": ["x", "y"],
        "1": "dropped",
        "nested": {"deep": ["c"]},
    }


def test_integer_limit_clamps_both_signs_and_leaves_bools_and_floats_alone() -> None:
    assert safe_json_structure(
        {"big": 10**400, "small": -(10**400), "inside": 7, "flag": True, "ratio": 1e300}, integer_limit=100
    ) == {"big": 100, "small": -100, "inside": 7, "flag": True, "ratio": 1e300}


def test_non_ascii_text_is_escaped_unless_the_caller_turns_ensure_ascii_off() -> None:
    data: Final = {"content": "Какая погода в Токио? 東京"}

    assert safe_dumps(data) == json.dumps(data)
    assert safe_dumps(data, ensure_ascii=False) == '{"content": "Какая погода в Токио? 東京"}'


@pytest.mark.parametrize("malformed", ["\ud83d", "\ude00 low", "\ud83d\ude00 pair"])
def test_surrogates_stay_escaped_with_ensure_ascii_off_so_the_text_encodes_as_utf8(malformed: str) -> None:
    data: Final = {"content": f"東京 {malformed} 晴れ"}

    dumped: Final = safe_dumps(data, ensure_ascii=False)

    assert dumped.encode("utf-8").decode("utf-8") == dumped
    assert dumped.startswith('{"content": "東京 \\u')
    assert json.loads(dumped) == json.loads(json.dumps(data))
