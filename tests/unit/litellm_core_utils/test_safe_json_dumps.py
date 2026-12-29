import json
from enum import IntEnum, StrEnum
from typing import Final, NamedTuple

import pytest

from litellm.litellm_core_utils.safe_json_dumps import (
    escape_surrogates,
    safe_dumps,
    safe_json_structure,
    strip_null_bytes,
)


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
        assert result[3] == {}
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


def test_safe_json_structure_keeps_tuples_and_drops_non_string_keys():
    data = {"models": ("a", "b"), "tags": {"y", "x"}, 1: "dropped", "nested": {"deep": ("c",)}}

    structure = safe_json_structure(data, value_transform=lambda key, value: value.upper())

    assert isinstance(structure, dict)
    assert structure == {"models": ("A", "B"), "tags": ["X", "Y"], "nested": {"deep": ("C",)}}
    assert type(structure["models"]) is tuple
    assert json.loads(safe_dumps(data)) == {"models": ["a", "b"], "tags": ["x", "y"], "nested": {"deep": ["c"]}}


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


def test_safe_dumps_direct_path_handles_shared_dag_without_false_cycle() -> None:
    shared_dict: Final = {"k": "v", "nums": [1, 2]}
    shared_list: Final = [10, 20]
    dag: Final = {
        "a": shared_dict,
        "b": shared_dict,
        "lists": [shared_list, shared_list],
        "nested": (shared_dict, shared_list),
    }

    dumped: Final = safe_dumps(dag)
    assert json.loads(dumped) == {
        "a": {"k": "v", "nums": [1, 2]},
        "b": {"k": "v", "nums": [1, 2]},
        "lists": [[10, 20], [10, 20]],
        "nested": [{"k": "v", "nums": [1, 2]}, [10, 20]],
    }


def test_safe_dumps_detects_nested_cycles_while_keeping_siblings() -> None:
    cyclic_list: list[object] = ["ok"]
    cyclic_list.append(cyclic_list)
    cyclic_dict: dict[str, object] = {"a": 1}
    cyclic_dict["self"] = cyclic_dict

    assert json.loads(safe_dumps({"list": cyclic_list, "dict": cyclic_dict})) == {
        "list": ["ok", "CircularReference Detected"],
        "dict": {"a": 1, "self": "CircularReference Detected"},
    }


def test_safe_dumps_strips_nul_bytes_in_keys_values_and_str_subclasses() -> None:
    class _TaggedStr(str):
        pass

    payload: Final = {
        "bad\x00key": "val\x00ue",
        "nested": ["a\x00b", _TaggedStr("sub\x00str")],
        _TaggedStr("sub\x00key"): "ok",
    }

    dumped: Final = safe_dumps(payload)
    assert "\u0000" not in dumped
    assert "\x00" not in dumped
    assert json.loads(dumped) == {
        "badkey": "value",
        "nested": ["ab", "substr"],
        "subkey": "ok",
    }


def test_safe_dumps_nul_key_collision_matches_safe_json_structure() -> None:
    forward: Final = {"a\x00b": 1, "ab": 2}
    reverse: Final = {"ab": 2, "a\x00b": 1}

    assert json.loads(safe_dumps(forward)) == safe_json_structure(forward) == {"ab": 2}
    assert json.loads(safe_dumps(reverse)) == safe_json_structure(reverse) == {"ab": 1}


@pytest.mark.parametrize(
    "bad_float",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "pos-inf", "neg-inf"],
)
def test_safe_dumps_non_finite_floats_root_and_nested(bad_float: float) -> None:
    assert safe_dumps(bad_float, non_finite_as_null=True) == "null"
    assert json.loads(safe_dumps({"x": [bad_float, 1.5]}, non_finite_as_null=True)) == {"x": [None, 1.5]}
    raw_nested: Final = safe_dumps({"x": bad_float}, non_finite_as_null=False)
    assert raw_nested in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}')


def test_safe_dumps_preserves_negative_zero() -> None:
    assert safe_dumps(-0.0) == "-0.0"
    assert safe_dumps({"z": -0.0}, non_finite_as_null=True) == '{"z": -0.0}'


def test_safe_dumps_subclasses_enums_and_namedtuple_match_structure_serializer() -> None:
    class _StrSub(str):
        pass

    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    class _DictSub(dict):
        pass

    class _ListSub(list):
        pass

    class _Role(StrEnum):
        USER = "user"
        BAD = "bad\x00role"

    class _Code(IntEnum):
        OK = 200

    class _Point(NamedTuple):
        x: int
        label: str

    sub_dict = _DictSub({"ok": _IntSub(7), 99: "dropped", _StrSub("k\x00"): _FloatSub(float("nan"))})
    sub_list = _ListSub([_StrSub("hi\x00"), _IntSub(3)])
    payload: Final = {
        "d": sub_dict,
        "l": sub_list,
        "role": _Role.USER,
        "bad_role": _Role.BAD,
        _Role.USER: _Code.OK,
        "point": _Point(3, "p\x00t"),
    }

    dumped: Final = safe_dumps(payload, non_finite_as_null=True)
    assert json.loads(dumped) == {
        "d": {"ok": 7, "k": None},
        "l": ["hi", 3],
        "role": "user",
        "bad_role": "badrole",
        "user": 200,
        "point": [3, "pt"],
    }
    assert json.loads(safe_dumps(_Point(1, "a\x00b"))) == [1, "ab"]
    assert safe_json_structure({"i": _IntSub(500)}, integer_limit=100) == {"i": 100}


def test_safe_dumps_depth_limits_empty_literals_and_value_transform() -> None:
    calls: list[tuple[str | None, str]] = []

    def _upper(key: str | None, value: str) -> str:
        calls.append((key, value))
        return value.upper()

    assert safe_dumps({}) == "{}"
    assert safe_dumps([]) == "[]"
    assert safe_dumps(()) == "[]"
    assert safe_dumps({}, value_transform=_upper) == "{}"
    assert safe_dumps([], value_transform=_upper) == "[]"
    assert safe_dumps((), value_transform=_upper) == "[]"
    assert calls == []
    assert safe_dumps({"k": "v"}, value_transform=_upper) == '{"k": "V"}'
    assert calls == [("k", "v")]

    for empty, expected in (({}, "{}"), ([], "[]"), ((), "[]")):
        assert safe_dumps(empty, max_depth=0) == expected
        assert safe_dumps(empty, max_depth=-1) == '"MaxDepthExceeded"'

    assert safe_dumps((1,), max_depth=0) == '["MaxDepthExceeded"]'
    assert safe_dumps((1,), max_depth=-1) == '"MaxDepthExceeded"'
    assert json.loads(safe_dumps({"a": 1}, max_depth=0)) == {"a": "MaxDepthExceeded"}
    assert json.loads(safe_dumps({"a": []}, max_depth=1)) == {"a": []}
    assert json.loads(safe_dumps({"a": [1]}, max_depth=1)) == {"a": ["MaxDepthExceeded"]}
    assert json.loads(safe_dumps({"a": {}}, max_depth=1)) == {"a": {}}
    assert json.loads(safe_dumps({"a": {"b": 1}}, max_depth=1)) == {"a": {"b": "MaxDepthExceeded"}}


def test_safe_dumps_handles_depth_500_without_recursion_error() -> None:
    deep_list: object = "leaf"
    deep_dict: object = "leaf"
    for _ in range(500):
        deep_list = [deep_list]
        deep_dict = {"n": deep_dict}

    parsed_list: object = json.loads(safe_dumps(deep_list, max_depth=510))
    parsed_dict: object = json.loads(safe_dumps(deep_dict, max_depth=510))
    for _ in range(500):
        assert isinstance(parsed_list, list)
        parsed_list = parsed_list[0]
        assert isinstance(parsed_dict, dict)
        parsed_dict = parsed_dict["n"]
    assert parsed_list == "leaf"
    assert parsed_dict == "leaf"


def test_escape_surrogates_ascii_fast_path_subclass_and_non_finite_surrogates() -> None:
    class _StrSub(str):
        pass

    plain_ascii: Final = '{"hello": "world", "n": 42}'
    assert escape_surrogates(plain_ascii) is plain_ascii

    sub_out: Final = escape_surrogates(_StrSub('{"a": 1}'))
    assert sub_out == '{"a": 1}'
    assert type(sub_out) is str

    assert safe_dumps({"a": "plain"}, ensure_ascii=False) == '{"a": "plain"}'
    lone: Final = safe_dumps({"a": "\ud800"}, ensure_ascii=False)
    assert lone == '{"a": "\\ud800"}'
    assert lone.encode("utf-8").decode("utf-8") == lone

    non_finite_with_surrogate: Final = safe_dumps(
        {"val": float("nan"), "text": "\u6771\u4eac \ud83d \u6674\u308c"},
        non_finite_as_null=False,
        ensure_ascii=False,
    )
    assert non_finite_with_surrogate == '{"val": NaN, "text": "\u6771\u4eac \\ud83d \u6674\u308c"}'
    assert non_finite_with_surrogate.encode("utf-8").decode("utf-8") == non_finite_with_surrogate
