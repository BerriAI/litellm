import functools
import json
import re
import sys
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import Mock, patch

import pytest

from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    schema_grammar_branch_count,
    schema_has_open_object,
    schema_has_unresolvable_ref,
    schema_property_count,
)

_ARTIFACT_FIELD_PATTERN: Final = r'^(?!__.*__$)[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}"\\./[\]]{1,200}$'
_ARTIFACT_DATA_ID_PATTERN: Final = r"^(?!\.\.?(?:\/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"


class TestFlattenTopLevelSchemaCombinators:
    def _customer_anyof_schema(self):
        return {
            "type": "object",
            "anyOf": [
                {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            ],
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        }

    def test_merges_anyof_branches_into_object_schema(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        result = flatten_top_level_schema_combinators(self._customer_anyof_schema())

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["properties"]["enabled"] == {"type": "boolean"}
        assert result["required"] == ["id"]

    def test_typeless_anyof_of_object_branches_gets_intersected_required(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [
                {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            ]
        }

        result = flatten_top_level_schema_combinators(schema)

        assert result["type"] == "object"
        assert "anyOf" not in result
        assert result["required"] == ["id"]

    def test_allof_required_is_the_union_of_branches(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "allOf": [
                {"properties": {"id": {"type": "string"}}, "required": ["id"]},
                {"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]},
            ],
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "allOf" not in result
        assert result["required"] == ["enabled", "id"]
        assert set(result["properties"]) == {"id", "enabled"}

    def test_top_level_schema_wins_property_collisions(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [
                {"properties": {"id": {"type": "integer"}}},
                {"properties": {"id": {"type": "number"}}},
            ],
            "properties": {"id": {"type": "string"}},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert result["properties"]["id"] == {"type": "string"}

    def test_drops_openai_rejected_scalar_keys_on_object_schema(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "enum": [{"id": "a"}],
            "const": {"id": "a"},
            "not": {"required": ["other"]},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "enum" not in result
        assert "const" not in result
        assert "not" not in result
        assert result["properties"] == {"id": {"type": "string"}}

    def test_resolves_local_ref_branches_from_defs(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [{"$ref": "#/$defs/Enable"}, {"$ref": "#/$defs/Schedule"}],
            "$defs": {
                "Enable": {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                "Schedule": {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            },
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["required"] == ["id"]
        assert "$defs" in result

    def test_flattens_nested_combinator_branch_from_definitions(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "oneOf": [
                {"$ref": "#/definitions/Toggle"},
                {"allOf": [{"properties": {"schedule": {"type": "string"}}, "required": ["schedule"]}]},
            ],
            "definitions": {"Toggle": {"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "oneOf" not in result
        assert set(result["properties"]) == {"enabled", "schedule"}
        assert "required" not in result

    def test_unresolvable_ref_branch_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [{"$ref": "https://example.com/schemas/automation.json"}],
            "properties": {"id": {"type": "string"}},
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_self_referencing_ref_branch_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [{"$ref": "#/$defs/Node"}],
            "$defs": {"Node": {"type": "object", "anyOf": [{"$ref": "#/$defs/Node"}]}},
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    @pytest.mark.parametrize("boolean_branch", [True, False])
    def test_boolean_branch_leaves_schema_untouched(self, boolean_branch):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [boolean_branch, {"properties": {"id": {"type": "string"}}, "required": ["id"]}],
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_root_required_is_combined_with_branch_required(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        allof_schema = {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
            "allOf": [{"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}],
        }
        anyof_schema = {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
            "anyOf": [
                {"properties": {"name": {"type": "string"}, "a": {"type": "string"}}, "required": ["name", "a"]},
                {"properties": {"name": {"type": "string"}, "b": {"type": "string"}}, "required": ["name", "b"]},
            ],
        }

        assert flatten_top_level_schema_combinators(allof_schema)["required"] == ["enabled", "id"]
        assert flatten_top_level_schema_combinators(anyof_schema)["required"] == ["id", "name"]

    def test_repeated_refs_are_expanded_once(self):
        import time

        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        fan_out, chain_length = 8, 8
        schema = {
            "type": "object",
            "anyOf": [{"$ref": "#/$defs/Level0"}],
            "$defs": {
                **{
                    f"Level{level}": {"anyOf": [{"$ref": f"#/$defs/Level{level + 1}"}] * fan_out}
                    for level in range(chain_length)
                },
                f"Level{chain_length}": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }

        started = time.perf_counter()
        result = flatten_top_level_schema_combinators(schema)

        assert time.perf_counter() - started < 5
        assert "anyOf" not in result
        assert result["properties"] == {"id": {"type": "string"}}

    def test_nesting_past_the_depth_cap_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        def nested(levels):
            leaf = {"type": "object", "properties": {"id": {"type": "string"}}}
            return functools.reduce(lambda inner, _: {"type": "object", "anyOf": [inner]}, range(levels), leaf)

        shallow, deep = nested(20), nested(40)

        assert "anyOf" not in flatten_top_level_schema_combinators(shallow)
        assert flatten_top_level_schema_combinators(deep) is deep

    @pytest.mark.parametrize(
        "branches",
        [
            [{"required": ["enabled"]}, {"required": ["schedule"]}],
            [{"type": "object", "required": ["enabled"]}, {"type": "object", "required": ["schedule"]}],
        ],
    )
    def test_typeless_root_with_properties_flattens_branches_without_properties(self, branches):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}, "schedule": {"type": "string"}},
            "required": ["id"],
            "anyOf": branches,
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["required"] == ["id"]

    def test_typeless_root_flattens_typed_object_branches_without_properties(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [
                {"type": "object", "properties": {"id": {"type": "string"}}},
                {"type": "object", "required": ["id"]},
            ]
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert result["properties"] == {"id": {"type": "string"}}
        assert "required" not in result

    def test_non_object_union_passes_through_unchanged(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {"anyOf": [{"type": "string"}, {"type": "number"}]}

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_schema_without_rejected_keys_is_returned_as_is(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {"type": "object", "properties": {"nested": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_input_schema_is_never_mutated(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = self._customer_anyof_schema()
        snapshot = json.loads(json.dumps(schema))

        flatten_top_level_schema_combinators(schema)

        assert schema == snapshot


class TestToolWithSanitizedParameters:
    def _anyof_tool(self):
        return {
            "type": "function",
            "function": {
                "name": "automation_update",
                "description": "Update an automation",
                "parameters": {
                    "type": "object",
                    "anyOf": [
                        {
                            "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                            "required": ["id", "enabled"],
                        },
                        {
                            "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                            "required": ["id", "schedule"],
                        },
                    ],
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        }

    def test_flattens_anyof_parameters_into_new_tool(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = self._anyof_tool()
        result = tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns)

        assert result is not tool
        parameters = result["function"]["parameters"]
        assert "anyOf" not in parameters
        assert parameters["type"] == "object"
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}
        assert parameters["required"] == ["id"]
        assert result["function"]["name"] == "automation_update"
        assert tool == self._anyof_tool()

    def test_clean_parameters_return_the_same_tool_object(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            },
        }

        assert tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns) is tool

    def test_pattern_only_sanitizer_drops_the_regex_and_keeps_the_union(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = self._anyof_tool()
        tool["function"]["parameters"]["properties"]["id"]["pattern"] = _ARTIFACT_FIELD_PATTERN

        result = tool_with_sanitized_parameters(tool, drop_non_python_regex_patterns)

        parameters = result["function"]["parameters"]
        assert parameters["properties"]["id"] == {"type": "string"}
        assert parameters["anyOf"] == self._anyof_tool()["function"]["parameters"]["anyOf"]
        assert tool["function"]["parameters"]["properties"]["id"]["pattern"] == _ARTIFACT_FIELD_PATTERN

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "function"},
            {"type": "function", "function": "not-a-dict"},
            {"type": "function", "function": {"name": "no_params"}},
            {"type": "function", "function": {"name": "bad_params", "parameters": "not-a-dict"}},
        ],
    )
    def test_non_dict_function_or_parameters_return_the_same_tool_object(self, tool):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        assert tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns) is tool

    def test_sanitizes_the_input_schema_of_an_anthropic_tool(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {
            "name": "ArtifactData",
            "description": "Read a shared database",
            "input_schema": {
                "type": "object",
                "properties": {"doc_id": {"type": "string", "pattern": _ARTIFACT_DATA_ID_PATTERN}},
            },
        }

        result = tool_with_sanitized_parameters(tool, drop_lookaround_regex_patterns)

        assert result == {
            "name": "ArtifactData",
            "description": "Read a shared database",
            "input_schema": {"type": "object", "properties": {"doc_id": {"type": "string"}}},
        }
        assert tool["input_schema"]["properties"]["doc_id"]["pattern"] == _ARTIFACT_DATA_ID_PATTERN

    def test_returns_the_same_anthropic_tool_when_its_schema_has_nothing_to_drop(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}

        assert tool_with_sanitized_parameters(tool, drop_lookaround_regex_patterns) is tool


def _regex_schema(pattern):
    return {
        "type": "object",
        "properties": {
            "field": {"type": "string", "pattern": pattern},
            "writes": {
                "type": "array",
                "items": {"properties": {"doc_id": {"type": "string", "pattern": pattern}}},
            },
            "query": {"anyOf": [{"type": "string", "pattern": pattern}, {"type": "null"}]},
            "pair": {"type": "array", "prefixItems": [{"type": "string", "pattern": pattern}]},
            "extra": {"type": "object", "additionalProperties": {"type": "string", "pattern": pattern}},
            "tagged": {
                "type": "object",
                "patternProperties": {pattern: {"type": "string"}, "^x_": {"type": "integer"}},
            },
        },
        "$defs": {"segment": {"type": "string", "pattern": pattern}},
        "required": ["field"],
    }


class TestDropNonPythonRegexPatterns:
    """Claude Code's Artifact tool declares ECMA-262 ``\\p{..}`` escapes that OpenAI's
    validator, which compiles ``pattern`` values and ``patternProperties`` keys with
    Python ``re``, refuses as "not a 'regex'"."""

    def test_drops_every_regex_python_re_rejects_from_every_schema_position(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        schema = _regex_schema(_ARTIFACT_FIELD_PATTERN)

        result = drop_non_python_regex_patterns(schema)

        assert '"pattern"' not in json.dumps(result)
        properties = result["properties"]
        assert properties["field"] == {"type": "string"}
        assert properties["writes"]["items"]["properties"]["doc_id"] == {"type": "string"}
        assert properties["query"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert properties["pair"]["prefixItems"] == [{"type": "string"}]
        assert properties["extra"]["additionalProperties"] == {"type": "string"}
        assert properties["tagged"]["patternProperties"] == {"^x_": {"type": "integer"}}
        assert result["$defs"]["segment"] == {"type": "string"}
        assert result["required"] == ["field"]
        assert schema == _regex_schema(_ARTIFACT_FIELD_PATTERN)

    def test_keeps_regexes_python_re_compiles_and_returns_the_same_object(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        schema = _regex_schema(r'^(?!__.*__$)[^"\\./[\]]{1,200}$')

        assert drop_non_python_regex_patterns(schema) is schema

    def test_pattern_keys_inside_data_positions_are_not_regexes(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "template": {"type": "object", "default": {"pattern": _ARTIFACT_FIELD_PATTERN}},
                "samples": {"type": "array", "examples": [{"pattern": _ARTIFACT_FIELD_PATTERN}]},
                "fixed": {"const": {"pattern": _ARTIFACT_FIELD_PATTERN}},
                "vendor": {"type": "string", "x-litellm": {"pattern": _ARTIFACT_FIELD_PATTERN}},
            },
            "required": ["pattern"],
        }

        assert drop_non_python_regex_patterns(schema) is schema

    def test_regex_recursion_error_is_dropped_not_raised(self) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        schema: Final = {
            "type": "object",
            "properties": {"deep": {"type": "string", "pattern": "(a)"}},
        }
        regex: Final = SimpleNamespace(
            compile=Mock(side_effect=RecursionError("maximum recursion depth exceeded")),
            error=re.error,
        )

        with patch("litellm.litellm_core_utils.prompt_templates.json_schema_utils.re", regex):
            result: Final = drop_non_python_regex_patterns(schema)

        assert result == {"type": "object", "properties": {"deep": {"type": "string"}}}
        assert schema == {"type": "object", "properties": {"deep": {"type": "string", "pattern": "(a)"}}}

    def test_walks_schemas_deeper_than_the_interpreter_recursion_limit(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        depth = sys.getrecursionlimit()
        leaf = {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}
        schema = functools.reduce(
            lambda inner, _: {"type": "object", "properties": {"child": inner}}, range(depth), leaf
        )

        result = drop_non_python_regex_patterns(schema)

        assert functools.reduce(lambda node, _: node["properties"]["child"], range(depth), result) == {"type": "string"}
        assert functools.reduce(lambda node, _: node["properties"]["child"], range(depth), schema) is leaf

    def test_leaves_levels_past_the_json_nesting_limit_alone(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_non_python_regex_patterns,
        )

        leaf = {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}
        schema = functools.reduce(
            lambda inner, _: {"type": "object", "properties": {"child": inner}}, range(1100), leaf
        )

        assert drop_non_python_regex_patterns(schema) is schema


class TestDropLookaroundRegexPatterns:
    """Kimi K3 and Grok 4.6/4.7 on Bedrock Converse reject every tool schema regex that
    uses a lookaround assertion, Claude Code's ``ArtifactData`` ``pattern`` included."""

    @pytest.mark.parametrize(
        "pattern",
        [r"^(?!x).*$", r"^(?=.*a).*$", r"^.*(?<!x)$", r"^.*(?<=a)$", _ARTIFACT_DATA_ID_PATTERN],
        ids=["negative-lookahead", "positive-lookahead", "negative-lookbehind", "positive-lookbehind", "ArtifactData"],
    )
    def test_drops_every_lookaround_regex_from_every_schema_position(self, pattern):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = _regex_schema(pattern)

        result = drop_lookaround_regex_patterns(schema)

        assert '"pattern"' not in json.dumps(result)
        properties = result["properties"]
        assert properties["field"] == {"type": "string"}
        assert properties["writes"]["items"]["properties"]["doc_id"] == {"type": "string"}
        assert properties["query"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert properties["pair"]["prefixItems"] == [{"type": "string"}]
        assert properties["extra"]["additionalProperties"] == {"type": "string"}
        assert properties["tagged"]["patternProperties"] == {"^x_": {"type": "integer"}}
        assert result["$defs"]["segment"] == {"type": "string"}
        assert result["required"] == ["field"]
        assert schema == _regex_schema(pattern)

    @pytest.mark.parametrize(
        "pattern",
        [r"^[A-Za-z0-9_\-.~:@+]{1,200}$", r"^(?:a|b)+$", r"^(?P<name>\w+)$", r"^(?i)abc$", r"^[^\p{Cc}\p{Cf}]{1,200}$"],
        ids=["plain", "non-capturing-group", "named-group", "inline-flag", "non-python-without-lookaround"],
    )
    def test_keeps_regexes_without_lookaround_and_returns_the_same_object(self, pattern):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = _regex_schema(pattern)

        assert drop_lookaround_regex_patterns(schema) is schema

    def test_lookaround_inside_data_positions_is_not_a_regex(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "template": {"type": "object", "default": {"pattern": _ARTIFACT_DATA_ID_PATTERN}},
                "hint": {"type": "string", "description": "ids match " + _ARTIFACT_DATA_ID_PATTERN},
            },
            "required": ["pattern"],
        }

        assert drop_lookaround_regex_patterns(schema) is schema


@pytest.mark.parametrize(
    ("dropper", "patterns"),
    [
        ("drop_non_python_regex_patterns", (_ARTIFACT_FIELD_PATTERN, r"^\p{L}+$")),
        ("drop_lookaround_regex_patterns", (_ARTIFACT_DATA_ID_PATTERN, r"^(?=.*[a-z])\w+$")),
    ],
    ids=["non-python", "lookaround"],
)
class TestDroppedPatternPropertiesKeepTheirNamesAllowed:
    """Dropping a ``patternProperties`` key from an object closed by ``additionalProperties:
    false`` must not ban the names that key allowed: its value schema takes over as the
    object's ``additionalProperties``."""

    @staticmethod
    def _drop(dropper):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
            drop_lookaround_regex_patterns,
            drop_non_python_regex_patterns,
        )

        return {
            "drop_non_python_regex_patterns": drop_non_python_regex_patterns,
            "drop_lookaround_regex_patterns": drop_lookaround_regex_patterns,
        }[dropper]

    def test_closed_object_takes_the_dropped_value_schema(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {patterns[0]: {"type": "string", "pattern": patterns[0]}},
            "additionalProperties": False,
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {},
            "additionalProperties": {"type": "string"},
        }

    def test_closed_object_losing_two_entries_accepts_either_value_schema(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {
                patterns[0]: {"type": "string"},
                patterns[1]: {"type": "integer"},
                "^x_": {"type": "boolean"},
            },
            "additionalProperties": False,
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {"^x_": {"type": "boolean"}},
            "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        }

    def test_object_with_its_own_additional_properties_schema_keeps_it(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {patterns[0]: {"type": "string"}},
            "additionalProperties": {"type": "integer"},
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {},
            "additionalProperties": {"type": "integer"},
        }


@pytest.mark.parametrize(
    ("schema", "is_open"),
    [
        ({"type": "object", "properties": {"a": {"type": "string"}}}, False),
        ({"type": "object", "properties": {}}, False),
        ({"type": "object", "additionalProperties": False}, False),
        ({"type": "string"}, False),
        ({"type": "object"}, True),
        ({"type": ["object", "null"]}, True),
        ({"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True}, True),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, True),
        ({"type": "object", "properties": {}, "patternProperties": {"^x": {"type": "string"}}}, True),
        ({"type": "object", "properties": {"inner": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}, True),
        ({"type": "array", "items": {"type": "object", "additionalProperties": {"type": "string"}}}, True),
    ],
)
def test_schema_has_open_object_flags_any_node_that_accepts_unlisted_keys(schema, is_open):
    assert schema_has_open_object(schema) is is_open


def _object_with(properties: Mapping[str, object], **defs: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "object", "properties": properties, **defs}


@pytest.mark.parametrize(
    ("schema", "unresolvable"),
    [
        (_object_with({"a": {"type": "string"}}), False),
        (
            _object_with(
                {"a": {"$ref": "#/$defs/A"}, "b": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "string"}}}
            ),
            False,
        ),
        (
            _object_with(
                {"a": {"$ref": "#/definitions/A"}},
                definitions={"A": {"$ref": "#/definitions/B"}, "B": {"type": "integer"}},
            ),
            False,
        ),
        (
            _object_with(
                {"a": {"$ref": "/$defs/A"}},
                **{"$defs": {"A": {"items": {"$ref": "/$defs/B"}}, "B": {"type": "string"}}},
            ),
            False,
        ),
        (_object_with({"a": {"$ref": "#/$defs/Missing"}}, **{"$defs": {"A": {"type": "string"}}}), True),
        (_object_with({"a": {"$ref": "other.json#/A"}}), True),
        (_object_with({"parent": {"$ref": "#"}}), True),
        (
            _object_with(
                {"a": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}}}
            ),
            True,
        ),
        (
            _object_with(
                {"a": {"$ref": "/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "/$defs/A"}}}}
            ),
            True,
        ),
        (
            _object_with(
                {"a": {"$ref": "#/$defs/A"}},
                **{
                    "$defs": {
                        "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
                        "B": {"properties": {"a": {"$ref": "#/$defs/A"}}},
                    }
                },
            ),
            True,
        ),
    ],
    ids=[
        "no-refs",
        "shared-def",
        "chained-definitions",
        "root-path-defs",
        "missing-def",
        "external",
        "root",
        "self-cycle",
        "root-path-self-cycle",
        "mutual-cycle",
    ],
)
def test_schema_has_unresolvable_ref_flags_refs_that_cannot_be_inlined(schema, unresolvable):
    assert schema_has_unresolvable_ref(schema) is unresolvable


@pytest.mark.parametrize(
    ("schema", "properties", "branches"),
    [
        (
            _object_with({"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}, required=["a"]),
            3,
            8,
        ),
        (
            _object_with(
                {"x": {"$ref": "#/$defs/Pair"}, "y": {"$ref": "#/$defs/Pair"}},
                required=["x", "y"],
                **{"$defs": {"Pair": _object_with({"l": {"type": "string"}, "r": {"type": "string"}}, required=["l"])}},
            ),
            4,
            7,
        ),
        (_object_with({"inner": _object_with({"z": {"type": "string"}})}, required=["inner"]), 2, 4),
    ],
    ids=["flat", "shared-def-counted-once", "nested"],
)
def test_schema_size_counts_every_written_object_once(schema, properties, branches):
    assert schema_property_count(schema) == properties
    assert schema_grammar_branch_count(schema) == branches


_DROPPED_KEYWORDS: Final = frozenset({"propertyNames", "uniqueItems", "if", "then"})


def _keyword_schema():
    return {
        "type": "object",
        "properties": {
            "answers": {
                "type": "object",
                "propertyNames": {"type": "string"},
                "additionalProperties": {"type": "string"},
            },
            "tags": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "object", "propertyNames": {"maxLength": 3}},
            },
            "choice": {"anyOf": [{"type": "array", "uniqueItems": False}, {"type": "null"}]},
            "uniqueItems": {"type": "boolean", "default": {"uniqueItems": True}},
            "if": {"type": "string", "examples": [{"propertyNames": "data"}]},
        },
        "if": {"properties": {"tags": {"const": []}}},
        "then": {"required": ["answers"]},
        "$defs": {"propertyNames": {"type": "object", "propertyNames": {"pattern": "^a"}}},
        "patternProperties": {"(?<!x)y": {"type": "array", "uniqueItems": True}},
        "required": ["answers"],
    }


class TestDropSchemaKeywords:
    def test_drops_the_keywords_from_every_schema_position_and_keeps_names_and_data(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        schema = _keyword_schema()

        result = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {
                "answers": {"type": "object", "additionalProperties": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "object"}},
                "choice": {"anyOf": [{"type": "array"}, {"type": "null"}]},
                "uniqueItems": {"type": "boolean", "default": {"uniqueItems": True}},
                "if": {"type": "string", "examples": [{"propertyNames": "data"}]},
            },
            "$defs": {"propertyNames": {"type": "object"}},
            "patternProperties": {"(?<!x)y": {"type": "array"}},
            "required": ["answers"],
        }
        assert schema == _keyword_schema()

    def test_keeps_a_not_subschema_as_sent_while_dropping_the_keywords_around_it(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        tags_not: Final = {"uniqueItems": True, "items": {"type": "object", "propertyNames": {"maxLength": 3}}}
        root_not: Final = {"if": {"type": "object"}, "then": {"required": ["tags"]}}
        schema = {
            "type": "object",
            "properties": {"tags": {"type": "array", "uniqueItems": True, "not": tags_not}},
            "not": root_not,
        }

        result = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {"tags": {"type": "array", "not": tags_not}},
            "not": root_not,
        }
        assert tags_not == {"uniqueItems": True, "items": {"type": "object", "propertyNames": {"maxLength": 3}}}

    def test_drops_every_not_holding_a_reference_once_a_keyword_is_dropped(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        plain_not: Final = {"maxItems": 0}
        definitions: Final = {"a/b": {"type": "array", "items": {"$ref": "#/components/schemas/Unique"}}}
        schema: Final = {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "uniqueItems": True, "not": {"$ref": "#/components/schemas/Unique"}},
                "labels": {"type": "array", "not": {"anyOf": [{"maxItems": 1}, {"$ref": "#/$defs/a~1b"}]}},
                "names": {"type": "array", "not": {"$ref": "#/properties/tags"}},
                "anchored": {"type": "array", "not": {"$dynamicRef": "#items"}},
                "recursive": {"type": "array", "not": {"$recursiveRef": "#"}},
                "nested": {"type": "array", "not": {"not": {"not": {"$ref": "#/components/schemas/Unique"}}}},
                "owners": {"type": "object", "not": {"dependencies": {"id": {"$ref": "#/components/schemas/Unique"}}}},
                "plain": {"type": "array", "not": plain_not},
            },
            "$defs": definitions,
            "components": {"schemas": {"Unique": {"type": "array", "uniqueItems": True}}},
        }

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {
                "tags": {"type": "array"},
                "labels": {"type": "array"},
                "names": {"type": "array"},
                "anchored": {"type": "array"},
                "recursive": {"type": "array"},
                "nested": {"type": "array"},
                "owners": {"type": "object"},
                "plain": {"type": "array", "not": plain_not},
            },
            "$defs": definitions,
            "components": {"schemas": {"Unique": {"type": "array"}}},
        }

    def test_keeps_a_not_as_sent_when_its_schema_object_is_also_used_elsewhere(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        shared: Final = {"type": "array", "uniqueItems": True}
        schema: Final = {"type": "object", "properties": {"tags": shared, "labels": {"not": shared}}}

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {"type": "object", "properties": {"tags": {"type": "array"}, "labels": {"not": shared}}}
        assert shared == {"type": "array", "uniqueItems": True}

    def test_keeps_a_not_holding_a_reference_when_no_keyword_is_dropped(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        schema: Final = {
            "type": "object",
            "properties": {"tags": {"type": "array", "not": {"$ref": "#/$defs/Short"}}},
            "$defs": {"Short": {"maxItems": 0}},
        }

        assert drop_schema_keywords(schema, _DROPPED_KEYWORDS) is schema

    def test_drops_the_keywords_from_the_component_schemas_a_ref_reaches(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        parameters: Final = {"p": {"name": "p", "schema": {"type": "array", "uniqueItems": True}}}
        schema: Final = {
            "type": "object",
            "properties": {"v": {"$ref": "#/components/schemas/T"}},
            "components": {
                "schemas": {
                    "T": {"type": "array", "uniqueItems": True, "items": {"type": "object", "propertyNames": {}}},
                    "Anything": True,
                },
                "parameters": parameters,
            },
        }

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {"v": {"$ref": "#/components/schemas/T"}},
            "components": {
                "schemas": {"T": {"type": "array", "items": {"type": "object"}}, "Anything": True},
                "parameters": parameters,
            },
        }
        assert schema["components"]["schemas"]["T"]["uniqueItems"] is True

    def test_returns_the_same_object_when_no_keyword_is_in_a_schema_position(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        schema = {
            "type": "object",
            "properties": {"uniqueItems": {"type": "array", "items": {"type": "string"}}},
            "$defs": {"if": {"type": "string", "default": "propertyNames"}},
            "components": {"schemas": {"uniqueItems": {"type": "string"}}, "parameters": {"if": {"name": "if"}}},
        }

        assert drop_schema_keywords(schema, _DROPPED_KEYWORDS) is schema


class TestWithSanitizedSchemaAt:
    @staticmethod
    def _drop(schema):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import drop_schema_keywords

        return drop_schema_keywords(schema, _DROPPED_KEYWORDS)

    def test_sanitizes_the_schema_under_the_path_and_keeps_its_siblings(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import with_sanitized_schema_at

        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": _keyword_schema()},
        }

        result = with_sanitized_schema_at(response_format, ("json_schema", "schema"), self._drop)

        assert result == {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": self._drop(_keyword_schema())},
        }
        assert response_format["json_schema"]["schema"] == _keyword_schema()

    @pytest.mark.parametrize(
        "container",
        [
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": "not-a-mapping"},
            {"type": "json_schema", "json_schema": {"name": "reply", "schema": None}},
            {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object"}}},
        ],
        ids=["no-json-schema", "json-schema-not-a-mapping", "schema-not-a-mapping", "nothing-to-drop"],
    )
    def test_returns_the_same_container_when_nothing_under_the_path_changes(self, container):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import with_sanitized_schema_at

        assert with_sanitized_schema_at(container, ("json_schema", "schema"), self._drop) is container


_CAPPED_KEYWORDS: Final = frozenset({"maxItems", "maxLength"})


def _tagged(tag: dict[str, object], **properties: object) -> dict[str, object]:
    return {"type": "object", "properties": {"kind": tag, **properties}, "required": ["kind"]}


def _discriminated(*branches: object) -> dict[str, object]:
    return {"discriminator": {"propertyName": "kind"}, "oneOf": list(branches)}


def _bounded_schema(bound: float) -> dict[str, object]:
    text: Final = {"type": "string", "minLength": 1, "maxLength": bound}
    return {
        "type": "object",
        "properties": {
            "text": text,
            "tags": {"type": "array", "items": text, "maxItems": bound},
            "note": {"anyOf": [text, {"type": "null"}]},
            "maxLength": {"type": "integer", "default": {"maxLength": 20_000}, "examples": [{"maxItems": 20_000}]},
            "short": {"type": "string", "maxLength": 200},
        },
        "additionalProperties": text,
        "$defs": {"maxItems": text},
        "components": {"schemas": {"Shared": text}},
    }


class TestCapSchemaKeywords:
    @pytest.mark.parametrize("bound", [10_001, 20_000, 20_000.0])
    def test_lowers_the_keywords_in_every_schema_position_and_keeps_names_and_data(self, bound: float) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        schema: Final = _bounded_schema(bound)

        assert cap_schema_keywords(schema, _CAPPED_KEYWORDS, 10_000) == _bounded_schema(10_000)
        assert schema == _bounded_schema(bound)

    @pytest.mark.parametrize(
        "around",
        [
            lambda body: body,
            lambda body: {"type": "object", "properties": {"text": body}},
            lambda body: {"type": "array", "items": body},
            lambda body: {"anyOf": [{"type": "null"}, body]},
            lambda body: {"$defs": {"Text": body}, "$ref": "#/$defs/Text"},
            lambda body: {"components": {"schemas": {"Text": body}}},
        ],
    )
    def test_lowers_the_only_limit_above_the_maximum_wherever_it_is(
        self, around: Callable[[Mapping[str, object]], Mapping[str, object]]
    ) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        lowered: Final = cap_schema_keywords(around({"type": "string", "maxLength": 10_001}), _CAPPED_KEYWORDS, 10_000)

        assert lowered == around({"type": "string", "maxLength": 10_000})

    def test_returns_the_same_object_when_nothing_is_above_the_maximum(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        schema: Final = _bounded_schema(10_000)

        assert cap_schema_keywords(schema, _CAPPED_KEYWORDS, 10_000) is schema

    @pytest.mark.parametrize(
        ("definitions", "ref"),
        [
            (lambda body: {"$defs": {"Long": body}}, "#/$defs/Long"),
            (lambda body: {"definitions": {"Long": body}}, "#/definitions/Long"),
            (lambda body: {"components": {"schemas": {"Long": body}}}, "#/components/schemas/Long"),
        ],
    )
    def test_keeps_a_schema_as_sent_when_a_not_references_what_would_be_lowered(
        self, definitions: Callable[[Mapping[str, object]], Mapping[str, object]], ref: str
    ) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        schema: Final = {
            "type": "object",
            "properties": {"text": {"type": "string", "not": {"$ref": ref}}},
            **definitions({"type": "string", "maxLength": 20_000}),
        }

        assert cap_schema_keywords(schema, _CAPPED_KEYWORDS, 10_000) == schema

    def test_lowers_a_schema_with_a_property_named_not_that_is_a_reference(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        def schema(bound: int) -> dict[str, object]:
            return {
                "type": "object",
                "properties": {"not": {"$ref": "#/$defs/Long"}},
                "$defs": {"Long": {"type": "string", "maxLength": bound}},
            }

        assert cap_schema_keywords(schema(20_000), _CAPPED_KEYWORDS, 10_000) == schema(10_000)

    def test_keeps_a_not_as_sent_when_its_schema_object_is_also_used_elsewhere(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        shared: Final = {"type": "string", "maxLength": 20_000}
        schema: Final = {"type": "object", "properties": {"text": shared, "other": {"not": shared}}}

        assert cap_schema_keywords(schema, _CAPPED_KEYWORDS, 10_000) == {
            "type": "object",
            "properties": {"text": {"type": "string", "maxLength": 10_000}, "other": {"not": shared}},
        }
        assert shared == {"type": "string", "maxLength": 20_000}

    @pytest.mark.parametrize(
        "union",
        [
            lambda tags: {"oneOf": [tags, {"type": "array"}]},
            lambda tags: {"oneOf": [tags, {"type": ["array", "null"]}]},
            lambda tags: {"oneOf": [tags, {"minItems": 1}]},
            lambda tags: {"oneOf": [tags, True]},
            lambda tags: {
                "oneOf": [{"type": "object", "properties": {"tags": tags}}, {"type": "object", "required": ["tags"]}]
            },
            lambda tags: _discriminated(tags, {"type": "array"}),
            lambda tags: _discriminated(_tagged({"const": "a"}, tags=tags), _tagged({"enum": ["a", "b"]})),
            lambda tags: _discriminated(_tagged({"const": "a"}, tags=tags), _tagged({"type": "string"})),
            lambda tags: {
                "oneOf": [
                    {**_tagged({"const": "a"}, tags=tags), "required": []},
                    {**_tagged({"const": "b"}), "required": []},
                ]
            },
            lambda tags: _discriminated(
                {
                    "type": "object",
                    "properties": {"kind": {"const": "many", "default": "many"}, "tags": tags},
                    "required": ["tags"],
                },
                {"type": "object", "properties": {"kind": {"const": "one", "default": "one"}}},
            ),
            lambda tags: _discriminated(_tagged({"const": 1}, tags=tags), _tagged({"const": 1.0})),
            lambda tags: _discriminated(
                {"properties": {"kind": {"const": "a"}, "tags": tags}, "required": ["kind"]},
                {"properties": {"kind": {"const": "b"}}, "required": ["kind"]},
            ),
            lambda tags: {"if": tags, "then": {"minItems": 1}},
            lambda tags: {"type": "array", "contains": tags, "maxContains": 1},
        ],
        ids=[
            "same_type",
            "shared_type",
            "untyped",
            "boolean",
            "nested",
            "discriminator_over_arrays",
            "shared_tag",
            "open_tag",
            "optional_tag_without_discriminator",
            "discriminator_tag_with_a_default",
            "equal_number_tags",
            "untyped_tagged",
            "if",
            "contains",
        ],
    )
    def test_keeps_a_limit_as_sent_where_lowering_it_would_allow_what_the_caller_ruled_out(
        self, union: Callable[[Mapping[str, object]], Mapping[str, object]]
    ) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        def schema(other_bound: int) -> dict[str, object]:
            return {
                "type": "object",
                "properties": {
                    "union": union({"type": "array", "maxItems": 20_000}),
                    "other": {"type": "array", "maxItems": other_bound},
                },
            }

        assert cap_schema_keywords(schema(20_000), _CAPPED_KEYWORDS, 10_000) == schema(10_000)

    @pytest.mark.parametrize(
        "schema",
        [
            lambda bound: {"oneOf": [{"type": "array", "maxItems": bound}, {"type": "null"}]},
            lambda bound: {"oneOf": [{"type": ["array", "null"], "maxItems": bound}, {"type": "string"}]},
            lambda bound: {
                "oneOf": [{"$ref": "#/$defs/Tags"}, {"type": "null"}],
                "$defs": {"Tags": {"type": "array", "maxItems": bound}},
            },
            lambda bound: {
                **_discriminated({"$ref": "#/$defs/Many"}, {"$ref": "#/$defs/One"}, {"type": "null"}),
                "$defs": {
                    "Many": _tagged({"const": "many"}, tags={"type": "array", "maxItems": bound}),
                    "One": _tagged({"enum": ["one", "single"]}),
                },
            },
            lambda bound: {
                "oneOf": [
                    _tagged({"const": "many"}, tags={"type": "array", "maxItems": bound}),
                    _tagged({"const": "one"}),
                ]
            },
            lambda bound: {
                "oneOf": [{"$ref": "#/$defs/Tags", "type": "array", "maxItems": bound}, {"type": "null"}],
                "$defs": {"Tags": {"items": {"type": "string"}}},
            },
            lambda bound: {
                "oneOf": [
                    {
                        "$ref": "#/$defs/Many",
                        "properties": {"tags": {"type": "array", "maxItems": bound}},
                        "required": ["tags"],
                    },
                    _tagged({"const": "one"}),
                ],
                "$defs": {"Many": _tagged({"const": "many"})},
            },
            lambda bound: {
                "oneOf": [
                    _tagged({"const": 1}, tags={"type": "array", "maxItems": bound}),
                    _tagged({"const": 2}),
                    _tagged({"const": True}),
                ]
            },
        ],
        ids=[
            "nullable",
            "type_list",
            "nullable_ref",
            "tagged_refs",
            "tagged_without_discriminator",
            "type_beside_ref",
            "properties_beside_tagged_ref",
            "number_and_boolean_tags",
        ],
    )
    def test_lowers_a_one_of_whose_branches_cannot_both_match(
        self, schema: Callable[[int], Mapping[str, object]]
    ) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        assert cap_schema_keywords(schema(20_000), _CAPPED_KEYWORDS, 10_000) == schema(10_000)

    @pytest.mark.parametrize("keyword", ["if", "not", "contains"])
    def test_lowers_a_schema_whose_example_data_or_property_names_look_like_a_reference(self, keyword: str) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        def schema(bound: int) -> dict[str, object]:
            return {
                keyword: {"examples": [{"$ref": "#/$defs/Tags"}], "properties": {"$ref": {"type": "string"}}},
                "properties": {"tags": {"type": "array", "maxItems": bound}},
            }

        assert cap_schema_keywords(schema(20_000), _CAPPED_KEYWORDS, 10_000) == schema(10_000)

    def test_keeps_a_schema_as_sent_when_an_overlapping_one_of_references_what_would_be_lowered(self):
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keywords

        schema: Final = {
            "type": "object",
            "properties": {"tags": {"oneOf": [{"$ref": "#/$defs/Tags"}, {"type": "array"}]}},
            "$defs": {"Tags": {"type": "array", "maxItems": 20_000}},
        }

        assert cap_schema_keywords(schema, _CAPPED_KEYWORDS, 10_000) == schema
