import functools
import json
import re
import sys
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import Mock, patch

import pytest

from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    schema_grammar_branch_count,
    schema_has_open_object,
    schema_has_unresolvable_ref,
    schema_property_count,
    strict_response_format_update,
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
        (_object_with({"a": {"$ref": "#/$defs/A"}, "b": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "string"}}}), False),
        (_object_with({"a": {"$ref": "#/definitions/A"}}, definitions={"A": {"$ref": "#/definitions/B"}, "B": {"type": "integer"}}), False),
        (_object_with({"a": {"$ref": "/$defs/A"}}, **{"$defs": {"A": {"items": {"$ref": "/$defs/B"}}, "B": {"type": "string"}}}), False),
        (_object_with({"a": {"$ref": "#/$defs/Missing"}}, **{"$defs": {"A": {"type": "string"}}}), True),
        (_object_with({"a": {"$ref": "other.json#/A"}}), True),
        (_object_with({"parent": {"$ref": "#"}}), True),
        (_object_with({"a": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}}}), True),
        (_object_with({"a": {"$ref": "/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "/$defs/A"}}}}), True),
        (
            _object_with(
                {"a": {"$ref": "#/$defs/A"}},
                **{"$defs": {"A": {"properties": {"b": {"$ref": "#/$defs/B"}}}, "B": {"properties": {"a": {"$ref": "#/$defs/A"}}}}},
            ),
            True,
        ),
    ],
    ids=["no-refs", "shared-def", "chained-definitions", "root-path-defs", "missing-def", "external", "root", "self-cycle", "root-path-self-cycle", "mutual-cycle"],
)
def test_schema_has_unresolvable_ref_flags_refs_that_cannot_be_inlined(schema, unresolvable):
    assert schema_has_unresolvable_ref(schema) is unresolvable


@pytest.mark.parametrize(
    ("schema", "properties", "branches"),
    [
        (_object_with({"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}, required=["a"]), 3, 8),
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


_ADDRESS: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
_KIND: Final = {"type": "string", "enum": ["hq", "branch"]}
_ADDRESS_REF: Final = "#/$defs/Address"


def _strict_response_format(schema: Mapping[str, object], strict: object = True) -> dict[str, object]:
    return {"type": "json_schema", "json_schema": {"name": "company", "strict": strict, "schema": schema}}


def _company_schema(address: Mapping[str, object]) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {"name": {"type": "string"}, "address": address},
        "required": ["name", "address"],
        "$defs": {"Address": _ADDRESS, "Kind": _KIND},
    }


@pytest.mark.parametrize(
    "annotations",
    [
        {"description": "Head office"},
        {"title": "HQ"},
        {"default": {"city": "Berlin"}},
        {"examples": [{"city": "Berlin"}]},
        {"deprecated": True},
        {"$comment": "note"},
        {"description": "Head office", "title": "HQ"},
    ],
)
def test_strict_response_format_update_moves_an_annotated_nested_ref_under_any_of(
    annotations: Mapping[str, object],
) -> None:
    sent: Final = _strict_response_format(_company_schema({"$ref": _ADDRESS_REF, **annotations}))

    update: Final = strict_response_format_update({"response_format": sent})

    assert update == {
        "response_format": _strict_response_format(_company_schema({"anyOf": [{"$ref": _ADDRESS_REF}], **annotations}))
    }


def test_strict_response_format_update_reaches_refs_in_items_any_of_and_defs() -> None:
    described: Final = {"$ref": _ADDRESS_REF, "description": "An office"}
    moved: Final = {"anyOf": [{"$ref": _ADDRESS_REF}], "description": "An office"}

    def schema(node: Mapping[str, object]) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "offices": {"type": "array", "items": node},
                "main": {"anyOf": [node, {"type": "null"}]},
                "wrapped": {"$ref": "#/$defs/Wrap"},
            },
            "$defs": {"Address": _ADDRESS, "Wrap": {"type": "object", "properties": {"address": node}}},
        }

    update: Final = strict_response_format_update({"response_format": _strict_response_format(schema(described))})

    assert update == {"response_format": _strict_response_format(schema(moved))}


@pytest.mark.parametrize(
    "response_format",
    [
        pytest.param(_strict_response_format(_company_schema({"$ref": _ADDRESS_REF})), id="bare ref"),
        pytest.param(
            _strict_response_format({"$ref": _ADDRESS_REF, "description": "root", "$defs": {"Address": _ADDRESS}}),
            id="annotated root ref",
        ),
        pytest.param(
            _strict_response_format(_company_schema({"$ref": "#/$defs/Kind", "description": "d", "enum": ["hq"]})),
            id="ref next to enum",
        ),
        pytest.param(
            _strict_response_format(_company_schema({"$ref": "#/$defs/Kind", "const": "hq"})), id="ref next to const"
        ),
        pytest.param(
            _strict_response_format(_company_schema({"$ref": _ADDRESS_REF, "required": ["city"]})),
            id="ref next to required",
        ),
        pytest.param(
            _strict_response_format(_company_schema({"$ref": _ADDRESS_REF, "description": "d"}), strict=False),
            id="strict false",
        ),
        pytest.param(
            _strict_response_format(_company_schema({"$ref": _ADDRESS_REF, "description": "d"}), strict=None),
            id="strict unset",
        ),
        pytest.param({"type": "json_object"}, id="json object"),
        pytest.param(None, id="no response format"),
    ],
)
def test_strict_response_format_update_is_empty_for_what_must_stay_as_sent(response_format: object) -> None:
    assert strict_response_format_update({"response_format": response_format}) == {}


def test_strict_response_format_update_leaves_the_sent_schema_untouched() -> None:
    sent: Final = _strict_response_format(_company_schema({"$ref": _ADDRESS_REF, "description": "Head office"}))
    before: Final = json.dumps(sent, sort_keys=True)

    strict_response_format_update({"response_format": sent})

    assert json.dumps(sent, sort_keys=True) == before


def _max_length_schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "content": {"type": "string", "maxLength": 20000},
            "maxLength": {"type": "string", "maxLength": 50000},
            "bounded": {"type": "string", "maxLength": 10000},
            "items_dict": {"type": "array", "items": {"type": "string", "maxLength": 15000}},
            "items_tuple": {
                "type": "array",
                "items": [{"type": "string", "maxLength": 10001}, {"type": "string", "maxLength": 250}],
            },
            "union": {"anyOf": [{"type": "string", "maxLength": 30000.0}, {"type": "null"}]},
            "nested": {
                "type": "object",
                "additionalProperties": {"type": "string", "maxLength": 40000},
                "default": {"maxLength": 99999},
                "examples": [{"maxLength": 88888}],
                "const": {"maxLength": 77777},
            },
            "negated": {"not": {"type": "string", "maxLength": 12000}},
        },
        "$defs": {"maxLength": {"type": "string", "maxLength": 25000}},
        "definitions": {"Legacy": {"type": "string", "maxLength": 10500}},
        "patternProperties": {"^s_": {"type": "string", "maxLength": 11000}},
        "components": {
            "schemas": {"Shared": {"type": "string", "maxLength": 60000}},
            "parameters": {"p": {"schema": {"type": "string", "maxLength": 60000}}},
        },
    }


class TestCapSchemaKeywordMax:
    def test_caps_values_above_maximum_across_schema_positions_and_keeps_names_and_data(self) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keyword_max

        schema: Final = _max_length_schema()

        result: Final = cap_schema_keyword_max(schema, "maxLength", 10_000)

        assert result == {
            "type": "object",
            "properties": {
                "content": {"type": "string", "maxLength": 10_000},
                "maxLength": {"type": "string", "maxLength": 10_000},
                "bounded": {"type": "string", "maxLength": 10_000},
                "items_dict": {"type": "array", "items": {"type": "string", "maxLength": 10_000}},
                "items_tuple": {
                    "type": "array",
                    "items": [{"type": "string", "maxLength": 10_000}, {"type": "string", "maxLength": 250}],
                },
                "union": {"anyOf": [{"type": "string", "maxLength": 10_000}, {"type": "null"}]},
                "nested": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "maxLength": 10_000},
                    "default": {"maxLength": 99999},
                    "examples": [{"maxLength": 88888}],
                    "const": {"maxLength": 77777},
                },
                "negated": {"not": {"type": "string", "maxLength": 10_000}},
            },
            "$defs": {"maxLength": {"type": "string", "maxLength": 10_000}},
            "definitions": {"Legacy": {"type": "string", "maxLength": 10_000}},
            "patternProperties": {"^s_": {"type": "string", "maxLength": 10_000}},
            "components": {
                "schemas": {"Shared": {"type": "string", "maxLength": 10_000}},
                "parameters": {"p": {"schema": {"type": "string", "maxLength": 60000}}},
            },
        }
        assert schema == _max_length_schema()

    def test_returns_same_object_when_no_numeric_constraint_exceeds_maximum(self) -> None:
        from litellm.litellm_core_utils.prompt_templates.json_schema_utils import cap_schema_keyword_max

        schema: Final = {
            "type": "object",
            "properties": {
                "maxLength": {"type": "string", "maxLength": 10_000},
                "flag": {"type": "boolean", "maxLength": True},
                "data": {"type": "object", "default": {"maxLength": 99999}},
            },
            "$defs": {"maxLength": {"type": "string", "maxLength": 500}},
            "components": {"schemas": {"maxLength": {"type": "string", "maxLength": 10_000}}},
        }

        assert cap_schema_keyword_max(schema, "maxLength", 10_000) is schema
