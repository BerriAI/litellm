"""
Test Anthropic structured output with Pydantic models.

This test file verifies that Pydantic models with various constraints
are properly converted to Anthropic-compatible JSON schemas.
"""

import pytest
from pydantic import BaseModel, Field
from typing import Final, List


class TestAnthropicStructuredOutput:
    """Test Anthropic structured output schema transformations."""

    def test_max_length_on_list_field_filtered(self):
        """
        Test that max_length on List fields is filtered out for Anthropic models.

        Anthropic doesn't support 'maxItems' property for array types in their
        output_format.schema, so we need to filter it out.

        Related issue: https://github.com/BerriAI/litellm/issues/19444
        """
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        # Define a Pydantic model with max_length on a List field
        class ResponseModel(BaseModel):
            items: List[str] = Field(max_length=5, description="List of items")
            name: str = Field(description="Name field")

        config = AnthropicConfig()

        # Get the JSON schema from the Pydantic model
        json_schema = config.get_json_schema_from_pydantic_object(ResponseModel)

        # Extract the actual schema
        schema = json_schema["json_schema"]["schema"]

        # Verify that maxItems is present in the raw schema (from Pydantic)
        assert "maxItems" in schema["properties"]["items"]

        # Now apply the Anthropic output format transformation
        response_format = {
            "type": "json_schema",
            "json_schema": json_schema["json_schema"],
        }

        output_format = config.map_response_format_to_anthropic_output_format(response_format)

        # Verify that maxItems is filtered out for Anthropic
        assert output_format is not None
        assert "schema" in output_format
        transformed_schema = output_format["schema"]

        # maxItems should be removed from the items property
        assert "maxItems" not in transformed_schema["properties"]["items"]

        # But other properties should remain
        assert "type" in transformed_schema["properties"]["items"]
        assert transformed_schema["properties"]["items"]["type"] == "array"
        assert "description" in transformed_schema["properties"]["items"]

    def test_min_length_on_list_field_filtered(self):
        """
        Test that min_length on List fields is filtered out for Anthropic models.

        Anthropic likely doesn't support 'minItems' either.
        """
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        class ResponseModel(BaseModel):
            items: List[str] = Field(min_length=2, description="List of items")

        config = AnthropicConfig()
        json_schema = config.get_json_schema_from_pydantic_object(ResponseModel)

        response_format = {
            "type": "json_schema",
            "json_schema": json_schema["json_schema"],
        }

        output_format = config.map_response_format_to_anthropic_output_format(response_format)

        assert output_format is not None
        transformed_schema = output_format["schema"]

        # minItems should be removed
        assert "minItems" not in transformed_schema["properties"]["items"]

    def test_nested_array_constraints_filtered(self):
        """
        Test that array constraints are filtered at all nesting levels.
        """
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        class NestedItem(BaseModel):
            tags: List[str] = Field(max_length=3)

        class ResponseModel(BaseModel):
            items: List[NestedItem] = Field(max_length=5)

        config = AnthropicConfig()
        json_schema = config.get_json_schema_from_pydantic_object(ResponseModel)

        response_format = {
            "type": "json_schema",
            "json_schema": json_schema["json_schema"],
        }

        output_format = config.map_response_format_to_anthropic_output_format(response_format)

        assert output_format is not None
        transformed_schema = output_format["schema"]

        # Top-level maxItems should be removed
        assert "maxItems" not in transformed_schema["properties"]["items"]

        # Nested maxItems should also be removed
        if "$defs" in transformed_schema:
            nested_item_schema = transformed_schema["$defs"].get("NestedItem", {})
            if "properties" in nested_item_schema and "tags" in nested_item_schema["properties"]:
                assert "maxItems" not in nested_item_schema["properties"]["tags"]

    def test_other_constraints_preserved(self):
        """
        Test that constraints are properly handled (removed from schema, added to description).

        Per Anthropic API requirements, constraints like minLength/maxLength and
        minimum/maximum must be removed from the schema but documented in descriptions.
        """
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        class ResponseModel(BaseModel):
            name: str = Field(max_length=100, min_length=1, description="Name")
            age: int = Field(ge=0, le=150, description="Age")
            items: List[str] = Field(description="Items list")

        config = AnthropicConfig()
        json_schema = config.get_json_schema_from_pydantic_object(ResponseModel)

        response_format = {
            "type": "json_schema",
            "json_schema": json_schema["json_schema"],
        }

        output_format = config.map_response_format_to_anthropic_output_format(response_format)

        assert output_format is not None
        transformed_schema = output_format["schema"]

        # String constraints should be REMOVED from schema (Anthropic doesn't support them)
        name_schema = transformed_schema["properties"]["name"]
        assert "maxLength" not in name_schema
        assert "minLength" not in name_schema
        # But constraint info should be added to description
        assert "description" in name_schema
        assert "minimum length: 1" in name_schema["description"]
        assert "maximum length: 100" in name_schema["description"]

        # Number constraints should be REMOVED from schema (Anthropic doesn't support them)
        age_schema = transformed_schema["properties"]["age"]
        assert "minimum" not in age_schema
        assert "maximum" not in age_schema
        # But constraint info should be added to description
        assert "description" in age_schema
        assert "minimum value: 0" in age_schema["description"]
        assert "maximum value: 150" in age_schema["description"]


class TestAnthropicOutputFormatSchemaBudget:
    """The $defs inlining in map_response_format_to_anthropic_output_format is byte-bounded."""

    @staticmethod
    def _response_format(schema: dict) -> dict:
        return {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}

    def test_schema_bomb_rejected(self):
        """A compact request whose $defs expand past the byte budget raises instead of materialising."""
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        big = {"type": "string", "description": "x" * 200_000}
        schema = {
            "type": "object",
            "$defs": {"Big": big},
            "properties": {f"p{i}": {"$ref": "#/$defs/Big"} for i in range(60)},
        }

        with pytest.raises(ValueError, match="budget"):
            AnthropicConfig().map_response_format_to_anthropic_output_format(self._response_format(schema))

    def test_normal_defs_still_resolve(self):
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        schema = {
            "type": "object",
            "$defs": {"Item": {"type": "string", "description": "an item"}},
            "properties": {"a": {"$ref": "#/$defs/Item"}, "b": {"$ref": "#/$defs/Item"}},
        }

        output_format = AnthropicConfig().map_response_format_to_anthropic_output_format(self._response_format(schema))
        assert output_format is not None
        resolved = output_format["schema"]["properties"]
        assert resolved["a"]["type"] == "string"
        assert resolved["b"]["type"] == "string"
        assert "$ref" not in str(resolved)

    def test_ref_keeps_its_own_title_and_description(self):
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        address: Final = {
            "type": "object",
            "title": "Address",
            "description": "A postal address",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        schema: Final = {
            "type": "object",
            "$defs": {"Address": address},
            "properties": {
                "home": {"$ref": "#/$defs/Address", "title": "Home", "description": "Where the person lives"},
                "work": {"$ref": "#/$defs/Address", "title": "Work", "description": "Where the person works"},
            },
            "required": ["home", "work"],
        }

        output_format: Final = AnthropicConfig().map_response_format_to_anthropic_output_format(
            self._response_format(schema)
        )

        assert output_format is not None
        resolved: Final = output_format["schema"]["properties"]
        assert (resolved["home"]["title"], resolved["home"]["description"]) == ("Home", "Where the person lives")
        assert (resolved["work"]["title"], resolved["work"]["description"]) == ("Work", "Where the person works")
        assert resolved["home"]["properties"] == address["properties"]
