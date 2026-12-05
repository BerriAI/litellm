from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias, Union, cast

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger

JsonValue: TypeAlias = Union["JsonObject", "JsonArray", str, int, float, bool, None]
JsonObject: TypeAlias = dict[str, JsonValue]
JsonArray: TypeAlias = list[JsonValue]


class CustomOpenAPISpec:
    """
    Handler for customizing OpenAPI specifications with Pydantic models
    for documentation purposes without runtime validation.
    """

    CHAT_COMPLETION_PATHS = [
        "/v1/chat/completions",
        "/chat/completions",
        "/engines/{model}/chat/completions",
        "/openai/deployments/{model}/chat/completions",
    ]

    EMBEDDING_PATHS = [
        "/v1/embeddings",
        "/embeddings",
        "/engines/{model}/embeddings",
        "/openai/deployments/{model}/embeddings",
    ]

    RESPONSES_API_PATHS = ["/v1/responses", "/responses", "/openai/v1/responses"]

    @staticmethod
    def _as_object(node: JsonValue) -> JsonObject:
        return node if isinstance(node, dict) else {}

    @staticmethod
    def _as_array(node: JsonValue) -> JsonArray:
        return node if isinstance(node, list) else []

    @staticmethod
    def _components_schemas(openapi_schema: JsonObject) -> JsonObject:
        components: Final = CustomOpenAPISpec._as_object(openapi_schema.setdefault("components", {}))
        return CustomOpenAPISpec._as_object(components.setdefault("schemas", {}))

    @staticmethod
    def get_pydantic_schema(model_class: type) -> JsonObject | None:
        """
        Get JSON schema for a request or response model class, including TypedDicts.

        Args:
            model_class: Pydantic model class or TypedDict

        Returns:
            JSON schema dict or None if failed
        """
        try:
            return cast(JsonObject, TypeAdapter(model_class).json_schema())  # cast-ok: pydantic returns dict[str, Any]
        except Exception as e:
            # FastAPI 0.120+ may fail schema generation for certain types (e.g., openai.Timeout)
            # Log the error and return None to skip schema generation for this model
            verbose_proxy_logger.debug("Failed to generate schema for %s: %s", model_class, e)
            return None

    @staticmethod
    def add_schema_to_components(openapi_schema: JsonObject, schema_name: str, schema_def: JsonObject) -> None:
        """
        Add a schema definition to the OpenAPI components/schemas section.

        Args:
            openapi_schema: The OpenAPI schema dict to modify
            schema_name: Name for the schema component
            schema_def: The schema definition
        """
        # Ensure components/schemas structure exists
        _ = CustomOpenAPISpec._components_schemas(openapi_schema)

        defs: Final[Mapping[str, JsonValue]] = (
            CustomOpenAPISpec._as_object(schema_def["$defs"]) if "$defs" in schema_def else MappingProxyType({})
        )
        renames: Final = CustomOpenAPISpec._move_defs_to_components(openapi_schema, defs, schema_name)
        schemas: Final = CustomOpenAPISpec._components_schemas(openapi_schema)
        schemas[schema_name] = CustomOpenAPISpec._rewrite_defs_refs(schema_def, renames)

    @staticmethod
    def _expanded_request_field(field_name: str, field_def: JsonValue) -> JsonValue:
        expanded: Final = CustomOpenAPISpec._rewrite_defs_refs(
            CustomOpenAPISpec._expand_field_definition(CustomOpenAPISpec._as_object(field_def)),
            MappingProxyType({}),
        )
        if field_name != "messages":
            return expanded
        return {
            **CustomOpenAPISpec._as_object(expanded),
            "example": [{"role": "user", "content": "Hello, how are you?"}],
        }

    @staticmethod
    def add_request_body_to_paths(openapi_schema: JsonObject, paths: Sequence[str], schema_ref: str) -> None:
        """
        Add request body with expanded form fields for better Swagger UI display.
        This keeps the request body but expands it to show individual fields in the UI.

        Args:
            openapi_schema: The OpenAPI schema dict to modify
            paths: List of paths to update
            schema_ref: Reference to the schema component (e.g., "#/components/schemas/ModelName")
        """
        for path in paths:
            path_item = CustomOpenAPISpec._as_object(
                CustomOpenAPISpec._as_object(openapi_schema.get("paths")).get(path)
            )
            if "post" not in path_item:
                continue

            post_operation = CustomOpenAPISpec._as_object(path_item["post"])

            # Get the actual schema to extract ALL field definitions
            schema_name = schema_ref.split("/")[-1]  # Extract "ProxyChatCompletionRequest" from the ref
            components = CustomOpenAPISpec._as_object(openapi_schema.get("components"))
            actual_schema = CustomOpenAPISpec._as_object(
                CustomOpenAPISpec._as_object(components.get("schemas")).get(schema_name)
            )
            schema_properties = CustomOpenAPISpec._as_object(actual_schema.get("properties"))
            required_fields = actual_schema.get("required", [])

            # Create an expanded inline schema instead of just a $ref
            # This makes Swagger UI show all individual fields in the request body editor
            expanded_schema: JsonObject = {
                "type": "object",
                "required": required_fields,
                "properties": {
                    field_name: CustomOpenAPISpec._expanded_request_field(field_name, field_def)
                    for field_name, field_def in schema_properties.items()
                },
            }

            # Set the request body with the expanded schema
            post_operation["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": expanded_schema}},
            }

            # Keep any existing parameters (like path parameters) but remove conflicting query params
            if "parameters" in post_operation:
                # Only keep path parameters, remove query params that conflict with request body
                post_operation["parameters"] = [
                    param
                    for param in CustomOpenAPISpec._as_array(post_operation["parameters"])
                    if CustomOpenAPISpec._as_object(param).get("in") == "path"
                ]

    @staticmethod
    def _move_defs_to_components(
        openapi_schema: JsonObject, defs: Mapping[str, JsonValue], namespace: str
    ) -> Mapping[str, str]:
        """
        Move $defs from Pydantic v2 schema to OpenAPI components/schemas.
        This makes the definitions resolvable in Swagger/OpenAPI viewers.

        Args:
            openapi_schema: The OpenAPI schema dict to modify
            defs: The $defs dictionary from Pydantic schema
            namespace: Prefix used to rename defs that would overwrite an existing component

        Returns:
            Map of original def names to renamed component names for collision cases
        """
        schemas: Final = CustomOpenAPISpec._components_schemas(openapi_schema)
        renames: Final = CustomOpenAPISpec._fixed_renames(schemas, defs, namespace, MappingProxyType({}))
        for def_name, def_schema in defs.items():
            if def_name in schemas and def_name not in renames:
                continue
            schemas[renames.get(def_name, def_name)] = CustomOpenAPISpec._rewrite_defs_refs(def_schema, renames)
        return renames

    @staticmethod
    def _def_collisions(
        schemas: JsonObject, defs: Mapping[str, JsonValue], namespace: str, renames: Mapping[str, str]
    ) -> Mapping[str, str]:
        return MappingProxyType(
            {
                name: f"{namespace}_{name}"
                for name, d in defs.items()
                if name in schemas
                and not CustomOpenAPISpec._same_shape(schemas[name], CustomOpenAPISpec._rewrite_defs_refs(d, renames))
            }
        )

    @staticmethod
    def _same_shape(existing: JsonValue, incoming: JsonValue) -> bool:
        if existing == incoming:
            return True
        existing_obj: Final = CustomOpenAPISpec._as_object(existing)
        incoming_obj: Final = CustomOpenAPISpec._as_object(incoming)
        existing_props: Final = CustomOpenAPISpec._as_object(existing_obj.get("properties"))
        incoming_props: Final = CustomOpenAPISpec._as_object(incoming_obj.get("properties"))
        if not existing_props or not incoming_props:
            return False
        return existing_props.keys() == incoming_props.keys() and frozenset(
            x for x in CustomOpenAPISpec._as_array(existing_obj.get("required")) if isinstance(x, str)
        ) == frozenset(x for x in CustomOpenAPISpec._as_array(incoming_obj.get("required")) if isinstance(x, str))

    @staticmethod
    def _fixed_renames(
        schemas: JsonObject, defs: Mapping[str, JsonValue], namespace: str, renames: Mapping[str, str]
    ) -> Mapping[str, str]:
        next_renames: Final = MappingProxyType(
            {**renames, **CustomOpenAPISpec._def_collisions(schemas, defs, namespace, renames)}
        )
        if next_renames == renames:
            return renames
        return CustomOpenAPISpec._fixed_renames(schemas, defs, namespace, next_renames)

    @staticmethod
    def _rewritten_defs_entry(key: str, value: JsonValue, renames: Mapping[str, str]) -> JsonValue:
        if key == "$ref" and isinstance(value, str) and value.startswith("#/$defs/"):
            # Rewrite the reference to use components/schemas
            def_name: Final = value.replace("#/$defs/", "")
            return f"#/components/schemas/{renames.get(def_name, def_name)}"
        # Recursively process nested structures
        return CustomOpenAPISpec._rewrite_defs_refs(value, renames)

    @staticmethod
    def _rewrite_defs_refs(schema: JsonValue, renames: Mapping[str, str]) -> JsonValue:
        """
        Recursively rewrite $ref values from #/$defs/... to #/components/schemas/...
        This converts Pydantic v2 references to OpenAPI-compatible references.

        Args:
            schema: Schema object to process (can be dict, list, or primitive)

        Returns:
            Schema with rewritten references
        """
        if isinstance(schema, dict):
            return {
                key: CustomOpenAPISpec._rewritten_defs_entry(key, value, renames)
                for key, value in schema.items()
                if key != "$defs"
            }
        if isinstance(schema, list):
            return [CustomOpenAPISpec._rewrite_defs_refs(item, renames) for item in schema]
        return schema

    @staticmethod
    def _extract_field_schema(field_def: JsonObject) -> JsonValue:
        """
        Extract a simple schema from a Pydantic field definition for parameter display.

        Args:
            field_def: Pydantic field definition

        Returns:
            Simplified schema for OpenAPI parameter
        """
        # Handle simple types
        if "type" in field_def:
            return {"type": field_def["type"]}

        # Handle anyOf (Optional fields in Pydantic v2)
        if "anyOf" in field_def:
            any_of: Final = CustomOpenAPISpec._as_array(field_def["anyOf"])
            # Find the non-null type
            for option in any_of:
                if CustomOpenAPISpec._as_object(option).get("type") != "null":
                    return option
            # Fallback to string if all else fails
            return {"type": "string"}

        # Default fallback
        return {"type": "string"}

    @staticmethod
    def _expand_field_definition(field_def: JsonObject) -> JsonObject:
        """
        Expand a Pydantic field definition for inline use in OpenAPI schema.
        This creates a full field definition that Swagger UI can render as individual form fields.

        Args:
            field_def: Pydantic field definition

        Returns:
            Expanded field definition for OpenAPI schema
        """
        # Return the field definition as-is since Pydantic already provides proper schemas
        return field_def.copy()

    @staticmethod
    def add_request_schema(
        openapi_schema: JsonObject,
        model_class: type,
        schema_name: str,
        paths: Sequence[str],
        operation_name: str,
    ) -> JsonObject:
        """
        Generic method to add a request schema to OpenAPI specification.

        Args:
            openapi_schema: The OpenAPI schema dict to modify
            model_class: The Pydantic model class to get schema from
            schema_name: Name for the schema component
            paths: List of paths to add the request body to
            operation_name: Name of the operation for logging (e.g., "chat completion", "embedding")

        Returns:
            Modified OpenAPI schema
        """
        try:
            # Get the schema for the model class
            request_schema: Final = CustomOpenAPISpec.get_pydantic_schema(model_class)

            # Only proceed if we successfully got the schema
            if request_schema is not None:
                # Add schema to components
                CustomOpenAPISpec.add_schema_to_components(openapi_schema, schema_name, request_schema)

                # Add request body to specified endpoints
                CustomOpenAPISpec.add_request_body_to_paths(
                    openapi_schema, paths, f"#/components/schemas/{schema_name}"
                )

                verbose_proxy_logger.debug("Successfully added %s schema to OpenAPI spec", schema_name)
            else:
                verbose_proxy_logger.debug("Could not get schema for %s", schema_name)

        except Exception as e:
            # If schema addition fails, continue without it
            verbose_proxy_logger.debug("Failed to add %s request schema: %s", operation_name, e)

        return openapi_schema

    @staticmethod
    def add_chat_completion_request_schema(
        openapi_schema: JsonObject,
    ) -> JsonObject:
        """
        Add ProxyChatCompletionRequest schema to chat completion endpoints for documentation.
        This shows the request body in Swagger without runtime validation.

        Args:
            openapi_schema: The OpenAPI schema dict to modify

        Returns:
            Modified OpenAPI schema
        """
        try:
            from litellm.proxy._types import ProxyChatCompletionRequest

            return CustomOpenAPISpec.add_request_schema(
                openapi_schema=openapi_schema,
                model_class=ProxyChatCompletionRequest,
                schema_name="ProxyChatCompletionRequest",
                paths=CustomOpenAPISpec.CHAT_COMPLETION_PATHS,
                operation_name="chat completion",
            )
        except ImportError as e:
            verbose_proxy_logger.debug("Failed to import ProxyChatCompletionRequest: %s", e)
            return openapi_schema

    @staticmethod
    def add_embedding_request_schema(openapi_schema: JsonObject) -> JsonObject:
        """
        Add EmbeddingRequest schema to embedding endpoints for documentation.
        This shows the request body in Swagger without runtime validation.

        Args:
            openapi_schema: The OpenAPI schema dict to modify

        Returns:
            Modified OpenAPI schema
        """
        try:
            from litellm.types.embedding import EmbeddingRequest

            return CustomOpenAPISpec.add_request_schema(
                openapi_schema=openapi_schema,
                model_class=EmbeddingRequest,
                schema_name="EmbeddingRequest",
                paths=CustomOpenAPISpec.EMBEDDING_PATHS,
                operation_name="embedding",
            )
        except ImportError as e:
            verbose_proxy_logger.debug("Failed to import EmbeddingRequest: %s", e)
            return openapi_schema

    @staticmethod
    def add_responses_api_request_schema(
        openapi_schema: JsonObject,
    ) -> JsonObject:
        """
        Add ResponsesAPIRequestParams schema to responses API endpoints for documentation.
        This shows the request body in Swagger without runtime validation.

        Args:
            openapi_schema: The OpenAPI schema dict to modify

        Returns:
            Modified OpenAPI schema
        """
        try:
            from litellm.types.llms.openai import ResponsesAPIRequestParams

            return CustomOpenAPISpec.add_request_schema(
                openapi_schema=openapi_schema,
                model_class=ResponsesAPIRequestParams,
                schema_name="ResponsesAPIRequestParams",
                paths=CustomOpenAPISpec.RESPONSES_API_PATHS,
                operation_name="responses API",
            )
        except ImportError as e:
            verbose_proxy_logger.debug("Failed to import ResponsesAPIRequestParams: %s", e)
            return openapi_schema

    @staticmethod
    def _nullable(property_schema: JsonValue) -> JsonValue:
        options: Final = CustomOpenAPISpec._as_array(CustomOpenAPISpec._as_object(property_schema).get("anyOf"))
        return property_schema if {"type": "null"} in options else {"anyOf": [property_schema, {"type": "null"}]}

    @staticmethod
    def _optional_at_load(def_schema: JsonValue, filled: frozenset[str]) -> JsonValue:
        obj: Final = CustomOpenAPISpec._as_object(def_schema)
        properties: Final = CustomOpenAPISpec._as_object(obj.get("properties"))
        required: Final = [name for name in CustomOpenAPISpec._as_array(obj.get("required")) if name not in filled]
        rest: Final = {key: value for key, value in obj.items() if key != "required"}
        relaxed: Final[JsonObject] = {
            **rest,
            "properties": {
                name: CustomOpenAPISpec._nullable(prop) if name in filled else prop for name, prop in properties.items()
            },
        }
        return {**relaxed, "required": required} if required else relaxed

    @staticmethod
    def _config_yaml_input_schema(schema: JsonObject, filled_by_def: Mapping[str, frozenset[str]]) -> JsonObject:
        defs: Final = CustomOpenAPISpec._as_object(schema.get("$defs"))
        return {
            **schema,
            "$defs": {
                name: CustomOpenAPISpec._optional_at_load(d, filled_by_def[name]) if name in filled_by_def else d
                for name, d in defs.items()
            },
        }

    @staticmethod
    def add_config_yaml_schema(openapi_schema: JsonObject, description: str) -> None:
        from litellm.proxy._types import ConfigYAML, ModelInfo, ModelParams

        # Fields the models' before-validators fill in at load, so a config may omit them or set them to null.
        filled_at_load: Final = MappingProxyType(
            {
                ModelParams.__name__: frozenset({"model_info"}),
                ModelInfo.__name__: frozenset({"id", "mode", "base_model"}),
            }
        )
        schema: Final = CustomOpenAPISpec.get_pydantic_schema(ConfigYAML) or {}
        CustomOpenAPISpec.add_schema_to_components(
            openapi_schema, "ConfigYAML", CustomOpenAPISpec._config_yaml_input_schema(schema, filled_at_load)
        )
        paths: Final = CustomOpenAPISpec._as_object(openapi_schema.setdefault("paths", {}))
        path_item: Final = CustomOpenAPISpec._as_object(paths.setdefault("/config/yaml", {}))
        _ = path_item.setdefault(
            "get",
            {
                "tags": ["config.yaml"],
                "summary": "Config Yaml Endpoint",
                "description": description,
                "operationId": "config_yaml_endpoint_config_yaml_get",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ConfigYAML"}}},
                },
                "responses": {
                    "200": {"description": "Successful Response", "content": {"application/json": {"schema": {}}}},
                    "422": {
                        "description": "Validation Error",
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}
                        },
                    },
                },
            },
        )

    @staticmethod
    def add_llm_api_request_schema_body(
        openapi_schema: JsonObject,
    ) -> JsonObject:
        """
        Add LLM API request schema bodies to OpenAPI specification for documentation.

        Args:
            openapi_schema: The base OpenAPI schema

        Returns:
            OpenAPI schema with added request body schemas
        """
        # Add chat completion request schema
        with_chat_completions: Final = CustomOpenAPISpec.add_chat_completion_request_schema(openapi_schema)

        # Add embedding request schema
        with_embeddings: Final = CustomOpenAPISpec.add_embedding_request_schema(with_chat_completions)

        # Add responses API request schema
        return CustomOpenAPISpec.add_responses_api_request_schema(with_embeddings)


_MAX_INLINE_DEPTH: Final = 32


def _inlined(node: JsonValue, defs: Mapping[str, JsonValue], depth: int = 0) -> JsonValue:
    if depth >= _MAX_INLINE_DEPTH or not isinstance(node, (list, dict)):
        return node
    if isinstance(node, list):
        return [_inlined(item, defs, depth + 1) for item in node]
    ref: Final = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        target: Final = _inlined(defs[ref.removeprefix("#/$defs/")], defs, depth + 1)
        siblings: Final = {key: _inlined(value, defs, depth + 1) for key, value in node.items() if key != "$ref"}
        return {**target, **siblings} if isinstance(target, dict) else siblings
    if "propertyName" in node and "mapping" in node:
        return {"propertyName": node["propertyName"]}
    return {key: _inlined(value, defs, depth + 1) for key, value in node.items() if key != "$defs"}


@dataclass(frozen=True, slots=True)
class FormJsonPart:
    name: str
    model_class: type


def _inlined_schema(model_class: type) -> JsonValue | None:
    schema: Final = CustomOpenAPISpec.get_pydantic_schema(model_class)
    if schema is None:
        return None
    raw_defs: Final = schema.get("$defs")
    defs: Final[Mapping[str, JsonValue]] = raw_defs if isinstance(raw_defs, dict) else MappingProxyType({})
    return _inlined(schema, defs)


def _form_content(part: FormJsonPart | None) -> JsonObject:
    part_schema: Final = None if part is None else _inlined_schema(part.model_class)
    if part is None or part_schema is None:
        return {}
    return {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "required": [part.name],
                "properties": {part.name: part_schema},
                "additionalProperties": {"type": "string", "format": "binary"},
            },
            "encoding": {part.name: {"contentType": "application/json"}},
        }
    }


def inline_request_body(
    model_class: type, example: Mapping[str, object], form_json_part: FormJsonPart | None = None
) -> JsonObject:
    """
    Build an ``openapi_extra["requestBody"]`` for a route that reads its body with ``request.body()``.
    With ``form_json_part`` the route also takes a multipart form whose part of that name holds JSON matching
    its model, every other part being a file.

    Swagger UI resolves ``$ref`` against the whole document, so a schema placed inline in an operation
    cannot keep Pydantic's ``#/$defs/...`` references. Every reference is expanded in place instead,
    which also keeps the operation self-contained inside the lazy OpenAPI snapshot.
    """
    json_schema: Final = _inlined_schema(model_class)
    media: Final[JsonObject] = {"example": cast(JsonValue, dict(example))}  # cast-ok: JSON example literal
    if json_schema is None:
        return {"required": True, "content": {"application/json": media}}
    return {
        "required": True,
        "content": {"application/json": {"schema": json_schema, **media}, **_form_content(form_json_part)},
    }
