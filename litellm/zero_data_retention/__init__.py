from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_ZDR_ROUTES: Final = frozenset(
    {
        "acompletion",
        "aresponses",
        "aspeech",
        "atranscription",
        "aanthropic_messages",
        "anthropic_messages",
        "agenerate_content",
        "agenerate_content_stream",
    }
)
_DESTINATION_OVERRIDES: Final = frozenset(
    {
        "api_base",
        "base_url",
        "api_key",
        "custom_llm_provider",
        "client",
        "user_config",
        "azure_endpoint",
        "azure_deployment",
        "vertex_project",
        "vertex_location",
        "vertex_credentials",
        "vertex_ai_project",
        "vertex_ai_location",
        "vertex_ai_credentials",
        "vertex_ai_endpoint",
        "aws_region_name",
        "aws_bedrock_runtime_endpoint",
        "aws_bedrock_control_plane_endpoint",
        "aws_bedrock_project_id",
        "base_endpoint",
        "endpoint_url",
        "deployment_url",
        "sagemaker_base_url",
        "workspace_id",
        "aws_workspace_id",
        "anthropic_workspace_id",
        "anthropic-workspace-id",
    }
)
_VERTEX_RETENTION_FIELDS: Final = frozenset(
    {
        "cachedcontent",
        "enterprisewebsearch",
        "googlemaps",
        "googlesearch",
        "googlesearchretrieval",
        "retrieval",
        "websearchoptions",
    }
)
_VERTEX_REQUEST_FIELDS: Final = frozenset(
    {"tools", "tool_config", "toolConfig", "config", "generation_config", "generationConfig"}
)
_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])


def _normalized_field(key: str) -> str:
    return key.replace("_", "").casefold()


def _has_vertex_retention_feature(value: object) -> bool:
    pending: Final[list[object]] = [value]  # mutable-ok: traverse nested request data without recursion
    seen: Final[set[int]] = set()  # mutable-ok: track visited containers to avoid cycles
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        mapping = as_str_mapping(node)
        if mapping is not None:
            if any(
                (item is not None and _normalized_field(key) in _VERTEX_RETENTION_FIELDS)
                or (key == "type" and item in ("web_search", "web_search_preview"))
                for key, item in mapping.items()
            ):
                return True
            pending.extend(mapping.values())
        elif isinstance(node, tuple):
            pending.extend(_OBJECT_TUPLE.validate_python(node))
        else:
            pending.extend(as_object_list(node) or ())
    return False


class ZeroDataRetentionPolicy:
    has_vertex_retention_feature = staticmethod(_has_vertex_retention_feature)
    PASSTHROUGH_REFUSAL: Final = (
        "Zero Data Retention does not support provider pass-through; use a supported routed endpoint."
    )
    UPLOAD_REFUSAL: Final = "Zero Data Retention does not support file uploads or batch creation."
    RESOURCE_CREATION_REFUSAL: Final = "Zero Data Retention does not support creating provider resources."
    BACKGROUND_REFUSAL: Final = "Zero Data Retention: background responses are not supported"

    @staticmethod
    def has_destination_override(request: Mapping[str, object]) -> bool:
        extra: Final = as_str_mapping(request.get("extra_body")) or {}
        return any(request.get(key) is not None or extra.get(key) is not None for key in _DESTINATION_OVERRIDES)

    @staticmethod
    def requests_background(request: Mapping[str, object]) -> bool:
        extra: Final = as_str_mapping(request.get("extra_body")) or {}
        return request.get("background") is True or extra.get("background") is True

    @staticmethod
    def requires_enforcement(gateway: bool, deployment: Mapping[str, object]) -> bool:
        return gateway or deployment.get("zdr") is True

    @staticmethod
    def supports_route(route: str) -> bool:
        return route in _ZDR_ROUTES

    @staticmethod
    def _provider_controls(
        *,
        request: Mapping[str, object],
        deployment: Mapping[str, object],
        provider: str,
        model: str,
        route: str,
    ) -> tuple[Mapping[str, object], str]:
        def refuse(reason: str) -> BadRequestError:
            return BadRequestError(message=f"Zero Data Retention: {reason}", model=model, llm_provider=provider)

        if not ZeroDataRetentionPolicy.supports_route(route):
            raise refuse("this endpoint is not covered by the gateway policy")
        extra: Final = as_str_mapping(request.get("extra_body")) or {}
        if provider == "elevenlabs" and route in {"aspeech", "atranscription"}:
            return {"enable_logging": False}, "elevenlabs:enable_logging=false"
        if provider in {"openai", "azure"} and route in {"acompletion", "aresponses"}:
            if any(body.get("prompt_cache_retention") not in (None, "in_memory") for body in (request, extra)):
                raise refuse("non-default prompt_cache_retention is not supported")
            if any(
                any(body.get(key) is not None for key in ("conversation", "previous_response_id"))
                for body in (request, extra)
            ):
                raise refuse("background and stored conversation state are not supported")
            return {"store": False}, f"{provider}:store=false"
        if provider in {"vertex_ai", "gemini"} and route in {
            "acompletion",
            "agenerate_content",
            "agenerate_content_stream",
        }:
            if any(
                _has_vertex_retention_feature(
                    {
                        key: item
                        for key, item in body.items()
                        if key in _VERTEX_REQUEST_FIELDS or _normalized_field(key) in _VERTEX_RETENTION_FIELDS
                    }
                )
                for body in (request, extra)
            ):
                raise refuse("explicit context caching and Google Search or Maps grounding are not supported")
            return {}, f"{provider}:no-explicit-cache-or-grounding"
        if deployment.get("zdr") is True and provider not in {"openai", "azure", "elevenlabs", "vertex_ai", "gemini"}:
            return {}, f"{provider}:deployment-attested"
        raise refuse(f"provider {provider} has no eligible retention configuration for this endpoint")

    @staticmethod
    def apply(
        *,
        request: Mapping[str, object],
        deployment: Mapping[str, object],
        provider: str,
        model: str,
        route: str,
    ) -> tuple[Mapping[str, object], str]:
        if ZeroDataRetentionPolicy.requests_background(request):
            raise BadRequestError(
                message=ZeroDataRetentionPolicy.BACKGROUND_REFUSAL, model=model, llm_provider=provider
            )
        overrides, control = ZeroDataRetentionPolicy._provider_controls(
            request=request, deployment=deployment, provider=provider, model=model, route=route
        )
        extra: Final = as_str_mapping(request.get("extra_body")) or {}
        return (
            {
                **{key: value for key, value in request.items() if key != "zdr"},
                **(
                    {"extra_body": {key: value for key, value in extra.items() if key not in overrides}}
                    if extra
                    else {}
                ),
                **overrides,
                "caching": False,
                "cache": {"no-cache": True, "no-store": True},
            },
            control,
        )
