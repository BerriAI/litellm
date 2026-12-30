import importlib
import os
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.utils import CallTypes

from . import *

if TYPE_CHECKING:
    from collections.abc import Callable

    from litellm.llms.base_llm.guardrail_translation.base_translation import (
        BaseTranslation,
    )
    from litellm.types.utils import ModelInfo, Usage


def get_cost_for_google_maps_grounding_request(
    custom_llm_provider: str, usage: "Usage", model_info: "ModelInfo"
) -> float | None:
    """
    Get the cost of Grounding with Google Maps for a given model. Only Gemini models on the
    Gemini API and Vertex AI can populate the Maps grounding counter, so every other provider
    returns None.
    """
    if custom_llm_provider != "gemini" and not custom_llm_provider.startswith("vertex_ai"):
        return None
    from litellm.cost.chat.providers.gemini import cost_per_google_maps_grounding_request

    return cost_per_google_maps_grounding_request(usage=usage, model_info=model_info)


def _with_served_model_search_pricing(
    model_info: "ModelInfo",
    response_model: str | None,
    served_model_provider: str,
    lookup_model_info: "Callable[[str, str | None], ModelInfo | None] | None",
) -> "ModelInfo":
    if model_info.get("search_context_cost_per_query") is not None or response_model is None:
        return model_info
    served_model_info: Final = (
        lookup_model_info(response_model, served_model_provider) if lookup_model_info is not None else None
    )
    if served_model_info is None:
        return model_info
    return {**model_info, "search_context_cost_per_query": served_model_info.get("search_context_cost_per_query")}


def get_cost_for_web_search_request(
    custom_llm_provider: str,
    usage: "Usage",
    model_info: "ModelInfo",
    response_model: str | None = None,
    lookup_model_info: "Callable[[str, str | None], ModelInfo | None] | None" = None,
) -> float | None:
    """
    Get the cost for a web search request for a given model.

    Args:
        custom_llm_provider: The custom LLM provider.
        usage: The usage object.
        model_info: The model info.
        response_model: The model the provider response names.
        lookup_model_info: Looks up a model's cost map entry, returning None when it is not mapped.
    """
    if custom_llm_provider == "gemini":
        from litellm.cost.chat.providers.gemini import cost_per_web_search_request

        return cost_per_web_search_request(usage=usage, model_info=model_info)
    elif custom_llm_provider in ("anthropic", "anthropic_google_cloud"):
        from litellm.cost.chat.providers.anthropic import get_cost_for_anthropic_web_search

        return get_cost_for_anthropic_web_search(
            model_info=_with_served_model_search_pricing(
                model_info, response_model, custom_llm_provider, lookup_model_info
            ),
            usage=usage,
        )
    elif custom_llm_provider.startswith("vertex_ai"):
        # Anthropic Claude models on Vertex AI populate server_tool_use.web_search_requests
        # (same as the direct Anthropic API), not prompt_tokens_details.web_search_requests
        # (which is the Gemini field). Route claude-* models to the Anthropic calculator.
        model_key: Final[str] = model_info.get("key", "") if model_info else ""
        if "claude" in (response_model or model_key).lower():
            from litellm.cost.chat.providers.anthropic import get_cost_for_anthropic_web_search

            verbose_logger.debug("vertex_ai/claude model detected — routing web search cost to Anthropic calculator")
            return get_cost_for_anthropic_web_search(
                model_info=_with_served_model_search_pricing(
                    model_info, response_model, "vertex_ai", lookup_model_info
                ),
                usage=usage,
            )

        from litellm.cost.chat.providers.vertex_ai_gemini import (
            cost_per_web_search_request as cost_per_web_search_request_vertex_ai,
        )

        return cost_per_web_search_request_vertex_ai(usage=usage, model_info=model_info)
    elif custom_llm_provider == "azure_ai":
        from litellm.cost.shared.web_search_requests import get_web_search_requests_from_usage

        azure_ai_model_key: Final[str] = model_info.get("key", "") if model_info else ""
        if "claude" not in azure_ai_model_key.lower() and get_web_search_requests_from_usage(usage) is None:
            return None
        from litellm.cost.chat.providers.anthropic import get_cost_for_anthropic_web_search

        return get_cost_for_anthropic_web_search(
            model_info=_with_served_model_search_pricing(model_info, response_model, "azure_ai", lookup_model_info),
            usage=usage,
        )
    elif custom_llm_provider == "perplexity":
        # Perplexity handles search costs internally in its own cost calculator
        # Return 0.0 to indicate costs are already accounted for
        return 0.0
    elif custom_llm_provider == "xai":
        from litellm.cost.chat.providers.xai import cost_per_web_search_request

        return cost_per_web_search_request(usage=usage, model_info=model_info)
    elif custom_llm_provider == "groq":
        from litellm.cost.chat.providers.groq import (
            cost_per_web_search_request as groq_cost_per_web_search_request,
        )

        return groq_cost_per_web_search_request(usage=usage, model_info=model_info)
    else:
        return None


def discover_guardrail_translation_mappings() -> dict[CallTypes, type["BaseTranslation"]]:
    """
    Discover guardrail translation mappings by scanning the llms directory structure.

    Scans for modules with guardrail_translation_mappings dictionaries and aggregates them.

    Returns:
        Dict[CallTypes, Type[BaseTranslation]]: A dictionary mapping call types to their translation handler classes
    """
    discovered_mappings: Final[dict[CallTypes, type[BaseTranslation]]] = {}

    try:
        # Get the path to the llms directory
        current_dir: Final = os.path.dirname(__file__)
        llms_dir: Final = current_dir

        if not os.path.exists(llms_dir):
            verbose_logger.debug("llms directory not found")
            return discovered_mappings

        # Recursively scan for guardrail_translation directories
        for root, dirs, files in os.walk(llms_dir):
            # Skip __pycache__ and base_llm directories
            dirs[:] = [d for d in dirs if not d.startswith("__") and d != "base_llm"]

            # Check if this is a guardrail_translation directory with __init__.py
            if os.path.basename(root) == "guardrail_translation" and "__init__.py" in files:
                # Build the module path relative to litellm
                rel_path = os.path.relpath(root, os.path.dirname(llms_dir))
                module_path = "litellm." + rel_path.replace(os.sep, ".")

                try:
                    # Import the module
                    verbose_logger.debug("Discovering guardrail translations in: %s", module_path)

                    module = importlib.import_module(module_path)

                    # Check for guardrail_translation_mappings dictionary
                    if hasattr(module, "guardrail_translation_mappings"):
                        mappings = attribute_or_none(module, "guardrail_translation_mappings")
                        if isinstance(mappings, dict):
                            discovered_mappings.update(mappings)
                            verbose_logger.debug(
                                "Found guardrail_translation_mappings in %s: %s", module_path, list(mappings.keys())
                            )

                except ImportError as e:
                    verbose_logger.error("Could not import %s: %s", module_path, e)
                    continue
                except Exception as e:
                    verbose_logger.error("Error processing %s: %s", module_path, e)
                    continue

        try:
            from litellm.proxy.mcp_server.guardrail_translation import (
                guardrail_translation_mappings as mcp_guardrail_translation_mappings,
            )

            discovered_mappings.update(mcp_guardrail_translation_mappings)
            verbose_logger.debug(
                "Loaded MCP guardrail translation mappings: %s",
                list(mcp_guardrail_translation_mappings.keys()),
            )
        except ImportError:
            verbose_logger.debug("MCP guardrail translation mappings not available; skipping")

        verbose_logger.debug(
            "Discovered %s guardrail translation mappings: %s",
            len(discovered_mappings),
            list(discovered_mappings.keys()),
        )

    except Exception as e:
        verbose_logger.error("Error discovering guardrail translation mappings: %s", e)

    return discovered_mappings


# Cache the discovered mappings
endpoint_guardrail_translation_mappings: dict[CallTypes, type["BaseTranslation"]] | None = None


def load_guardrail_translation_mappings():
    global endpoint_guardrail_translation_mappings
    if endpoint_guardrail_translation_mappings is None:
        endpoint_guardrail_translation_mappings = discover_guardrail_translation_mappings()
    return endpoint_guardrail_translation_mappings


def get_guardrail_translation_mapping(call_type: CallTypes) -> type["BaseTranslation"]:
    """
    Get the guardrail translation handler for a given call type.

    Args:
        call_type: The type of call (e.g., completion, acompletion, anthropic_messages)

    Returns:
        The translation handler class for the given call type

    Raises:
        ValueError: If no translation mapping exists for the given call type
    """
    global endpoint_guardrail_translation_mappings

    # Lazy load the mappings on first access
    if endpoint_guardrail_translation_mappings is None:
        endpoint_guardrail_translation_mappings = discover_guardrail_translation_mappings()

    # Get the translation handler class for the call type
    if call_type not in endpoint_guardrail_translation_mappings:
        raise ValueError(
            f"No guardrail translation mapping found for call_type: {call_type}. "
            f"Available mappings: {list(endpoint_guardrail_translation_mappings.keys())}"
        )

    # Return the handler class directly
    return endpoint_guardrail_translation_mappings[call_type]
