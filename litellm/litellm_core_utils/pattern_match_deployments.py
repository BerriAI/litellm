"""
Class to handle llm wildcard routing and regex pattern matching
"""

import copy
import itertools
import re
from collections.abc import Mapping, Sequence
from re import Match
from typing import Final, TypeVar

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.router import LiteLLM_Params


class _RoutedDeployment(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    litellm_params: LiteLLM_Params


_ROUTED_DEPLOYMENTS: Final = TypeAdapter(tuple[_RoutedDeployment, ...])
_DeploymentsT = TypeVar("_DeploymentsT")
_PATTERN_WIDE_CACHE_FLAGS: Final = frozenset(
    (
        "supports_prompt_cache_breakpoint",
        "supports_openai_prompt_cache_breakpoint",
        "supports_bedrock_converse_cache_point",
        "supports_prompt_caching",
    )
)
_AZURE_AI_PATTERN_CACHE_FLAGS: Final = frozenset(("supports_prompt_caching",))


def _cache_flags_left_to_the_catalog(litellm_params: Mapping[str, object]) -> frozenset[str]:
    model: Final = litellm_params.get("model")
    provider: Final = litellm_params.get("custom_llm_provider") or inferred_provider(
        model if isinstance(model, str) else None
    )
    return _AZURE_AI_PATTERN_CACHE_FLAGS if provider == "azure_ai" else _PATTERN_WIDE_CACHE_FLAGS


class _PatternDeploymentParams(TypedDict):
    model: ReadOnly[str]


class _PatternDeployment(TypedDict):
    litellm_params: ReadOnly[_PatternDeploymentParams]


class PatternUtils:
    @staticmethod
    def calculate_pattern_specificity(pattern: str) -> tuple[int, int]:
        """
        Calculate pattern specificity based on length and complexity.

        Args:
            pattern: Regex pattern to analyze

        Returns:
            Tuple of (length, complexity) for sorting
        """
        complexity_chars: Final = ["*", "+", "?", "\\", "^", "$", "|", "(", ")"]
        ret_val: Final = (
            len(pattern),  # Longer patterns more specific
            sum(pattern.count(char) for char in complexity_chars),  # More regex complexity
        )
        return ret_val

    @staticmethod
    def sorted_patterns(
        patterns: Mapping[str, _DeploymentsT],
    ) -> list[tuple[str, _DeploymentsT]]:
        """
        Cached property for patterns sorted by specificity.

        Returns:
            Sorted list of pattern-deployment tuples
        """
        return sorted(
            patterns.items(),
            key=lambda x: PatternUtils.calculate_pattern_specificity(x[0]),
            reverse=True,
        )


class PatternMatchRouter:
    """
    Class to handle llm wildcard routing and regex pattern matching

    doc: https://docs.litellm.ai/docs/proxy/configs#provider-specific-wildcard-routing

    This class will store a mapping for regex pattern: List[Deployments]
    """

    def __init__(self, pattern_utils: type[PatternUtils] = PatternUtils):
        self.patterns: dict[str, list] = {}
        self._pattern_utils: Final = pattern_utils

    def add_pattern(self, pattern: str, llm_deployment: dict[str, object]):
        """
        Add a regex pattern and the corresponding llm deployments to the patterns

        Args:
            pattern: str
            llm_deployment: str or List[str]
        """
        # Convert the pattern to a regex
        regex: Final = self.pattern_to_regex(pattern)
        if regex in self.patterns:
            self.patterns[regex].append(llm_deployment)
            return
        self.patterns = dict(self._pattern_utils.sorted_patterns({**self.patterns, regex: [llm_deployment]}))

    def remove_deployment(self, model_id: str) -> None:
        """
        Remove every deployment with the given model id from the pattern registry,
        dropping any pattern whose deployment list becomes empty.
        """
        self.patterns = {
            regex: remaining
            for regex, deployments in self.patterns.items()
            if (remaining := [d for d in deployments if (d.get("model_info") or {}).get("id") != model_id])
        }

    def pattern_to_regex(self, pattern: str) -> str:
        """
        Convert a wildcard pattern to a regex pattern

        example:
        pattern: openai/*
        regex: openai/.*

        pattern: openai/fo::*::static::*
        regex: openai/fo::.*::static::.*

        Args:
            pattern: str

        Returns:
            str: regex pattern
        """
        # # Replace '*' with '.*' for regex matching
        # regex = pattern.replace("*", ".*")
        # # Escape other special characters
        # regex = re.escape(regex).replace(r"\.\*", ".*")
        # return f"^{regex}$"
        return re.escape(pattern).replace(r"\*", "(.*)")

    _pattern_to_regex = pattern_to_regex

    def _return_pattern_matched_deployments(self, matched_pattern: Match[str], deployments: list[dict]) -> list[dict]:
        new_deployments: Final = []
        for deployment in deployments:
            new_deployment = copy.deepcopy(deployment)
            new_deployment["litellm_params"]["model"] = PatternMatchRouter.set_deployment_model_name(
                matched_pattern=matched_pattern,
                litellm_deployment_litellm_model=deployment["litellm_params"]["model"],
            )
            if "*" in deployment["litellm_params"]["model"] and isinstance(new_deployment.get("model_info"), dict):
                left_to_the_catalog = _cache_flags_left_to_the_catalog(deployment["litellm_params"])
                new_deployment["model_info"] = {
                    key: value for key, value in new_deployment["model_info"].items() if key not in left_to_the_catalog
                }
            new_deployments.append(new_deployment)

        return new_deployments

    def route(self, request: str | None, filtered_model_names: list[str] | None = None) -> list[dict] | None:
        """
        Route a requested model to the corresponding llm deployments based on the regex pattern

        loop through all the patterns and find the matching pattern
        if a pattern is found, return the corresponding llm deployments
        if no pattern is found, return None

        Args:
            request: str - the received model name from the user (can be a wildcard route). If none, No deployments will be returned.
            filtered_model_names: Optional[List[str]] - if provided, only return deployments that match the filtered_model_names
        Returns:
            Optional[List[Deployment]]: llm deployments
        """
        try:
            if request is None:
                return None

            regex_filtered_model_names: Final = (
                tuple(self.pattern_to_regex(m) for m in filtered_model_names)
                if filtered_model_names is not None
                else ()
            )
            for pattern, llm_deployments in self.patterns.items():
                if filtered_model_names is not None and pattern not in regex_filtered_model_names:
                    continue
                pattern_match = re.match(pattern, request)
                if pattern_match:
                    return self._return_pattern_matched_deployments(
                        matched_pattern=pattern_match, deployments=llm_deployments
                    )
        except Exception as e:
            verbose_router_logger.debug("Error in PatternMatchRouter.route: %s", e)

        return None  # No matching pattern found

    def routes_to_provider(self, request: str, custom_llm_provider: str) -> bool:
        deployments: Final = _ROUTED_DEPLOYMENTS.validate_python(self.get_pattern(request) or ())
        return any(
            (deployment.litellm_params.custom_llm_provider or inferred_provider(deployment.litellm_params.model))
            == custom_llm_provider
            for deployment in deployments
        )

    @staticmethod
    def set_deployment_model_name(
        matched_pattern: Match[str],
        litellm_deployment_litellm_model: str,
    ) -> str:
        """
        Set the model name for the matched pattern llm deployment

        E.g.:

        Case 1:
        model_name: llmengine/* (can be any regex pattern or wildcard pattern)
        litellm_params:
            model: openai/*

        if model_name = "llmengine/foo" -> model = "openai/foo"

        Case 2:
        model_name: llmengine/fo::*::static::*
        litellm_params:
            model: openai/fo::*::static::*

        if model_name = "llmengine/foo::bar::static::baz" -> model = "openai/foo::bar::static::baz"

        Case 3:
        model_name: *meta.llama3*
        litellm_params:
            model: bedrock/meta.llama3*

        if model_name = "hello-world-meta.llama3-70b" -> model = "bedrock/meta.llama3-70b"
        """

        ## BASE CASE: if the deployment model name does not contain a wildcard, return the deployment model name
        if "*" not in litellm_deployment_litellm_model:
            return litellm_deployment_litellm_model

        wildcard_count: Final = litellm_deployment_litellm_model.count("*")

        # Extract all dynamic segments from the request
        dynamic_segments: Final = matched_pattern.groups()

        if len(dynamic_segments) > wildcard_count:
            return matched_pattern.string  # default to the user input, if unable to map based on wildcards.
        parts: Final = litellm_deployment_litellm_model.split("*")
        return parts[0] + "".join(
            f"{dynamic_segments[idx] if idx < len(dynamic_segments) else '*'}{part}"
            for idx, part in enumerate(parts[1:])
        )

    def get_pattern(self, model: str | None, custom_llm_provider: str | None = None) -> list[dict[str, object]] | None:
        """
        Check if a pattern exists for the given model and custom llm provider

        Args:
            model: str
            custom_llm_provider: Optional[str]

        Returns:
            bool: True if pattern exists, False otherwise
        """
        provider: Final = custom_llm_provider or inferred_provider(model)
        return self.route(model) or self.route(f"{provider}/{model}")

    def get_deployments_by_pattern(self, model: str, custom_llm_provider: str | None = None) -> list[dict]:
        """
        Get the deployments by pattern

        Args:
            model: str
            custom_llm_provider: Optional[str]

        Returns:
            List[Dict]: llm deployments matching the pattern
        """
        pattern_match: Final = self.get_pattern(model, custom_llm_provider)
        if pattern_match:
            return pattern_match
        return []

    def get_routed_deployments(
        self, model: str, custom_llm_provider: str | None = None
    ) -> tuple[tuple[Mapping[str, object], str], ...]:
        """Each deployment get_deployments_by_pattern would route ``model`` to, uncopied, with its concrete model."""
        provider: Final = custom_llm_provider or inferred_provider(model)
        requests_by_pattern: Final = itertools.product((model, f"{provider}/{model}"), self.patterns)
        matched: Final = next(
            (
                (pattern_match, pattern)
                for request, pattern in requests_by_pattern
                if (pattern_match := re.match(pattern, request)) is not None
            ),
            None,
        )
        if matched is None:
            return ()
        pattern_match, pattern = matched
        return tuple(
            (
                deployment,
                PatternMatchRouter.set_deployment_model_name(
                    matched_pattern=pattern_match,
                    litellm_deployment_litellm_model=deployment["litellm_params"]["model"],
                ),
            )
            for deployment in self._deployments_of(pattern)
        )

    def _deployments_of(self, pattern: str) -> Sequence[_PatternDeployment]:
        return self.patterns.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # untyped deployments
            pattern, ()
        )

    def get_models_by_pattern(self, model: str, custom_llm_provider: str | None = None) -> frozenset[str]:
        """The models get_deployments_by_pattern would route ``model`` to, without copying the deployments."""
        return frozenset(routed_model for _, routed_model in self.get_routed_deployments(model, custom_llm_provider))


# Example usage:
# router = PatternRouter()
# router.add_pattern('openai/*', [Deployment(), Deployment()])
# router.add_pattern('openai/fo::*::static::*', Deployment())
# print(router.route('openai/gpt-4'))  # Output: [Deployment(), Deployment()]
# print(router.route('openai/fo::hi::static::hi'))  # Output: [Deployment()]
# print(router.route('something/else'))  # Output: None
