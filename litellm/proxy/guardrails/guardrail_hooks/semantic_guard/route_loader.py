"""
Route loader for the Semantic Guard guardrail.

Loads route definitions from built-in YAML templates and custom configs,
then builds a SemanticRouter for prompt matching.
"""

import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import yaml
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_SEMANTIC_GUARD_SIMILARITY_THRESHOLD
from litellm.router_api import RoutingContext

if TYPE_CHECKING:
    from semantic_router.routers import SemanticRouter
    from semantic_router.routers.base import Route

    from litellm.router import Router


ROUTE_TEMPLATES_DIR: Final = os.path.join(os.path.dirname(__file__), "route_templates")
_DECODED_YAML: Final = TypeAdapter(object)


class SemanticGuardRouteLoader:
    """Loads route definitions from YAML templates and custom configs, builds SemanticRouter."""

    @staticmethod
    def load_builtin_template(template_name: str) -> Mapping[str, object]:
        """Load a built-in route template YAML by name."""
        file_path: Final = os.path.join(ROUTE_TEMPLATES_DIR, f"{template_name}.yaml")
        if not os.path.exists(file_path):
            raise ValueError(
                f"SemanticGuard: unknown route template '{template_name}'. "
                f"Available templates: {SemanticGuardRouteLoader.list_builtin_templates()}"
            )
        with open(file_path, "r") as f:
            template: Final = _DECODED_YAML.validate_python(yaml.safe_load(f))
        return template  # pyright: ignore[reportReturnType]  # main returned the raw YAML document

    @staticmethod
    def list_builtin_templates() -> list[str]:
        """List available built-in template names."""
        templates: Final[list[str]] = []
        if os.path.isdir(ROUTE_TEMPLATES_DIR):
            for fname in os.listdir(ROUTE_TEMPLATES_DIR):
                if fname.endswith(".yaml"):
                    templates.append(fname.replace(".yaml", ""))
        return sorted(templates)

    @staticmethod
    def load_custom_routes_file(file_path: str) -> list[dict[str, object]]:
        """Load custom routes from a YAML file."""
        if not os.path.exists(file_path):
            raise ValueError(f"SemanticGuard: custom routes file not found: {file_path}")
        with open(file_path, "r") as f:
            data: Final = _DECODED_YAML.validate_python(yaml.safe_load(f))
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        raise ValueError(f"SemanticGuard: invalid custom routes file format in {file_path}")

    @classmethod
    def build_routes(
        cls,
        route_templates: Sequence[str] | None,
        custom_routes_file: str | None,
        custom_routes: Sequence[Mapping[str, object]] | None,
        global_threshold: float = DEFAULT_SEMANTIC_GUARD_SIMILARITY_THRESHOLD,
    ) -> list["Route"]:
        """Build semantic-router Route objects from templates + custom config."""
        from semantic_router.routers.base import Route

        routes: Final[list[Route]] = []

        if route_templates:
            for template_name in route_templates:
                template_data = cls.load_builtin_template(template_name)
                threshold = template_data.get("similarity_threshold", global_threshold)
                routes.append(
                    Route(
                        name=template_data["route_name"],
                        description=template_data.get("description", ""),
                        utterances=template_data["utterances"],
                        score_threshold=threshold,
                    )
                )

        if custom_routes_file:
            custom_defs: Final = cls.load_custom_routes_file(custom_routes_file)
            for route_def in custom_defs:
                threshold = route_def.get("similarity_threshold", global_threshold)
                routes.append(
                    Route(
                        name=route_def["route_name"],
                        description=route_def.get("description", ""),
                        utterances=route_def["utterances"],
                        score_threshold=threshold,
                    )
                )

        if custom_routes:
            for route_def in custom_routes:
                threshold = route_def.get("similarity_threshold", global_threshold)
                routes.append(
                    Route(
                        name=route_def["route_name"],
                        description=route_def.get("description", ""),
                        utterances=route_def["utterances"],
                        score_threshold=threshold,
                    )
                )

        verbose_logger.info("SemanticGuard: built %s routes", len(routes))
        return routes

    @classmethod
    def build_semantic_router(
        cls,
        routes: list["Route"],
        litellm_router: "Router",
        embedding_model: str,
        global_threshold: float,
    ) -> "SemanticRouter":
        """Build the SemanticRouter with LiteLLMRouterEncoder."""
        from semantic_router.routers import SemanticRouter

        from litellm.router_strategy.auto_router.litellm_encoder import (
            LiteLLMRouterEncoder,
        )

        encoder: Final = LiteLLMRouterEncoder(
            ctx=RoutingContext(litellm_router),
            model_name=embedding_model,
            score_threshold=global_threshold,
        )

        return SemanticRouter(
            routes=routes,
            encoder=encoder,
            auto_sync="local",
        )
