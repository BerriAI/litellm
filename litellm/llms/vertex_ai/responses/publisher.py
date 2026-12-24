from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.llms.vertex_ai.common_utils import containing_multi_region
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.router import GenericLiteLLMParams

FIELDS: Final = TypeAdapter(dict[str, object])
OBJECTS: Final = TypeAdapter(tuple[object, ...])


@dataclass(frozen=True, slots=True)
class VertexResponsesPublisher:
    name: str
    locations: tuple[str, ...]
    chat_params: tuple[str, ...]
    unsupported_params: frozenset[str]
    checked_params: Callable[[str, Mapping[str, object], GenericLiteLLMParams], Mapping[str, object]]
    fixed_fields: Mapping[str, object]
    splits_namespaced_calls: bool
    serves_compaction: bool

    @property
    def path(self) -> str:
        return f"/publishers/{self.name}/v1"

    def _serving_location(self, location: str | None) -> str | None:
        if location is None or location in self.locations:
            return location
        multi_region: Final = containing_multi_region(location)
        return multi_region if multi_region in self.locations else None

    def served_location(self, requested: str | None) -> str:
        candidate: Final = (
            requested if requested is not None else VertexBase.safe_get_vertex_ai_location(MappingProxyType({}))
        )
        return self._serving_location(candidate) or self.locations[0]

    def refuses_location(self, litellm_params: GenericLiteLLMParams) -> bool:
        location: Final = VertexBase.explicit_vertex_ai_location(FIELDS.validate_python(litellm_params.model_dump()))
        return location is not None and self._serving_location(location) is None

    def bare_model(self, model: str) -> str:
        return model.removeprefix("vertex_ai/").removeprefix(f"{self.name}/")


def tool_types(tools: object, refused_types: Callable[[object], tuple[str, ...]]) -> tuple[str, ...]:
    if not isinstance(tools, list | tuple):
        return ()
    return tuple(sorted(frozenset(chain.from_iterable(map(refused_types, OBJECTS.validate_python(tools))))))
