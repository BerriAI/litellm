import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from anyio.to_thread import run_sync
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, create_model

from litellm.types.llms.openai import ChatCompletionToolParam

_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


class ChatTool(Protocol):
    @property
    def name(self) -> str: ...
    def definition(self) -> ChatCompletionToolParam: ...
    async def execute(self, arguments: str) -> str: ...


class ChatToolset(Protocol):
    async def tools(self) -> Sequence[ChatTool]: ...


@dataclass(frozen=True)
class PythonTool:
    name: str
    description: str
    function: Callable[..., object]

    @classmethod
    def from_callable(cls, function: Callable[..., object]) -> "PythonTool":
        name: Final = getattr(function, "__name__", None)
        if not isinstance(name, str):
            raise TypeError("Python tools must be named functions")
        return cls(name, inspect.getdoc(function) or "", function)

    def _input(self) -> type[BaseModel]:
        def field(parameter: inspect.Parameter) -> tuple[object, object]:
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise ValueError("Python tools must accept named arguments")
            annotation: Final[object] = parameter.annotation  # pyright: ignore[reportAny]  # Callable reflection and invocation are dynamically typed.
            if annotation is inspect.Parameter.empty:
                raise ValueError("Python tool arguments must be annotated")
            default: Final[object] = parameter.default  # pyright: ignore[reportAny]  # Callable reflection and invocation are dynamically typed.
            return annotation, ... if default is inspect.Parameter.empty else default

        fields: Final = {
            name: field(parameter)
            for name, parameter in inspect.signature(self.function, eval_str=True).parameters.items()
        }
        return create_model(self.name, __config__=ConfigDict(extra="forbid", frozen=True), **fields)  # pyright: ignore[reportCallIssue, reportUnknownVariableType, reportArgumentType]  # Fields come from the callable signature.

    def definition(self) -> ChatCompletionToolParam:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._input().model_json_schema(),
            },
        }

    async def execute(self, arguments: str) -> str:
        validated: Final = self._input().model_validate_json(arguments)
        values: Final = {name: value for name, value in validated}
        if inspect.iscoroutinefunction(self.function):
            result: Final[object] = await self.function(**values)  # pyright: ignore[reportAny]  # Callable reflection and invocation are dynamically typed.
            return _JSON.dump_json(_JSON.validate_python(result)).decode()
        output: Final = await run_sync(lambda: self.function(**values))
        return _JSON.dump_json(_JSON.validate_python(output)).decode()
