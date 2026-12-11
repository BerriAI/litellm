from _thread import LockType
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

from pydantic import StrictInt, TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_TOKEN_IDS: Final = TypeAdapter(tuple[StrictInt, ...])
_TEXT_ROLES: Final = frozenset(("system", "user", "assistant"))
_RESERVED_TEMPLATE_OPTIONS: Final = frozenset(
    (
        "conversation",
        "tools",
        "documents",
        "chat_template",
        "add_generation_prompt",
        "continue_final_message",
        "tokenize",
        "padding",
        "truncation",
        "max_length",
        "return_tensors",
        "return_dict",
        "return_assistant_tokens_mask",
        "tokenizer_kwargs",
        "sanitize_control_tokens",
    )
)


@runtime_checkable
class _ChatTemplateTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, object]],
        **options: object,  # kwargs-ok: Transformers accepts model-specific template variables
    ) -> object: ...


def _is_text_message(message: Mapping[str, object]) -> bool:
    role: Final = message.get("role")
    return (
        isinstance(role, str)
        and role in _TEXT_ROLES
        and isinstance(message.get("content"), str)
        and not message.get("tool_calls")
        and message.get("function_call") is None
    )


def _tool_definitions(value: object) -> tuple[Mapping[str, object], ...] | None:
    if value is None:
        return None
    items: Final = as_object_list(value)
    if items is None:
        return None
    tools: Final = tuple(tool for item in items if (tool := as_str_mapping(item)) is not None)
    return tools if len(tools) == len(items) else None


@dataclass(frozen=True, slots=True)
class LocalPrefixChatTokenizer:
    """Tokenize text chat with a locally pinned tokenizer and the deployment's chat template."""

    model: str
    tokenizer: _ChatTemplateTokenizer
    chat_template: str | None = None
    template_kwargs: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    add_generation_prompt: bool = True
    _lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)

    @classmethod
    def from_directory(
        cls,
        model: str,
        directory: str | Path,
        *,
        chat_template: str | None = None,
        template_kwargs: Mapping[str, object] | None = None,
        add_generation_prompt: bool = True,
    ) -> "LocalPrefixChatTokenizer":
        path: Final = Path(directory).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("A local tokenizer directory is required")
        from transformers import (
            AutoTokenizer,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional tokenizer dependency
        )

        tokenizer: Final[object] = AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # optional tokenizer dependency
            str(path), local_files_only=True, trust_remote_code=False
        )
        if not isinstance(tokenizer, _ChatTemplateTokenizer):
            raise TypeError("The tokenizer must support apply_chat_template")
        return cls(
            model=model,
            tokenizer=tokenizer,
            chat_template=chat_template,
            template_kwargs=template_kwargs or {},
            add_generation_prompt=add_generation_prompt,
        )

    def __post_init__(self) -> None:
        options: Final = MappingProxyType(dict(self.template_kwargs))
        if not self.model or not _RESERVED_TEMPLATE_OPTIONS.isdisjoint(options):
            raise ValueError("A served model and non-reserved chat template options are required")
        object.__setattr__(self, "template_kwargs", options)

    def __call__(
        self, model: str, messages: Sequence[Mapping[str, object]], tools: object = None
    ) -> tuple[int, ...] | None:
        if model != self.model or not messages or not all(_is_text_message(message) for message in messages):
            return None
        tool_definitions: Final = _tool_definitions(tools)
        if tools is not None and tool_definitions is None:
            return None
        with self._lock:
            token_ids: Final = self.tokenizer.apply_chat_template(
                [dict(message) for message in messages],
                tools=[dict(tool) for tool in tool_definitions] if tool_definitions is not None else None,
                chat_template=self.chat_template,
                add_generation_prompt=self.add_generation_prompt,
                tokenize=True,
                truncation=False,
                return_dict=False,
                **self.template_kwargs,
            )
        return _TOKEN_IDS.validate_python(token_ids) or None
