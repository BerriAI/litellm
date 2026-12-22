from collections.abc import Mapping, Sequence
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.integrations.prefix_chat_tokenizer import LocalPrefixChatTokenizer
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_TEMPLATE: Final = (
    "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
    "{% for tool in tools or [] %}tool {{ tool.function.name }} {% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}{{ suffix }}"
)


class _TemplateTokenizer:
    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, object]],
        **options: object,  # kwargs-ok: implements the Transformers template contract
    ) -> object:
        assert options["chat_template"] == _TEMPLATE
        assert options["tokenize"] is True and options["return_dict"] is False
        messages: Final = tuple(f"{message['role']} {message['content']}" for message in conversation)
        tool_names: Final = tuple(_tool_name(tool) for tool in as_object_list(options["tools"]) or ())
        generation: Final = ("assistant",) if options.get("add_generation_prompt") is True else ()
        rendered: Final = " ".join((*messages, *tool_names, *generation, str(options.get("suffix", ""))))
        vocabulary: Final = {
            "system": 1,
            "brief": 2,
            "user": 3,
            "hello": 4,
            "tool": 5,
            "lookup": 6,
            "assistant": 7,
            "finish": 8,
        }
        return [vocabulary[word] for word in rendered.split()]


def _tool_name(tool: object) -> str:
    schema: Final = as_str_mapping((as_str_mapping(tool) or {}).get("function")) or {}
    return f"tool {schema['name']}"


def test_hash_tokenizer_includes_chat_roles_tools_generation_prompt_and_template_options() -> None:
    options: Final = {"suffix": "finish"}
    adapter: Final = LocalPrefixChatTokenizer(
        "served-model", _TemplateTokenizer(), chat_template=_TEMPLATE, template_kwargs=options
    )
    options["suffix"] = "changed"
    assert adapter(
        "served-model",
        [{"role": "system", "content": "brief"}, {"role": "user", "content": "hello"}],
        [{"type": "function", "function": {"name": "lookup"}}],
    ) == (1, 2, 3, 4, 5, 6, 7, 8)


@pytest.mark.parametrize(
    ("model", "message", "tools"),
    [
        ("other-model", {"role": "user", "content": "hello"}, None),
        ("served-model", {"role": "developer", "content": "hello"}, None),
        ("served-model", {"role": "user", "content": [{"type": "text", "text": "hello"}]}, None),
        ("served-model", {"role": "assistant", "content": "hello", "tool_calls": [{"id": "call-1"}]}, None),
        ("served-model", {"role": "user", "content": "hello"}, ["invalid tool"]),
    ],
)
def test_profile_leaves_unknown_models_and_unsupported_shapes_to_the_caller(
    model: str, message: Mapping[str, object], tools: object
) -> None:
    adapter: Final = LocalPrefixChatTokenizer("served-model", _TemplateTokenizer(), chat_template=_TEMPLATE)
    assert adapter(model, [message], tools) is None


def test_profile_rejects_configuration_that_can_replace_tokens() -> None:
    with pytest.raises(ValueError, match="non-reserved"):
        LocalPrefixChatTokenizer("served-model", _TemplateTokenizer(), template_kwargs={"tokenize": False})


class _TextOnlyRenderer:
    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, object]],
        **options: object,  # kwargs-ok: implements the Transformers template contract
    ) -> object:
        return "rendered prompt without tokens"


def test_profile_rejects_rendered_text_instead_of_token_ids() -> None:
    adapter: Final = LocalPrefixChatTokenizer("served-model", _TextOnlyRenderer())
    with pytest.raises(ValidationError):
        adapter("served-model", [{"role": "user", "content": "hello"}])
