import base64
import copy
import hashlib
import itertools
import json
import mimetypes
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    cast,
    overload,
)

from pydantic import BaseModel, BeforeValidator, ConfigDict, TypeAdapter, ValidationError, model_validator
from pydantic_core import ErrorDetails, PydanticCustomError

import litellm
import litellm.types
import litellm.types.llms
from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.constants import (
    LITELLM_TRUNCATED_PAYLOAD_FIELD,
    LITELLM_TRUNCATION_MARKER_PATTERN,
    MAX_IMAGE_URL_DOWNLOAD_SIZE_MB,
    REDACTED_BY_LITELLM,
)
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.cloud_storage_security import is_s3_uri
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    require_attributes,
)
from litellm.litellm_core_utils.prompt_templates.file_id_utils import get_format_from_file_id
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    anthropic_system_messages,
    find_anthropic_server_tool_result,
    is_anthropic_server_tool_use,
    is_anthropic_tool_search_use,
    message_field,
    parts_of,
    place_mid_conversation_system,
    split_leading_system_run,
    string_field,
)
from litellm.litellm_core_utils.tool_fields import tools_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import async_safe_get, safe_get
from litellm.llms.custom_httpx.http_handler import HTTPHandler, get_async_httpx_client, header_value
from litellm.types.files import get_file_extension_from_mime_type, get_file_mime_type_from_extension
from litellm.types.llms.anthropic import *
from litellm.types.llms.bedrock import CachePointBlock
from litellm.types.llms.bedrock import MessageBlock as BedrockMessageBlock
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.llms.ollama import OllamaVisionModelObject
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionAudioObject,
    ChatCompletionFileObject,
    ChatCompletionFileObjectFile,
    ChatCompletionFunctionMessage,
    ChatCompletionImageObject,
    ChatCompletionImageUrlObject,
    ChatCompletionTextObject,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolMessage,
    ChatCompletionUserMessage,
    OpenAIMessageContentListBlock,
)
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES, FunctionResponsePartType
from litellm.types.llms.vertex_ai import FunctionCall as VertexFunctionCall
from litellm.types.llms.vertex_ai import FunctionResponse as VertexFunctionResponse
from litellm.types.llms.vertex_ai import PartType as VertexPartType
from litellm.types.utils import GenericImageParsingChunk

from .common_utils import (
    DEFS_MAX_INLINED_BYTES,
    DefsInliningBudgetExceededError,
    as_openai_image_part,
    converse_redacted_content,
    convert_content_list_to_str,
    has_blank_redacted_data,
    infer_content_type_from_url_and_content,
    inline_refs_and_drop_defs,
    inline_refs_outside_root_defs,
    is_encrypted_reasoning_block,
    is_non_content_values_set,
    is_unsignable_thinking_block,
    native_redacted_thinking_data,
    parse_tool_call_arguments,
    salvage_concatenated_tool_arguments,
    with_forwarded_text_offsets,
    without_text_offsets,
)
from .image_handling import convert_url_to_base64, is_pdf_media_type
from .json_schema_utils import schema_with_root_ref_resolved, schema_without_unreferenced_defs
from .reasoning_utils import (
    converse_reasoning_signature_signers,
    converse_redacted_reasoning_signers,
    is_converse_reasoning_signature,
    is_converse_signed_redacted_reasoning,
)
from .tool_call_json_repair import parse_tool_call_arguments_object

if TYPE_CHECKING:
    from jinja2.sandbox import ImmutableSandboxedEnvironment


def default_pt(messages):
    return " ".join(message["content"] for message in messages)


def prompt_injection_detection_default_pt():
    return """Detect if a prompt is safe to run. Return 'UNSAFE' if not."""


BAD_MESSAGE_ERROR_STR: Final = "Invalid Message "

# Separator used to embed Gemini thought signatures in tool call IDs
# See: https://ai.google.dev/gemini-api/docs/thought-signatures
THOUGHT_SIGNATURE_SEPARATOR: Final = "__thought__"

# used to interweave user messages, to ensure user/assistant alternating
DEFAULT_USER_CONTINUE_MESSAGE: Final = {
    "role": "user",
    "content": "Please continue.",
}  # similar to autogen. Only used if `litellm.modify_params=True`.

DEFAULT_USER_CONTINUE_MESSAGE_TYPED: Final = ChatCompletionUserMessage(
    role="user",
    content="Please continue.",
)

# used to interweave assistant messages, to ensure user/assistant alternating
DEFAULT_ASSISTANT_CONTINUE_MESSAGE: Final = ChatCompletionAssistantMessage(
    role="assistant",
    content=[
        {
            "type": "text",
            "text": "Please continue.",
        }
    ],
)  # similar to autogen. Only used if `litellm.modify_params=True`.


def map_system_message_pt(messages: list) -> list:
    """
    Convert 'system' message to 'user' message if provider doesn't support 'system' role.

    Enabled via `completion(...,supports_system_message=False)`

    If next message is a user message or assistant message -> merge system prompt into it

    if next message is system -> append a user message instead of the system message
    """

    new_messages: Final = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            if i < len(messages) - 1:  # Not the last message
                next_m = messages[i + 1]
                next_role = next_m["role"]
                if next_role == "user" or next_role == "assistant":  # Next message is a user or assistant message
                    # Merge system prompt into the next message
                    next_m["content"] = m["content"] + " " + next_m["content"]
                elif next_role == "system":  # Next message is a system message
                    # Append a user message instead of the system message
                    new_message = {"role": "user", "content": m["content"]}
                    new_messages.append(new_message)
            else:  # Last message
                new_message = {"role": "user", "content": m["content"]}
                new_messages.append(new_message)
        else:  # Not a system message
            new_messages.append(m)

    return new_messages


# alpaca prompt template - for models like mythomax, etc.
def alpaca_pt(messages):
    prompt: Final = custom_prompt(
        role_dict={
            "system": {
                "pre_message": "### Instruction:\n",
                "post_message": "\n\n",
            },
            "user": {
                "pre_message": "### Instruction:\n",
                "post_message": "\n\n",
            },
            "assistant": {"pre_message": "### Response:\n", "post_message": "\n\n"},
        },
        bos_token="<s>",
        eos_token="</s>",
        messages=messages,
    )
    return prompt


# Llama2 prompt template
def llama_2_chat_pt(messages):
    prompt: Final = custom_prompt(
        role_dict={
            "system": {
                "pre_message": "[INST] <<SYS>>\n",
                "post_message": "\n<</SYS>>\n [/INST]\n",
            },
            "user": {  # follow this format https://github.com/facebookresearch/llama/blob/77062717054710e352a99add63d160274ce670c6/llama/generation.py#L348
                "pre_message": "[INST] ",
                "post_message": " [/INST]\n",
            },
            "assistant": {
                "post_message": "\n"  # follows this - https://replicate.com/blog/how-to-prompt-llama
            },
        },
        messages=messages,
        bos_token="<s>",
        eos_token="</s>",
    )
    return prompt


def convert_to_ollama_image(openai_image_url: str):
    try:
        if openai_image_url.startswith("http"):
            openai_image_url = convert_url_to_base64(url=openai_image_url)

        if openai_image_url.startswith("data:image/"):
            # Extract the base64 image data
            base64_data = openai_image_url.split("data:image/")[1].split(";base64,")[1]
        else:
            base64_data = openai_image_url

        return base64_data
    except Exception as e:
        if "Error: Unable to fetch image from URL" in str(e):
            raise e
        raise Exception(
            """Image url not in expected format. Example Expected input - "image_url": "data:image/jpeg;base64,{base64_image}". """
        )


def _handle_ollama_system_message(messages: Sequence[AllMessageValues], prompt: str, msg_i: int) -> tuple[str, int]:
    system_content_str = ""
    ## MERGE CONSECUTIVE SYSTEM CONTENT ##
    while msg_i < len(messages) and messages[msg_i]["role"] == "system":
        msg_content = convert_content_list_to_str(messages[msg_i])
        system_content_str += msg_content

        msg_i += 1

    return system_content_str, msg_i


_OLLAMA_USER_ROLES: Final = frozenset({"user", "tool", "function"})
_DECODED_JSON: Final = TypeAdapter(object)
_TOOL_SCHEMA: Final = TypeAdapter(dict[str, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])


def _ollama_bad_message(model: str, message: AllMessageValues, msg_i: int, detail: str) -> "litellm.BadRequestError":
    return litellm.BadRequestError(
        message=BAD_MESSAGE_ERROR_STR + f"the {message['role']} message at index {msg_i} {detail}",
        model=model,
        llm_provider="ollama",
    )


def _ollama_content_part(model: str, message: AllMessageValues, part: object, msg_i: int) -> tuple[str, str]:
    match part:
        case {"type": "text", "text": str() as text}:
            return text, ""
        case {"type": "text", "text": bad_text}:
            raise _ollama_bad_message(
                model, message, msg_i, f"has a {type(bad_text).__name__} text part; text must be a string"
            )
        case {"type": "text"}:
            raise _ollama_bad_message(model, message, msg_i, "has a text part with no text; text must be a string")
        case {"type": "image_url", "image_url": str() as image_url}:
            return "", image_url
        case {"type": "image_url", "image_url": {"url": str() as image_url}}:
            return "", image_url
        case {"type": "image_url", "image_url": dict()}:
            raise _ollama_bad_message(
                model,
                message,
                msg_i,
                "has an image_url object without a url string; image_url must be a URL string or an object with a url",
            )
        case {"type": "image_url", "image_url": bad_image_url}:
            raise _ollama_bad_message(
                model,
                message,
                msg_i,
                f"has a {type(bad_image_url).__name__} image_url; image_url must be a URL string or an object with a url",
            )
        case {"type": "image_url"}:
            raise _ollama_bad_message(
                model,
                message,
                msg_i,
                "has an image_url part with no image_url; image_url must be a URL string or an object with a url",
            )
        case Mapping():
            return "", ""
        case _:
            raise _ollama_bad_message(
                model, message, msg_i, f"has a {type(part).__name__} content part; content parts must be objects"
            )


def _ollama_user_message_parts(
    model: str, message: AllMessageValues, msg_i: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    msg_content: Final = message.get("content")
    if msg_content is None:
        return (), ()
    if isinstance(msg_content, str):
        return ((msg_content,) if msg_content else ()), ()
    if not isinstance(msg_content, list):
        raise _ollama_bad_message(
            model,
            message,
            msg_i,
            f"has {type(msg_content).__name__} content; content must be a string or a list of content parts",
        )
    parts: Final = tuple(_ollama_content_part(model, message, part, msg_i) for part in msg_content)
    texts: Final = tuple(text for text, _ in parts if text)
    image_urls: Final = tuple(image_url for _, image_url in parts if image_url)
    return texts, image_urls


def _ollama_user_turn(model: str, messages: Sequence[AllMessageValues], msg_i: int) -> tuple[str, tuple[str, ...], int]:
    user_run: Final = tuple(
        itertools.takewhile(
            lambda message: message["role"] in _OLLAMA_USER_ROLES, (messages[i] for i in range(msg_i, len(messages)))
        )
    )
    user_parts: Final = tuple(
        _ollama_user_message_parts(model, message, msg_i + offset) for offset, message in enumerate(user_run)
    )
    user_content_str: Final = "\n".join("\n".join(texts) for texts, _ in user_parts if texts)
    image_urls: Final = tuple(itertools.chain.from_iterable(urls for _, urls in user_parts))
    return user_content_str, image_urls, len(user_run)


def ollama_pt(
    model: str, messages: list
) -> (
    str | OllamaVisionModelObject
):  # https://github.com/ollama/ollama/blob/af4cf55884ac54b9e637cd71dadfe9b7a5685877/docs/modelfile.md#template
    msg_i = 0
    images: Final = []
    prompt = ""
    while msg_i < len(messages):
        init_msg_i = msg_i
        user_content_str, image_urls, user_run_len = _ollama_user_turn(model, messages, msg_i)
        images.extend(image_urls)
        msg_i += user_run_len

        if user_content_str:
            prompt += f"### User:\n{user_content_str}\n\n"

        system_content_str, msg_i = _handle_ollama_system_message(messages, prompt, msg_i)
        if system_content_str:
            prompt += f"### System:\n{system_content_str}\n\n"

        assistant_content_str = ""
        ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "assistant":
            assistant_content_str += convert_content_list_to_str(messages[msg_i])

            tool_calls = messages[msg_i].get("tool_calls")
            if tool_calls:
                if assistant_content_str:
                    assistant_content_str += "\n"
                assistant_content_str += "\n".join(
                    json.dumps(
                        {
                            "name": call["function"]["name"],
                            "arguments": json.loads(call["function"]["arguments"]),
                        }
                    )
                    for call in tool_calls
                )

            msg_i += 1

        if assistant_content_str:
            prompt += f"### Assistant:\n{assistant_content_str}\n\n"

        if msg_i == init_msg_i:  # prevent infinite loops
            raise litellm.BadRequestError(
                message=BAD_MESSAGE_ERROR_STR + f"passed in {messages[msg_i]}",
                model=model,
                llm_provider="ollama",
            )

    response_dict: Final[OllamaVisionModelObject] = {
        "prompt": prompt,
        "images": images,
    }

    return response_dict


def mistral_instruct_pt(messages):
    # Following the Mistral example's https://huggingface.co/docs/transformers/main/chat_templating
    prompt: Final = custom_prompt(
        initial_prompt_value="<s>",
        role_dict={
            "system": {
                "pre_message": "[INST] \n",
                "post_message": " [/INST]\n",
            },
            "user": {"pre_message": "[INST] ", "post_message": " [/INST]\n"},
            "assistant": {"pre_message": " ", "post_message": "</s> "},
        },
        final_prompt_value="",
        messages=messages,
    )
    return prompt


# Falcon prompt template - from https://github.com/lm-sys/FastChat/blob/main/fastchat/conversation.py#L110
def falcon_instruct_pt(messages):
    prompt = ""
    for message in messages:
        if message["role"] == "system":
            prompt += message["content"]
        else:
            prompt += message["role"] + ":" + message["content"].replace("\r\n", "\n").replace("\n\n", "\n")
            prompt += "\n\n"

    return prompt


def falcon_chat_pt(messages):
    prompt = ""
    for message in messages:
        if message["role"] == "system":
            prompt += "System: " + message["content"]
        elif message["role"] == "assistant":
            prompt += "Falcon: " + message["content"]
        elif message["role"] == "user":
            prompt += "User: " + message["content"]

    return prompt


# MPT prompt template - from https://github.com/lm-sys/FastChat/blob/main/fastchat/conversation.py#L110
def mpt_chat_pt(messages):
    prompt = ""
    for message in messages:
        if message["role"] == "system":
            prompt += "<|im_start|>system" + message["content"] + "<|im_end|>" + "\n"
        elif message["role"] == "assistant":
            prompt += "<|im_start|>assistant" + message["content"] + "<|im_end|>" + "\n"
        elif message["role"] == "user":
            prompt += "<|im_start|>user" + message["content"] + "<|im_end|>" + "\n"
    return prompt


# WizardCoder prompt template - https://huggingface.co/WizardLM/WizardCoder-Python-34B-V1.0#prompt-format
def wizardcoder_pt(messages):
    prompt = ""
    for message in messages:
        if message["role"] == "system":
            prompt += message["content"] + "\n\n"
        elif message["role"] == "user":  # map to 'Instruction'
            prompt += "### Instruction:\n" + message["content"] + "\n\n"
        elif message["role"] == "assistant":  # map to 'Response'
            prompt += "### Response:\n" + message["content"] + "\n\n"
    return prompt


# Phind-CodeLlama prompt template - https://huggingface.co/Phind/Phind-CodeLlama-34B-v2#how-to-prompt-the-model
def phind_codellama_pt(messages):
    prompt = ""
    for message in messages:
        if message["role"] == "system":
            prompt += "### System Prompt\n" + message["content"] + "\n\n"
        elif message["role"] == "user":
            prompt += "### User Message\n" + message["content"] + "\n\n"
        elif message["role"] == "assistant":
            prompt += "### Assistant\n" + message["content"] + "\n\n"
    return prompt


def _render_chat_template(
    env: "ImmutableSandboxedEnvironment",
    chat_template: str,
    bos_token: str,
    eos_token: str,
    messages: Sequence[Mapping[str, object]],
) -> str:
    """
    Shared template rendering logic for both sync and async hf_chat_template

    Args:
        env: Jinja2 environment
        chat_template: Chat template string
        bos_token: Beginning of sequence token
        eos_token: End of sequence token
        messages: Messages to render

    Returns:
        Rendered template string
    """
    try:
        template: Final = env.from_string(chat_template)
    except Exception as e:
        raise e

    def _is_system_in_template():
        try:
            # Try rendering the template with a system message
            template.render(
                messages=[{"role": "system", "content": "test"}],
                eos_token="<eos>",
                bos_token="<bos>",
            )
            return True
        # This will be raised if Jinja attempts to render the system message and it can't
        except Exception:
            return False

    try:
        rendered_text = ""
        # Render the template with the provided values
        if _is_system_in_template():
            rendered_text = template.render(
                bos_token=bos_token,
                eos_token=eos_token,
                messages=messages,
                add_generation_prompt=True,
            )
        else:
            # treat a system message as a user message, if system not in template
            reformatted_messages: Final = []
            try:
                for message in messages:
                    if message["role"] == "system":
                        reformatted_messages.append({"role": "user", "content": message["content"]})
                    else:
                        reformatted_messages.append(message)
                rendered_text = template.render(
                    bos_token=bos_token,
                    eos_token=eos_token,
                    messages=reformatted_messages,
                    add_generation_prompt=True,
                )
            except Exception as e:
                if "Conversation roles must alternate user/assistant" in str(e):
                    # reformat messages to ensure user/assistant are alternating
                    new_messages: Final = []
                    for i in range(len(reformatted_messages) - 1):
                        new_messages.append(reformatted_messages[i])
                        if reformatted_messages[i]["role"] == reformatted_messages[i + 1]["role"]:
                            if reformatted_messages[i]["role"] == "user":
                                new_messages.append({"role": "assistant", "content": ""})
                            else:
                                new_messages.append({"role": "user", "content": ""})
                    new_messages.append(reformatted_messages[-1])
                    rendered_text = template.render(bos_token=bos_token, eos_token=eos_token, messages=new_messages)

        return rendered_text
    except Exception as e:
        raise Exception(f"Error rendering template - {e}")  # don't use verbose_logger.exception, if exception is raised


async def _afetch_and_extract_template(
    model: str, chat_template: str | None, get_config_fn, get_template_fn
) -> tuple[str, str, str]:
    """
    Async version: Fetch template and tokens from HuggingFace.

    Returns: (chat_template, bos_token, eos_token)
    """
    from litellm.litellm_core_utils.prompt_templates.huggingface_template_handler import (
        extract_token_value,
    )

    bos_token = ""
    eos_token = ""

    if chat_template is None:
        # Fetch or retrieve cached tokenizer config
        if model in litellm.known_tokenizer_config:
            tokenizer_config = litellm.known_tokenizer_config[model]
        else:
            tokenizer_config = await get_config_fn(hf_model_name=model)
            litellm.known_tokenizer_config.update({model: tokenizer_config})

        # Try to get chat template from tokenizer_config.json first
        if (
            tokenizer_config.get("status") == "success"
            and "tokenizer" in tokenizer_config
            and isinstance(tokenizer_config["tokenizer"], dict)
            and "chat_template" in tokenizer_config["tokenizer"]
        ):
            tokenizer_data: dict = tokenizer_config["tokenizer"]
            bos_token = extract_token_value(token_value=tokenizer_data.get("bos_token"))
            eos_token = extract_token_value(token_value=tokenizer_data.get("eos_token"))
            chat_template = tokenizer_data["chat_template"]
        else:
            # Fallback: Try to fetch chat template from separate .jinja file
            template_result: Final = await get_template_fn(hf_model_name=model)
            if template_result.get("status") == "success":
                chat_template = template_result["chat_template"]
                # Still try to get tokens from tokenizer_config if available
                if (
                    tokenizer_config.get("status") == "success"
                    and "tokenizer" in tokenizer_config
                    and isinstance(tokenizer_config["tokenizer"], dict)
                ):
                    tokenizer_data: dict = tokenizer_config["tokenizer"]
                    bos_token = extract_token_value(token_value=tokenizer_data.get("bos_token"))
                    eos_token = extract_token_value(token_value=tokenizer_data.get("eos_token"))
            else:
                raise Exception("No chat template found")

    return chat_template, bos_token, eos_token


def _fetch_and_extract_template(
    model: str, chat_template: str | None, get_config_fn, get_template_fn
) -> tuple[str, str, str]:
    """
    Sync version: Fetch template and tokens from HuggingFace.

    Returns: (chat_template, bos_token, eos_token)
    """
    from litellm.litellm_core_utils.prompt_templates.huggingface_template_handler import (
        extract_token_value,
    )

    bos_token = ""
    eos_token = ""

    if chat_template is None:
        # Fetch or retrieve cached tokenizer config
        if model in litellm.known_tokenizer_config:
            tokenizer_config = litellm.known_tokenizer_config[model]
        else:
            tokenizer_config = get_config_fn(hf_model_name=model)
            litellm.known_tokenizer_config.update({model: tokenizer_config})

        # Try to get chat template from tokenizer_config.json first
        if (
            tokenizer_config.get("status") == "success"
            and "tokenizer" in tokenizer_config
            and isinstance(tokenizer_config["tokenizer"], dict)
            and "chat_template" in tokenizer_config["tokenizer"]
        ):
            tokenizer_data: dict = tokenizer_config["tokenizer"]
            bos_token = extract_token_value(token_value=tokenizer_data.get("bos_token"))
            eos_token = extract_token_value(token_value=tokenizer_data.get("eos_token"))
            chat_template = tokenizer_data["chat_template"]
        else:
            # Fallback: Try to fetch chat template from separate .jinja file
            template_result: Final = get_template_fn(hf_model_name=model)
            if template_result.get("status") == "success":
                chat_template = template_result["chat_template"]
                # Still try to get tokens from tokenizer_config if available
                if (
                    tokenizer_config.get("status") == "success"
                    and "tokenizer" in tokenizer_config
                    and isinstance(tokenizer_config["tokenizer"], dict)
                ):
                    tokenizer_data: dict = tokenizer_config["tokenizer"]
                    bos_token = extract_token_value(token_value=tokenizer_data.get("bos_token"))
                    eos_token = extract_token_value(token_value=tokenizer_data.get("eos_token"))
            else:
                raise Exception("No chat template found")

    return chat_template, bos_token, eos_token


async def ahf_chat_template(model: str, messages: Sequence[Mapping[str, object]], chat_template: str | None = None):
    """HuggingFace chat template (async version)"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from litellm.litellm_core_utils.prompt_templates.huggingface_template_handler import (
        aget_chat_template_file,
        aget_tokenizer_config,
        strftime_now,
    )

    env: Final = ImmutableSandboxedEnvironment()
    env.globals["raise_exception"] = lambda msg: Exception(f"Error message - {msg}")
    env.globals["strftime_now"] = strftime_now

    template, bos_token, eos_token = await _afetch_and_extract_template(
        model=model,
        chat_template=chat_template,
        get_config_fn=aget_tokenizer_config,
        get_template_fn=aget_chat_template_file,
    )
    return _render_chat_template(
        env=env,
        chat_template=template,
        bos_token=bos_token,
        eos_token=eos_token,
        messages=messages,
    )


def hf_chat_template(model: str, messages: Sequence[Mapping[str, object]], chat_template: str | None = None):
    """HuggingFace chat template (sync version)"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from litellm.litellm_core_utils.prompt_templates.huggingface_template_handler import (
        get_chat_template_file,
        get_tokenizer_config,
        strftime_now,
    )

    env: Final = ImmutableSandboxedEnvironment()
    env.globals["raise_exception"] = lambda msg: Exception(f"Error message - {msg}")
    env.globals["strftime_now"] = strftime_now

    template, bos_token, eos_token = _fetch_and_extract_template(
        model=model,
        chat_template=chat_template,
        get_config_fn=get_tokenizer_config,
        get_template_fn=get_chat_template_file,
    )
    return _render_chat_template(
        env=env,
        chat_template=template,
        bos_token=bos_token,
        eos_token=eos_token,
        messages=messages,
    )


def deepseek_r1_pt(messages: Sequence[Mapping[str, object]]):
    return hf_chat_template(model="deepseek-r1/deepseek-r1-7b-instruct", messages=messages)


# Anthropic template
def claude_2_1_pt(
    messages: Sequence[Mapping[str, object]],
):  # format - https://docs.anthropic.com/claude/docs/how-to-use-system-prompts
    """
    Claude v2.1 allows system prompts (no Human: needed), but requires it be followed by Human:
    - you can't just pass a system message
    - you can't pass a system message and follow that with an assistant message
    if system message is passed in, you can only do system, human, assistant or system, human

    if a system message is passed in and followed by an assistant message, insert a blank human message between them.

    Additionally, you can "put words in Claude's mouth" by ending with an assistant message.
    See: https://docs.anthropic.com/claude/docs/put-words-in-claudes-mouth
    """

    class AnthropicConstants(Enum):
        HUMAN_PROMPT = "\n\nHuman: "
        AI_PROMPT = "\n\nAssistant: "

    prompt = ""
    for idx, message in enumerate(messages):
        if message["role"] == "user":
            prompt += f"{AnthropicConstants.HUMAN_PROMPT.value}{message['content']}"
        elif message["role"] == "system":
            prompt += f"{message['content']}"
        elif message["role"] == "assistant":
            if idx > 0 and messages[idx - 1]["role"] == "system":
                prompt += f"{AnthropicConstants.HUMAN_PROMPT.value}"  # Insert a blank human message
            prompt += f"{AnthropicConstants.AI_PROMPT.value}{message['content']}"
    if messages[-1]["role"] != "assistant":
        prompt += f"{AnthropicConstants.AI_PROMPT.value}"  # prompt must end with \"\n\nAssistant: " turn
    return prompt


### IBM Granite


def ibm_granite_pt(messages: list):
    """
    IBM's Granite models uses the template:
    <|system|> {system_message} <|user|> {user_message} <|assistant|> {assistant_message}

    See: https://www.ibm.com/docs/en/watsonx-as-a-service?topic=solutions-supported-foundation-models
    """
    return custom_prompt(
        messages=messages,
        role_dict={
            "system": {
                "pre_message": "<|system|>\n",
                "post_message": "\n",
            },
            "user": {
                "pre_message": "<|user|>\n",
                # Assistant tag is needed in the prompt after the user message
                # to avoid the model completing the users sentence before it answers
                # https://www.ibm.com/docs/en/watsonx/w-and-w/2.0.x?topic=models-granite-13b-chat-v2-prompting-tips#chat
                "post_message": "\n<|assistant|>\n",
            },
            "assistant": {
                "pre_message": "",
                "post_message": "\n",
            },
        },
    ).strip()


### ANTHROPIC ###


def anthropic_pt(
    messages: list,
):  # format - https://docs.anthropic.com/claude/reference/complete_post
    """
    You can "put words in Claude's mouth" by ending with an assistant message.
    See: https://docs.anthropic.com/claude/docs/put-words-in-claudes-mouth
    """

    class AnthropicConstants(Enum):
        HUMAN_PROMPT = "\n\nHuman: "
        AI_PROMPT = "\n\nAssistant: "

    prompt = ""
    for idx, message in enumerate(messages):  # needs to start with `\n\nHuman: ` and end with `\n\nAssistant: `
        if message["role"] == "user":
            prompt += f"{AnthropicConstants.HUMAN_PROMPT.value}{message['content']}"
        elif message["role"] == "system":
            prompt += f"{AnthropicConstants.HUMAN_PROMPT.value}<admin>{message['content']}</admin>"
        else:
            prompt += f"{AnthropicConstants.AI_PROMPT.value}{message['content']}"
        if idx == 0 and message["role"] == "assistant":  # ensure the prompt always starts with `\n\nHuman: `
            prompt = f"{AnthropicConstants.HUMAN_PROMPT.value}" + prompt
    if messages[-1]["role"] != "assistant":
        prompt += f"{AnthropicConstants.AI_PROMPT.value}"
    return prompt


def construct_format_parameters_prompt(parameters: Mapping[str, object]):
    parameter_str = "<parameter>\n"
    for k, v in parameters.items():
        parameter_str += f"<{k}>"
        parameter_str += f"{v}"
        parameter_str += f"</{k}>"
    parameter_str += "\n</parameter>"
    return parameter_str


def construct_format_tool_for_claude_prompt(name: object, description: object, parameters: Mapping[str, object]):
    constructed_prompt: Final = (
        "<tool_description>\n"
        f"<tool_name>{name}</tool_name>\n"
        "<description>\n"
        f"{description}\n"
        "</description>\n"
        "<parameters>\n"
        f"{construct_format_parameters_prompt(parameters)}\n"
        "</parameters>\n"
        "</tool_description>"
    )
    return constructed_prompt


def convert_generic_image_chunk_to_openai_image_obj(
    image_chunk: GenericImageParsingChunk,
) -> str:
    """
    Convert a generic image chunk to an OpenAI image object.

    Input:
    GenericImageParsingChunk(
        type="base64",
        media_type="image/jpeg",
        data="...",
    )

    Return:
    "data:image/jpeg;base64,{base64_image}"
    """
    media_type: Final = image_chunk["media_type"]
    return "data:{};{},{}".format(media_type, image_chunk["type"], image_chunk["data"])


def convert_to_anthropic_image_obj(
    openai_image_url: str, format: str | None, *, max_bytes: int | None = None
) -> GenericImageParsingChunk:
    """
    Input:
    "image_url": "data:image/jpeg;base64,{base64_image}",

    Return:
    "source": {
      "type": "base64",
      "media_type": "image/jpeg",
      "data": {base64_image},
    }
    """
    try:
        if openai_image_url.startswith("http"):
            openai_image_url = convert_url_to_base64(url=openai_image_url, max_bytes=max_bytes)
        # Extract the media type and base64 data
        media_type, base64_data = openai_image_url.split("data:")[1].split(";base64,")

        if format:
            media_type = format
        else:
            media_type = media_type.replace("\\/", "/")

        return GenericImageParsingChunk(
            type="base64",
            media_type=media_type,
            data=base64_data,
        )
    except litellm.ImageFetchError:
        raise
    except Exception as e:
        raise Exception(
            f"""Image url not in expected format. Example Expected input - "image_url": "data:image/jpeg;base64,{{base64_image}}". Supported formats - ['image/jpeg', 'image/png', 'image/gif', 'image/webp']. Error: {e}"""
        )


def _anthropic_https_url_block(
    image_url: str, image_format: str | None
) -> AnthropicMessagesImageParam | AnthropicMessagesDocumentParam:
    source: Final = AnthropicContentParamSourceUrl(type="url", url=image_url)
    if image_format and is_pdf_media_type(image_format):
        return AnthropicMessagesDocumentParam(type="document", source=source)
    return AnthropicMessagesImageParam(type="image", source=source)


def create_anthropic_image_param(
    image_url_input: str | Mapping[str, object],
    format: str | None = None,
    is_bedrock_invoke: bool = False,
) -> AnthropicMessagesImageParam | AnthropicMessagesDocumentParam:
    """
    Create an Anthropic content block from an image URL input.

    Supports both URL references (for HTTP/HTTPS URLs) and base64 encoding.
    """
    url_value: Final = image_url_input if isinstance(image_url_input, str) else image_url_input.get("url")
    format_value: Final = None if isinstance(image_url_input, str) else image_url_input.get("format")
    image_url: Final = url_value if isinstance(url_value, str) else ""
    explicit_format: Final = format if format is not None else format_value
    image_format: Final = explicit_format if isinstance(explicit_format, str) else None

    # Check if the image URL is an HTTP/HTTPS URL
    if image_url.startswith("http://") or image_url.startswith("https://"):
        # For Bedrock invoke and Vertex AI Anthropic, always convert URLs to base64
        # as these providers don't support URL sources for images
        if is_bedrock_invoke or image_url.startswith("http://"):
            base64_url: Final = convert_url_to_base64(url=image_url)
            image_chunk = convert_to_anthropic_image_obj(openai_image_url=base64_url, format=image_format)
            return anthropic_content_element_factory(image_chunk)
        else:
            return _anthropic_https_url_block(image_url, image_format)
    else:
        # Convert to base64 for data URIs or other formats
        image_chunk = convert_to_anthropic_image_obj(openai_image_url=image_url, format=image_format)
        return anthropic_content_element_factory(image_chunk)


# The following XML functions will be deprecated once JSON schema support is available on Bedrock and Vertex
# ------------------------------------------------------------------------------
def convert_to_anthropic_tool_result_xml(message: dict) -> str:
    """
    OpenAI message with a tool result looks like:
    {
        "tool_call_id": "tool_1",
        "role": "tool",
        "name": "get_current_weather",
        "content": "function result goes here",
    },
    """

    """
    Anthropic tool_results look like:

    [Successful results]
    <function_results>
    <result>
    <tool_name>get_current_weather</tool_name>
    <stdout>
    function result goes here
    </stdout>
    </result>
    </function_results>

    [Error results]
    <function_results>
    <error>
    error message goes here
    </error>
    </function_results>
    """
    name: Final = message.get("name")
    content = message.get("content", "")
    content = content.replace("<", "&lt;").replace(">", "&gt;").replace("&", "&amp;")

    # We can't determine from openai message format whether it's a successful or
    # error call result so default to the successful result template
    anthropic_tool_result: Final = (
        "<function_results>\n"
        "<result>\n"
        f"<tool_name>{name}</tool_name>\n"
        "<stdout>\n"
        f"{content}\n"
        "</stdout>\n"
        "</result>\n"
        "</function_results>"
    )

    return anthropic_tool_result


def convert_to_anthropic_tool_invoke_xml(tool_calls: Sequence[object]) -> str:
    invokes = ""
    for tool in tool_calls:
        if get_attribute_or_key(tool, "type") != "function":
            continue

        tool_function = get_attribute_or_key(tool, "function")
        tool_name = get_attribute_or_key(tool_function, "name")
        tool_arguments = get_attribute_or_key(tool_function, "arguments")
        parsed_args = _DECODED_JSON.validate_python(
            parse_tool_call_arguments(tool_arguments, tool_name=tool_name, context="Anthropic XML tool invoke")
        )
        parsed_mapping = as_str_mapping(parsed_args)
        if parsed_mapping is not None:
            parameters = "".join(f"<{param}>{val}</{param}>\n" for param, val in parsed_mapping.items())
        else:
            parameters = f"<result>{parsed_args}</result>\n"
        invokes += f"<invoke>\n<tool_name>{tool_name}</tool_name>\n<parameters>\n{parameters}</parameters>\n</invoke>\n"

    anthropic_tool_invoke: Final = f"<function_calls>\n{invokes}</function_calls>"

    return anthropic_tool_invoke


def anthropic_messages_pt_xml(messages: list):
    """
    format messages for anthropic
    1. Anthropic supports roles like "user" and "assistant", (here litellm translates system-> assistant)
    2. The first message always needs to be of role "user"
    3. Each message must alternate between "user" and "assistant" (this is not addressed as now by litellm)
    4. final assistant content cannot end with trailing whitespace (anthropic raises an error otherwise)
    5. System messages are a separate param to the Messages API (used for tool calling)
    6. Ensure we only accept role, content. (message.name is not supported)
    """
    # add role=tool support to allow function call result/error submission
    user_message_types: Final = {"user", "tool"}
    # reformat messages to ensure user/assistant are alternating, if there's either 2 consecutive 'user' messages or 2 consecutive 'assistant' message, merge them.
    new_messages: Final = []
    msg_i = 0
    while msg_i < len(messages):
        user_content = []
        ## MERGE CONSECUTIVE USER CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] in user_message_types:
            if isinstance(messages[msg_i]["content"], list):
                for m in messages[msg_i]["content"]:
                    if m.get("type", "") == "image_url":
                        format = m["image_url"].get("format") if isinstance(m["image_url"], dict) else None
                        image_param = create_anthropic_image_param(m["image_url"], format=format)
                        # Convert to dict format for XML version
                        source = image_param["source"]
                        if isinstance(source, dict) and source.get("type") == "url":
                            # Type narrowing for URL source
                            url_source = cast(AnthropicContentParamSourceUrl, source)
                            user_content.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": url_source["url"],
                                    },
                                }
                            )
                        else:
                            # Type narrowing for base64 source
                            base64_source = cast(AnthropicContentParamSource, source)
                            user_content.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": base64_source["media_type"],
                                        "data": base64_source["data"],
                                    },
                                }
                            )
                    elif m.get("type", "") == "text":
                        user_content.append({"type": "text", "text": m["text"]})
            else:
                # Tool message content will always be a string
                user_content.append(
                    {
                        "type": "text",
                        "text": (
                            convert_to_anthropic_tool_result_xml(messages[msg_i])
                            if messages[msg_i]["role"] == "tool"
                            else messages[msg_i]["content"]
                        ),
                    }
                )

            msg_i += 1

        if user_content:
            new_messages.append({"role": "user", "content": user_content})

        assistant_content = []
        ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "assistant":
            assistant_text = messages[msg_i].get("content") or ""  # either string or none
            if messages[msg_i].get("tool_calls", []):  # support assistant tool invoke conversion
                assistant_text += convert_to_anthropic_tool_invoke_xml(messages[msg_i]["tool_calls"])

            assistant_content.append({"type": "text", "text": assistant_text})
            msg_i += 1

        if assistant_content:
            new_messages.append({"role": "assistant", "content": assistant_content})

    if not new_messages or new_messages[0]["role"] != "user":
        if litellm.modify_params:
            new_messages.insert(0, {"role": "user", "content": [{"type": "text", "text": "."}]})
        else:
            raise Exception(
                "Invalid first message. Should always start with 'role'='user' for Anthropic. System prompt is sent separately for Anthropic. set 'litellm.modify_params = True' or 'litellm_settings:modify_params = True' on proxy, to insert a placeholder user message - '.' as the first message, "
            )

    if new_messages[-1]["role"] == "assistant":
        for content in new_messages[-1]["content"]:
            if isinstance(content, dict) and content["type"] == "text":
                content["text"] = content["text"].rstrip()  # no trailing whitespace for final assistant message

    return new_messages


# ------------------------------------------------------------------------------


def _azure_tool_call_invoke_helper(
    function_call_params: ChatCompletionToolCallFunctionChunk,
) -> ChatCompletionToolCallFunctionChunk:
    """
    Azure requires 'arguments' to be a string.
    """
    if function_call_params.get("arguments") is not None:
        return function_call_params
    return {**function_call_params, "arguments": ""}


def _azure_image_url_helper(content: ChatCompletionImageObject) -> ChatCompletionImageObject:
    image_url: Final = content["image_url"]
    if isinstance(image_url, str):
        return {**content, "image_url": {"url": image_url}}
    return {
        **content,
        "image_url": cast(  # cast-ok: dropping format keeps the required url
            ChatCompletionImageUrlObject, {k: v for k, v in image_url.items() if k != "format"}
        ),
    }


def _azure_file_helper(content: ChatCompletionFileObject) -> ChatCompletionFileObject:
    return {
        **content,
        "file": cast(  # cast-ok: dropping format leaves only ChatCompletionFileObjectFile keys
            ChatCompletionFileObjectFile, {k: v for k, v in content.get("file", {}).items() if k != "format"}
        ),
    }


def _azure_content_part(part: object) -> object:
    mapping: Final = as_str_mapping(part)
    part_type: Final = None if mapping is None else mapping.get("type")
    if part_type == "image_url":
        return _azure_image_url_helper(cast(ChatCompletionImageObject, part))  # cast-ok: the type tag says image_url
    if part_type == "file":
        return _azure_file_helper(cast(ChatCompletionFileObject, part))  # cast-ok: the type tag says file
    return part


def _azure_message(message: AllMessageValues) -> AllMessageValues:
    if message["role"] == "assistant":
        function_call: Final = message.get("function_call")
        if function_call is None:
            return message
        return {**message, "function_call": _azure_tool_call_invoke_helper(function_call)}
    if message["role"] != "user":
        return message
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    parts: Final[tuple[object, ...]] = tuple(content)
    return cast(  # cast-ok: only image_url and file parts change, each to the shape Azure takes
        AllMessageValues, {**message, "content": [_azure_content_part(part) for part in parts]}
    )


def convert_to_azure_openai_messages(
    messages: list[AllMessageValues],
) -> list[AllMessageValues]:
    return [_azure_message(without_text_offsets(message)) for message in messages]


# ------------------------------------------------------------------------------


def _parsed_gemini_function_call(name: str, arguments: object) -> VertexFunctionCall:
    text: Final = arguments.decode() if isinstance(arguments, (bytes, bytearray)) else arguments
    if text is not None and not isinstance(text, str):
        raise ValueError(f"Tool call arguments for tool '{name}' must be a JSON string, got {type(text).__name__}")
    args: Final = _DECODED_JSON.validate_python(
        parse_tool_call_arguments(text, tool_name=name, context="Gemini tool invoke")
    )
    mapping: Final = as_str_mapping(args)
    if args is not None and mapping is None:
        raise ValueError(f"Tool call arguments for tool '{name}' must be a JSON object, got {type(args).__name__}")
    return VertexFunctionCall(name=name, args=None if mapping is None else dict(mapping))


def _gemini_function_call(name: str, arguments: object, *, drop_params: bool) -> VertexFunctionCall:
    try:
        return _parsed_gemini_function_call(name, arguments)
    except ValueError:
        if not drop_params:
            raise
        return VertexFunctionCall(name=name, args={})


def _gemini_tool_call_invoke_helper(
    function_call_params: ChatCompletionToolCallFunctionChunk,
    tool_call_id: str | None = None,
    *,
    drop_params: bool = False,
) -> VertexFunctionCall | None:
    function_call: Final = _gemini_function_call(
        function_call_params.get("name", "") or "",
        function_call_params.get("arguments", ""),
        drop_params=drop_params,
    )
    if tool_call_id:
        clean_id: Final = tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
        if clean_id:
            function_call["id"] = clean_id
    return function_call


def encode_tool_call_id_with_signature(tool_call_id: str, thought_signature: str | None) -> str:
    """
    Embed thought signature into tool call ID for OpenAI client compatibility.

    Args:
        tool_call_id: The tool call ID (e.g., "call_abc123...")
        thought_signature: Base64-encoded signature from Gemini response

    Returns:
        Tool call ID with embedded signature if present, otherwise original ID
        Format: call_<uuid>__thought__<base64_signature>

    See: https://ai.google.dev/gemini-api/docs/thought-signatures
    """
    if thought_signature:
        return f"{tool_call_id}{THOUGHT_SIGNATURE_SEPARATOR}{thought_signature}"
    return tool_call_id


_encode_tool_call_id_with_signature = encode_tool_call_id_with_signature


def _tool_call_id_prefix(tool_call_id: object) -> str | None:
    return tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] if isinstance(tool_call_id, str) else None


def answered_tool_call_indexes(tool_call_id: object, tool_calls: Sequence[Mapping[str, object]]) -> Sequence[int]:
    exact_matches: Final = tuple(index for index, call in enumerate(tool_calls) if call.get("id") == tool_call_id)
    prefix: Final = _tool_call_id_prefix(tool_call_id)
    prefix_matches: Final = tuple(
        index for index, call in enumerate(tool_calls) if prefix and _tool_call_id_prefix(call.get("id")) == prefix
    )
    return exact_matches or (prefix_matches if len(prefix_matches) == 1 else ())


def _called_tool_name(index: int | None, tool_calls: Sequence[Mapping[str, object]]) -> str | None:
    function: Final = tool_calls[index].get("function") if index is not None else None
    name: Final = function.get("name") if isinstance(function, Mapping) else None
    return name if isinstance(name, str) else None


def _is_strict_base64(value: str) -> bool:
    try:
        base64.b64decode(value, validate=True)
    except ValueError:
        return False
    return True


def get_thought_signature_from_tool(tool: Mapping[str, object]) -> str | None:
    """Extract thought signature from tool call's provider_specific_fields.

    If not provided try to extract thought signature from tool call id

    Checks both tool.provider_specific_fields and tool.function.provider_specific_fields.
    Returns None when the tool call carries no signature or its id-embedded signature is not
    valid base64; callers decide whether a placeholder signature is needed.
    """
    # First check tool's provider_specific_fields
    provider_fields: Final = tool.get("provider_specific_fields") or {}
    if isinstance(provider_fields, dict):
        typed_provider_fields: Final = cast(  # cast-ok: preserve dynamic provider response fields
            dict[str, object], provider_fields
        )
        signature_from_tool_fields: Final = typed_provider_fields.get("thought_signature")
        if signature_from_tool_fields:
            return cast(str, signature_from_tool_fields)  # cast-ok: untyped provider response field

    # Then check function's provider_specific_fields
    function: Final = tool.get("function")
    if function:
        if isinstance(function, dict):
            function_dict: Final = cast(  # cast-ok: preserve dynamic provider response fields
                dict[str, object], function
            )
            func_provider_fields: Final = function_dict.get("provider_specific_fields") or {}
            if isinstance(func_provider_fields, dict):
                typed_func_provider_fields: Final = cast(  # cast-ok: preserve dynamic provider response fields
                    dict[str, object], func_provider_fields
                )
                signature_from_function_fields: Final = typed_func_provider_fields.get("thought_signature")
                if signature_from_function_fields:
                    return cast(str, signature_from_function_fields)  # cast-ok: untyped provider response field
        elif hasattr(function, "provider_specific_fields") and getattr(function, "provider_specific_fields"):
            function_provider_fields: Final[object] = getattr(function, "provider_specific_fields", None)
            if isinstance(function_provider_fields, dict):
                typed_function_provider_fields: Final = cast(  # cast-ok: provider fields are dynamic
                    dict[str, object], function_provider_fields
                )
                signature_from_model_fields: Final = typed_function_provider_fields.get("thought_signature")
                if signature_from_model_fields:
                    return cast(str, signature_from_model_fields)  # cast-ok: untyped provider response field
    # Check if thought signature is embedded in tool call ID
    tool_call_id: Final = cast(  # cast-ok: tool IDs come from model responses
        str, tool.get("id")
    )
    if tool_call_id and THOUGHT_SIGNATURE_SEPARATOR in tool_call_id:
        parts: Final = tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)
        if len(parts) == 2:
            _, signature = parts
            return signature if _is_strict_base64(signature) else None
    return None


_get_thought_signature_from_tool = get_thought_signature_from_tool


def get_dummy_thought_signature() -> str:
    """Generate a dummy thought signature for models that require it.

    This is used when transferring conversation history from older models
    (like gemini-2.5-flash) to gemini-3, which requires thought_signature
    for strict validation. Google documents it as a last resort that "will
    negatively impact model performance", so callers must only fall back to it
    when no real signature is available.

    See:
    https://ai.google.dev/gemini-api/docs/thought-signatures#faqs
    https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/thought-signatures
    """
    dummy_data: Final = b"skip_thought_signature_validator"
    return base64.b64encode(dummy_data).decode("utf-8")


def convert_to_gemini_tool_call_invoke(
    message: ChatCompletionAssistantMessage,
    model: str | None = None,
    forward_function_call_id: bool = False,
    custom_llm_provider: str | None = None,
    drop_params: bool = False,
) -> list[VertexPartType]:
    """
    OpenAI tool invokes:
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_abc123",
          "type": "function",
          "function": {
            "name": "get_current_weather",
            "arguments": "{\n\"location\": \"Boston, MA\"\n}"
          }
        }
      ]
    },
    """
    """
    Gemini tool call invokes:
    {
      "role": "model",
      "parts": [
        {
          "functionCall": {
            "name": "get_current_weather",
            "args": {
              "unit": "fahrenheit",
              "predicted_temperature": 45,
              "location": "Boston, MA",
            }
          }
        }
      ]
    }
    """

    """
    - json.load the arguments
    """
    try:
        _parts_list: Final[list[VertexPartType]] = []
        tool_calls: Final = message.get("tool_calls", None)
        function_call: Final = message.get("function_call", None)

        from litellm.llms.vertex_ai.common_utils import gemini_row_flag

        needs_dummy_signature: Final = model is not None and gemini_row_flag(
            model, "gemini_requires_thought_signature", custom_llm_provider=custom_llm_provider
        )

        if tool_calls is not None:
            for tool in tool_calls:
                if "function" in tool:
                    gemini_function_call: VertexFunctionCall | None = _gemini_tool_call_invoke_helper(
                        function_call_params=tool["function"],
                        tool_call_id=(tool.get("id") if forward_function_call_id else None),
                        drop_params=drop_params,
                    )
                    if gemini_function_call is not None:
                        part_dict: VertexPartType = {"function_call": gemini_function_call}
                        thought_signature = get_thought_signature_from_tool(dict(tool))
                        # Gemini signs only the first functionCall part of a parallel batch, so scope the
                        # placeholder fallback to that part instead of fabricating one per sibling call:
                        # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/thought-signatures#parallel_function_calling_example
                        is_first_function_call = len(_parts_list) == 0
                        if not thought_signature and is_first_function_call and needs_dummy_signature:
                            thought_signature = get_dummy_thought_signature()
                        if thought_signature:
                            part_dict["thoughtSignature"] = thought_signature

                        _parts_list.append(part_dict)
                    else:  # don't silently drop params. Make it clear to user what's happening.
                        raise Exception(
                            f"function_call missing. Received tool call with 'type': 'function'. No function call in argument - {tool}"
                        )
        elif function_call is not None:
            gemini_function_call = _gemini_tool_call_invoke_helper(
                function_call_params=function_call, drop_params=drop_params
            )
            if gemini_function_call is not None:
                part_dict_function: Final[VertexPartType] = {"function_call": gemini_function_call}

                # Extract thought signature from function_call's provider_specific_fields
                thought_signature = None
                provider_fields: Final = (
                    function_call.get("provider_specific_fields") if isinstance(function_call, dict) else {}
                )
                if isinstance(provider_fields, dict):
                    thought_signature = provider_fields.get("thought_signature")

                # If no signature found and model is gemini-3, use dummy signature
                if not thought_signature and needs_dummy_signature:
                    thought_signature = get_dummy_thought_signature()

                if thought_signature:
                    part_dict_function["thoughtSignature"] = thought_signature

                _parts_list.append(part_dict_function)
            else:  # don't silently drop params. Make it clear to user what's happening.
                raise Exception(
                    f"function_call missing. Received tool call with 'type': 'function'. No function call in argument - {message}"
                )
        return _parts_list
    except Exception as e:
        raise litellm.BadRequestError(
            message=f"Unable to convert openai tool calls={message} to gemini tool calls. Received error={e}",
            model=model or "",
            llm_provider=custom_llm_provider or "vertex_ai",
        ) from e


def _json_children(node: object) -> Iterable[object]:
    mapping: Final = as_str_mapping(node)
    if mapping is not None:
        return mapping.values()
    items: Final = as_object_list(node)
    if items is not None:
        return (child for child in items if not isinstance(child, list))
    return ()


def _next_json_level(level: tuple[object, ...], _: None) -> tuple[object, ...]:
    return tuple(itertools.chain.from_iterable(_json_children(node) for node in level))


def _is_part_reference(node: object) -> bool:
    mapping: Final = as_str_mapping(node)
    if mapping is None:
        return False
    ref: Final = mapping.get("$ref")
    return isinstance(ref, str) and ref != ""


_REF_CHAR_ESCAPE: Final = re.compile(r"\\u00(?:24|72|65|66)")


def _may_spell_ref_key(raw_json: str) -> bool:
    """JSON text can only spell the key $ref literally or by \\u-escaping one of its four characters"""
    return '"$ref"' in raw_json or _REF_CHAR_ESCAPE.search(raw_json) is not None


def _contains_part_reference(payload: object) -> bool:
    """Gemini reads a {"$ref": "<non-empty string>"} object in a function_response as a pointer to one of its parts,
    unless it sits under a list nested directly in a list

    Google does not document this. It was observed on the Gemini API and Vertex AI on 2026-10-15, see issue #38223
    """
    levels: Final = itertools.takewhile(
        bool, itertools.accumulate(itertools.repeat(None), _next_json_level, initial=(payload,))
    )
    return any(_is_part_reference(node) for node in itertools.chain.from_iterable(levels))


@dataclass(frozen=True, slots=True)
class GeminiMediaSource:
    url: str
    format: str | None = None
    detail: str | None = None
    video_metadata: Mapping[str, object] | None = None
    inline_in_tool_result: bool = False
    document_metadata: Mapping[str, object] | None = None
    spreadsheet_metadata: Mapping[str, object] | None = None
    audio_metadata: Mapping[str, object] | None = None
    max_download_bytes: int | None = None
    malformed_slices: tuple[str, ...] = ()
    media_processing: str | None = None


def _malformed_slices(fields: Mapping[str, object], keys: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(key for key in keys if fields.get(key) is not None and as_str_mapping(fields.get(key)) is None)


def require_well_formed_slices(
    source: GeminiMediaSource, *, model: str | None, custom_llm_provider: str, drop_params: bool
) -> GeminiMediaSource:
    if not source.malformed_slices or drop_params:
        return source
    raise litellm.BadRequestError(
        message=(
            f"{', '.join(source.malformed_slices)} on media must be an object. "
            "Fix them, remove them, or set drop_params=True."
        ),
        model=model or "",
        llm_provider=custom_llm_provider,
    )


def gemini_tool_media_needs_download(source: GeminiMediaSource) -> bool:
    from litellm.llms.vertex_ai.common_utils import gemini_fetches_url_itself

    return (
        source.inline_in_tool_result
        and source.url.startswith(("http://", "https://"))
        and not gemini_fetches_url_itself(source.url)
    )


def checked_gemini_video_part(
    content: Mapping[str, object],
    part: VertexPartType,
    *,
    model: str | None,
    custom_llm_provider: str,
    drop_params: bool,
) -> VertexPartType | None:
    if content.get("type") != "video_url":
        return part
    media: Final = part.get("inline_data") or part.get("file_data")
    mime_type: Final = media.get("mime_type") if media is not None else None
    if not mime_type or mime_type.startswith("video/"):
        return part
    if drop_params:
        return None
    raise litellm.BadRequestError(
        message=(
            f"Invalid message content: video_url must link a video file or a YouTube video, but it holds {mime_type}. "
            "Link the video itself or set drop_params=True."
        ),
        model=model or "",
        llm_provider=custom_llm_provider,
    )


def _gemini_media_format(fields: Mapping[str, object]) -> str | None:
    hint: Final = fields.get("format") or fields.get("mime_type") or fields.get("content_type")
    return hint if isinstance(hint, str) else None


def gemini_file_detail(part: Mapping[str, object]) -> str | None:
    file: Final = {**part, **(as_str_mapping(part.get("file")) or {})}
    detail: Final = file.get("resolution") or file.get("detail")
    return detail if isinstance(detail, str) else None


def _gemini_media_processing(fields: Mapping[str, object]) -> str | None:
    processing: Final = fields.get("processing")
    return processing.upper() if isinstance(processing, str) and processing else None


def _gemini_inline_url(source: str, format: str | None) -> str:
    if not format or source.startswith(("data:", "http://", "https://", "gs://")):
        return source
    return convert_generic_image_chunk_to_openai_image_obj(
        GenericImageParsingChunk(type="base64", media_type=format, data=source)
    )


def _gemini_url_media_source(url: str, fields: Mapping[str, object]) -> GeminiMediaSource:
    detail: Final = fields.get("detail")
    media_format: Final = _gemini_media_format(fields)
    return GeminiMediaSource(
        url=_gemini_inline_url(url, media_format),
        format=media_format,
        detail=detail if isinstance(detail, str) else None,
        video_metadata=as_str_mapping(fields.get("video_metadata")),
        inline_in_tool_result=True,
        audio_metadata=as_str_mapping(fields.get("audio_metadata")),
        malformed_slices=_malformed_slices(fields, ("video_metadata", "audio_metadata")),
        media_processing=_gemini_media_processing(fields),
    )


_MAX_VIDEO_DOWNLOAD_BYTES: Final = int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)


def _gemini_video_url_source(content: Mapping[str, object]) -> GeminiMediaSource | None:
    video_url: Final = content.get("video_url")
    video_fields: Final = {**content, **(as_str_mapping(video_url) or {})}
    url: Final = video_url if isinstance(video_url, str) else video_fields.get("url")
    if not isinstance(url, str) or not url:
        return None
    return replace(_gemini_url_media_source(url, video_fields), max_download_bytes=_MAX_VIDEO_DOWNLOAD_BYTES)


def gemini_media_source(content: Mapping[str, object], *, prefer_file_id: bool = False) -> GeminiMediaSource | None:
    content_type: Final = content.get("type")
    if content_type in ("image", "input_image", "image_url"):
        image: Final = as_openai_image_part(content)
        if image is None:
            return None
        image_url: Final = image["image_url"]
        return _gemini_url_media_source(
            image_url if isinstance(image_url, str) else image_url["url"],
            {**content, **(as_str_mapping(content.get("image_url")) or {})},
        )
    if content_type == "video_url":
        return _gemini_video_url_source(content)
    if content_type == "input_audio":
        audio: Final = as_str_mapping(content.get("input_audio"))
        if audio is None:
            return None
        audio_data: Final = audio.get("data")
        audio_format: Final = audio.get("format")
        if not isinstance(audio_data, str) or not isinstance(audio_format, str):
            return None
        audio_mime: Final = audio_format if audio_format.startswith("audio/") else f"audio/{audio_format}"
        audio_fields: Final = {**content, **audio}
        return GeminiMediaSource(
            url=convert_generic_image_chunk_to_openai_image_obj(
                GenericImageParsingChunk(type="base64", media_type=audio_mime, data=audio_data)
            ),
            format=audio_mime,
            audio_metadata=as_str_mapping(audio_fields.get("audio_metadata")),
            malformed_slices=_malformed_slices(audio_fields, ("audio_metadata",)),
        )
    if content_type not in ("file", "input_file"):
        return None
    nested_file: Final = content.get("file")
    file: Final = {**content, **(as_str_mapping(nested_file) or {})}
    file_data: Final = (
        content.get("file_data") or file.get("file_data") or (nested_file if isinstance(nested_file, str) else None)
    )
    file_id: Final = file.get("file_id") or file.get("file_url")
    candidates: Final = (file_id, file_data) if prefer_file_id else (file_data, file_id)
    source: Final = next((value for value in candidates if isinstance(value, str) and value), None)
    if source is None:
        return None
    file_format: Final = _gemini_media_format(file)
    return GeminiMediaSource(
        url=_gemini_inline_url(source, file_format) if source == file_data else source,
        format=file_format,
        detail=gemini_file_detail(content),
        video_metadata=as_str_mapping(file.get("video_metadata")),
        inline_in_tool_result=source == file_data,
        document_metadata=as_str_mapping(file.get("document_metadata")),
        spreadsheet_metadata=as_str_mapping(file.get("spreadsheet_metadata")),
        audio_metadata=as_str_mapping(file.get("audio_metadata")),
        malformed_slices=_malformed_slices(
            file, ("video_metadata", "document_metadata", "spreadsheet_metadata", "audio_metadata")
        ),
        media_processing=_gemini_media_processing(file),
    )


def _gemini_tool_media_part(
    content: Mapping[str, object],
    custom_llm_provider: str | None,
    model: str | None,
    *,
    nested: bool,
    vertex_project: str | None,
    vertex_credentials: VERTEX_CREDENTIALS_TYPES | None,
    drop_params: bool = False,
) -> VertexPartType | None:
    from litellm.llms.vertex_ai.common_utils import GEMINI_FILES_API_URI_PREFIXES, gemini_fetches_url_itself
    from litellm.llms.vertex_ai.gemini.transformation import (
        encode_gemini_media_source,
        size_gemini_image_part,
        vertex_supported_media_source,
    )

    source: Final = gemini_media_source(content)
    if source is None:
        if content.get("type") == "video_url" and not drop_params:
            raise litellm.BadRequestError(
                message="Invalid message content: element type is 'video_url' but it has no 'url'",
                model=model or "",
                llm_provider=custom_llm_provider or "gemini",
            )
        return None
    checked_source: Final = require_well_formed_slices(
        source, model=model, custom_llm_provider=custom_llm_provider or "gemini", drop_params=drop_params
    )
    vertex: Final = custom_llm_provider in ("vertex_ai", "vertex_ai_beta")
    vertex_nested: Final = nested and vertex
    kept_source: Final = (
        vertex_supported_media_source(
            checked_source,
            in_tool_result=nested,
            is_video_url=content.get("type") == "video_url",
            model=model,
            custom_llm_provider=custom_llm_provider or "vertex_ai",
            drop_params=drop_params,
        )
        if vertex
        else checked_source
    )
    inline_only: Final = nested and not vertex_nested and not source.url.startswith(GEMINI_FILES_API_URI_PREFIXES)
    if inline_only and (source.url.startswith("gs://") or gemini_fetches_url_itself(source.url)):
        if drop_params:
            verbose_logger.warning("Dropped a media link from a Gemini tool result, which takes inline data only")
            return None
        raise litellm.BadRequestError(
            message=(
                "Gemini tool results require inline media data. "
                "Use a data URL, move the link to a user message, or set drop_params=True."
            ),
            model=model or "",
            llm_provider=custom_llm_provider or "gemini",
        )
    try:
        encoded_source: Final = (
            replace(
                kept_source,
                url=convert_generic_image_chunk_to_openai_image_obj(
                    convert_to_anthropic_image_obj(
                        kept_source.url, format=kept_source.format, max_bytes=kept_source.max_download_bytes
                    )
                ),
            )
            if gemini_tool_media_needs_download(kept_source)
            or (inline_only and kept_source.url.startswith(("http://", "https://")))
            else kept_source
        )
        part: Final = size_gemini_image_part(
            encode_gemini_media_source(
                encoded_source, model, vertex_project, vertex_credentials, custom_llm_provider=custom_llm_provider
            ),
            checked_source.detail,
            model,
            custom_llm_provider,
        )
        if vertex_nested and "file_data" in part and not part["file_data"].get("mime_type"):
            raise litellm.BadRequestError(
                message="Vertex tool result file references require an explicit MIME type in format.",
                model=model or "",
                llm_provider=custom_llm_provider or "vertex_ai",
            )
        return checked_gemini_video_part(
            content,
            part,
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
    except litellm.ImageFetchError:
        skip_unfetched_media(
            content,
            location="a tool result",
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
        return None
    except litellm.BadRequestError:
        raise
    except Exception:
        skip_unfetched_media(
            content,
            location="a tool result",
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
        return None


def skip_unfetched_media(
    content: Mapping[str, object], *, location: str, model: str | None, custom_llm_provider: str, drop_params: bool
) -> None:
    if content.get("type") == "video_url" and not drop_params:
        raise litellm.BadRequestError(
            message=f"Could not download the video in {location}. Fix the link or set drop_params=True.",
            model=model or "",
            llm_provider=custom_llm_provider,
        ) from None
    verbose_logger.warning("Dropped media from %s because it could not be downloaded", location)


def _function_response_part(part: VertexPartType, *, include_file_inspection: bool) -> FunctionResponsePartType:
    from litellm.llms.vertex_ai.gemini.transformation import gemini_file_inspection_metadata

    inline: Final = (
        FunctionResponsePartType(inline_data=part["inline_data"])
        if "inline_data" in part
        else FunctionResponsePartType()
    )
    file: Final = (
        FunctionResponsePartType(file_data=part["file_data"]) if "file_data" in part else FunctionResponsePartType()
    )
    resolution: Final = (
        FunctionResponsePartType(media_resolution=part["media_resolution"])
        if "media_resolution" in part
        else FunctionResponsePartType()
    )
    clip: Final = (
        FunctionResponsePartType(video_metadata=part["video_metadata"])
        if "video_metadata" in part
        else FunctionResponsePartType()
    )
    selection: Final = (
        FunctionResponsePartType(
            **gemini_file_inspection_metadata(
                document_metadata=part.get("document_metadata"),
                spreadsheet_metadata=part.get("spreadsheet_metadata"),
                audio_metadata=part.get("audio_metadata"),
            )
        )
        if include_file_inspection
        else FunctionResponsePartType()
    )
    return inline | file | resolution | clip | selection


def convert_to_gemini_tool_call_result(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    last_message_with_tool_calls: dict | None,
    forward_function_call_id: bool = False,
    supports_multimodal_function_responses: bool = True,
    *,
    custom_llm_provider: str | None = None,
    model: str | None = None,
    vertex_project: str | None = None,
    vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None,
    drop_params: bool = False,
    answered_call_index: int | None = None,
) -> VertexPartType | list[VertexPartType]:
    """
    OpenAI message with a tool result looks like:
    {
        "tool_call_id": "tool_1",
        "role": "tool",
        "content": "function result goes here",
    },

    # NOTE: Function messages have been deprecated
    OpenAI message with a function call result looks like:
    {
        "role": "function",
        "name": "get_current_weather",
        "content": "function result goes here",
    }

    Supports content with images for Computer Use:
    {
        "role": "tool",
        "tool_call_id": "call_abc123",
        "content": [
            {"type": "text",       "text": "I found the requested image:"},
            {"type": "input_image", "image_url": "https://example.com/image.jpg" }
        ]
    }
    """
    from litellm.types.llms.vertex_ai import BlobType

    content_str: str = ""
    media_parts: Final[list[VertexPartType]] = []

    if "content" in message:
        if isinstance(message["content"], str):
            content_str = message["content"]
            # Detect data-URL images (e.g. from Anthropic tool_result with a single image block
            # that was serialised as a plain string by translate_anthropic_messages_to_openai)
            # and promote them to inline_data so Gemini receives actual image bytes.
            if content_str[:5].lower() == "data:" and ";base64," in content_str:
                try:
                    mime_rest: Final = content_str[5:].split(";base64,", 1)
                    if len(mime_rest) == 2 and mime_rest[0].startswith("image/"):
                        # Strip any extra parameters (e.g. ";charset=UTF-8") from the MIME segment
                        clean_mime: Final = mime_rest[0].split(";")[0].strip()
                        media_parts.append({"inline_data": BlobType(data=mime_rest[1], mime_type=clean_mime)})
                        content_str = ""
                except Exception as e:
                    verbose_logger.warning("Failed to parse data URL in tool response: %s", e)
        elif isinstance(message["content"], list):
            content_list: Final = message["content"]
            for content in content_list:
                content_type = content.get("type", "")
                if content_type == "text":
                    content_str += content.get("text", "")
                elif (
                    media_part := _gemini_tool_media_part(
                        content,
                        custom_llm_provider,
                        model,
                        nested=supports_multimodal_function_responses,
                        vertex_project=vertex_project,
                        vertex_credentials=vertex_credentials,
                        drop_params=drop_params,
                    )
                ) is not None:
                    media_parts.append(media_part)
    # Recover name from last message with tool calls
    msg_tool_call_id: Final = message.get("tool_call_id", None)
    tool_calls: Final = cast(  # cast-ok: an assistant message from the untyped shared signature
        Sequence[Mapping[str, object]], (last_message_with_tool_calls or {}).get("tool_calls") or ()
    )
    called_tool_name: Final = _called_tool_name(
        answered_call_index
        if answered_call_index is not None
        else next(iter(answered_tool_call_indexes(msg_tool_call_id, tool_calls)), None)
        if isinstance(msg_tool_call_id, str) and msg_tool_call_id
        else None,
        tool_calls,
    )
    name: Final[str | None] = called_tool_name if called_tool_name is not None else message.get("name", "")

    # Echo the OpenAI tool_call_id on functionResponse (strip thought-signature suffix).
    gemini_call_id: str | None = None
    if forward_function_call_id:
        raw_tool_call_id: Final = message.get("tool_call_id")
        if raw_tool_call_id and isinstance(raw_tool_call_id, str):
            stripped_id: Final = raw_tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
            if stripped_id:
                gemini_call_id = stripped_id

    if not name:
        raise Exception(
            f"Missing corresponding tool call for tool response message. Received - message={message}, last_message_with_tool_calls={last_message_with_tool_calls}"
        )

    # Parse response data - support both JSON string and plain string
    # For Computer Use, the response should contain structured data like {"url": "..."}
    response_data: dict
    try:
        if content_str.strip().startswith("{") or content_str.strip().startswith("["):
            # Try to parse as JSON (for Computer Use structured responses)
            parsed: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(content_str)))
            if isinstance(parsed, dict) and not (_may_spell_ref_key(content_str) and _contains_part_reference(parsed)):
                response_data = parsed  # Use the parsed JSON directly
            else:
                response_data = {"content": content_str}
        else:
            response_data = {"content": content_str}
    except (json.JSONDecodeError, ValueError):
        # Not valid JSON, wrap in content field
        response_data = {"content": content_str}

    # We can't determine from openai message format whether it's a successful or
    # error call result so default to the successful result template
    _function_response: Final = VertexFunctionResponse(
        name=name,
        response=response_data,
    )
    if gemini_call_id:
        _function_response["id"] = gemini_call_id

    _part: Final[VertexPartType] = {"function_response": _function_response}

    if media_parts:
        if not supports_multimodal_function_responses:
            return [_part, *media_parts]
        _function_response["parts"] = [
            _function_response_part(part, include_file_inspection=custom_llm_provider == "gemini")
            for part in media_parts
            if "inline_data" in part or "file_data" in part
        ]
        return [_part]

    return _part


_TOOL_USE_ID_FALLBACK: Final = "tool_use_id"
_ANTHROPIC_TOOL_USE_ID_INVALID_CHARS: Final = re.compile(r"[^a-zA-Z0-9_-]")
_BEDROCK_TOOL_USE_ID_INVALID_CHARS: Final = re.compile(r"[^a-zA-Z0-9_.:-]")
_BEDROCK_TOOL_USE_ID_MAX_LEN: Final = 64
_BEDROCK_TOOL_USE_ID_HASH_LEN: Final = 8


def _replace_invalid_tool_use_id_chars(tool_use_id: str, invalid_chars: re.Pattern[str]) -> str:
    return invalid_chars.sub("_", tool_use_id) or _TOOL_USE_ID_FALLBACK


def sanitize_anthropic_tool_use_id(tool_use_id: str) -> str:
    """Anthropic requires tool_use_id to match ^[a-zA-Z0-9_-]+$."""
    return _replace_invalid_tool_use_id_chars(tool_use_id, _ANTHROPIC_TOOL_USE_ID_INVALID_CHARS)


def _callers_tool_use_id(tool_use_id: object) -> str:
    if not isinstance(tool_use_id, str):
        raise TypeError(f"expected a string tool_use_id, got {type(tool_use_id).__name__}")
    return tool_use_id or _TOOL_USE_ID_FALLBACK


def _sanitize_bedrock_tool_use_id(tool_use_id: str) -> str:
    """
    Bedrock Converse requires toolUseId to match [a-zA-Z0-9_.:-]+ and be at most 64 chars.
    Ids that need rewriting get a short hash of the original appended so two ids that only
    differ in a replaced char or past the cut still map to distinct values.
    """
    sanitized: Final = _replace_invalid_tool_use_id_chars(tool_use_id, _BEDROCK_TOOL_USE_ID_INVALID_CHARS)
    if sanitized == tool_use_id and len(sanitized) <= _BEDROCK_TOOL_USE_ID_MAX_LEN:
        return sanitized
    digest: Final = hashlib.sha256(tool_use_id.encode()).hexdigest()[:_BEDROCK_TOOL_USE_ID_HASH_LEN]
    return f"{sanitized[: _BEDROCK_TOOL_USE_ID_MAX_LEN - _BEDROCK_TOOL_USE_ID_HASH_LEN - 1]}_{digest}"


_ANTHROPIC_DOCUMENT_BASE64_MEDIA_TYPES: Final = {"application/pdf", "text/plain"}


def _is_anthropic_document_data_uri(url: str) -> bool:
    # Anthropic's base64 document source accepts only application/pdf and
    # text/plain (see select_anthropic_content_block_type_for_file). Routing
    # other mimes here would produce a document block the API rejects, so we
    # leave them on the image code path.
    match: Final = re.match(r"data:([^;,]+)", url)
    if not match:
        return False
    return match.group(1) in _ANTHROPIC_DOCUMENT_BASE64_MEDIA_TYPES


def convert_to_anthropic_tool_result(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    force_base64: bool = False,
    rename_tool_use_id: Callable[[str], str] = sanitize_anthropic_tool_use_id,
) -> AnthropicMessagesToolResultParam:
    """
    OpenAI message with a tool result looks like:
    {
        "tool_call_id": "tool_1",
        "role": "tool",
        "name": "get_current_weather",
        "content": "function result goes here",
    },

    OpenAI message with a function call result looks like:
    {
        "role": "function",
        "name": "get_current_weather",
        "content": "function result goes here",
    }
    """

    """
    Anthropic tool_results look like:
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01A09q90qw90lq917835lq9",
                "content": "ConnectionError: the weather service API is not available (HTTP 500)",
                # "is_error": true
            }
        ]
    }
    """
    anthropic_content: (
        str
        | list[
            AnthropicMessagesToolResultContent
            | AnthropicMessagesImageParam
            | AnthropicMessagesDocumentParam
            | ToolReference
        ]
    ) = ""
    if isinstance(message["content"], str):
        anthropic_content = message["content"]
    elif isinstance(message["content"], list):
        content_list: Final = message["content"]
        anthropic_content_list: list[
            AnthropicMessagesToolResultContent
            | AnthropicMessagesImageParam
            | AnthropicMessagesDocumentParam
            | ToolReference
        ] = []
        for content in content_list:
            if content["type"] == "text":
                # Only include cache_control if explicitly set and not None
                # to avoid sending "cache_control": null which breaks some API channels
                text_content: AnthropicMessagesToolResultContent = {
                    "type": "text",
                    "text": content["text"],
                }
                cache_control_value = content.get("cache_control")
                if cache_control_value is not None:
                    text_content["cache_control"] = cache_control_value
                anthropic_content_list.append(text_content)
            elif content["type"] == "image_url":
                image_url_value = content["image_url"]
                format = image_url_value.get("format") if isinstance(image_url_value, dict) else None
                url_str = image_url_value.get("url") if isinstance(image_url_value, dict) else image_url_value
                # Data URIs with non-image mime types (e.g. application/pdf) must
                # translate to Anthropic document blocks, not image blocks —
                # wrapping a PDF in `type: "image"` is rejected by the API.
                if isinstance(url_str, str) and _is_anthropic_document_data_uri(url_str):
                    synth_file_message: ChatCompletionFileObject = {
                        "type": "file",
                        "file": {"file_data": url_str},
                    }
                    _document_block = anthropic_process_openai_file_message(synth_file_message)
                    _document_block = add_cache_control_to_content(
                        anthropic_content_element=cast(AnthropicMessagesDocumentParam, _document_block),
                        original_content_element=content,
                    )
                    anthropic_content_list.append(cast(AnthropicMessagesDocumentParam, _document_block))
                else:
                    _anthropic_image_param = create_anthropic_image_param(
                        image_url_value,
                        format=format,
                        is_bedrock_invoke=force_base64,
                    )
                    _anthropic_image_param = add_cache_control_to_content(
                        anthropic_content_element=_anthropic_image_param,
                        original_content_element=content,
                    )
                    anthropic_content_list.append(
                        cast(
                            AnthropicMessagesImageParam | AnthropicMessagesDocumentParam,
                            _anthropic_image_param,
                        )
                    )
            elif content["type"] == "tool_reference":
                anthropic_content_list.append(ToolReference(type="tool_reference", tool_name=content["tool_name"]))
            elif content["type"] == "file":
                _file_block = anthropic_process_openai_file_message(content)
                _file_block = add_cache_control_to_content(
                    anthropic_content_element=cast(AnthropicMessagesDocumentParam, _file_block),
                    original_content_element=content,
                )
                anthropic_content_list.append(_file_block)

        anthropic_content = anthropic_content_list
    anthropic_tool_result: AnthropicMessagesToolResultParam | None = None
    ## PROMPT CACHING CHECK ##
    cache_control: Final = message.get("cache_control", None)
    if message["role"] == "tool":
        tool_message: Final[ChatCompletionToolMessage] = message
        tool_call_id: str = tool_message["tool_call_id"]
        sanitized_tool_use_id = rename_tool_use_id(tool_call_id)

        # We can't determine from openai message format whether it's a successful or
        # error call result so default to the successful result template
        anthropic_tool_result = AnthropicMessagesToolResultParam(
            type="tool_result",
            tool_use_id=sanitized_tool_use_id,
            content=anthropic_content,
        )

    if message["role"] == "function":
        function_message: Final[ChatCompletionFunctionMessage] = message
        tool_call_id = function_message.get("tool_call_id") or str(uuid.uuid4())
        sanitized_tool_use_id = rename_tool_use_id(tool_call_id)
        anthropic_tool_result = AnthropicMessagesToolResultParam(
            type="tool_result",
            tool_use_id=sanitized_tool_use_id,
            content=anthropic_content,
        )

    if anthropic_tool_result is None:
        raise Exception(f"Unable to parse anthropic tool result for message: {message}")
    if cache_control is not None:
        anthropic_tool_result["cache_control"] = cache_control
    return anthropic_tool_result


def convert_function_to_anthropic_tool_invoke(
    function_call: dict | ChatCompletionToolCallFunctionChunk,
) -> list[AnthropicMessagesToolUseParam]:
    try:
        _name: Final = get_attribute_or_key(function_call, "name") or ""
        _arguments: Final = get_attribute_or_key(function_call, "arguments")

        tool_input: Final = parse_tool_call_arguments(
            _arguments, tool_name=_name, context="Anthropic function to tool invoke"
        )

        anthropic_tool_invoke: Final = [
            AnthropicMessagesToolUseParam(
                type="tool_use",
                id=str(uuid.uuid4()),
                name=_name,
                input=tool_input,
            )
        ]
        return anthropic_tool_invoke
    except Exception as e:
        raise e


def _tool_call_ids_in_tool_messages(messages: Sequence[object]) -> frozenset[str]:
    return frozenset(
        tool_call_id for message in messages if isinstance(tool_call_id := message_field(message, "tool_call_id"), str)
    )


def _messages_until_the_next_assistant(messages: Sequence[object], index: int) -> tuple[object, ...]:
    return tuple(
        itertools.takewhile(
            lambda message: message_field(message, "role") != "assistant",
            (messages[following_index] for following_index in range(index + 1, len(messages))),
        )
    )


def _tool_call_ids_with_a_kept_server_result(message: object) -> frozenset[str]:
    from litellm.llms.anthropic.common_utils import tool_call_is_rebuilt_as_server_tool_use

    provider_specific_fields: Final = message_field(message, "provider_specific_fields")
    if provider_specific_fields is None:
        return frozenset()
    return frozenset(
        tool_call_id
        for tool_call in (
            *parts_of(message_field(message, "tool_calls")),
            *parts_of(message_field(provider_specific_fields, "server_tool_calls")),
        )
        if isinstance(tool_call_id := message_field(tool_call, "id"), str)
        and tool_call_is_rebuilt_as_server_tool_use(tool_call_id, provider_specific_fields)
    )


def _assistant_tool_calls_with_server_tool_calls(
    message: ChatCompletionAssistantMessage,
) -> Sequence[ChatCompletionAssistantToolCall] | None:
    from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params

    tool_calls: Final = message.get("tool_calls")
    server_tool_calls: Final = anthropic_server_tool_call_params(message)
    if not server_tool_calls:
        return tool_calls
    client_tool_call_ids: Final = frozenset(tool_call["id"] for tool_call in tool_calls or ())
    return (
        *(tool_call for tool_call in server_tool_calls if tool_call["id"] not in client_tool_call_ids),
        *(tool_calls or ()),
    )


def _server_tool_call_ids(message: object) -> frozenset[str]:
    from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params

    return frozenset(
        tool_call["id"] for tool_call in anthropic_server_tool_call_params(message) if tool_call["id"] is not None
    )


def _server_tool_answers_replaced_after(messages: Sequence[object], index: int) -> frozenset[str]:
    kept_server_result_ids: Final = _tool_call_ids_with_a_kept_server_result(messages[index])
    if not kept_server_result_ids:
        return frozenset()
    following: Final = _messages_until_the_next_assistant(messages, index)
    a_user_turn_remains: Final = any(
        message_field(message, "role") in ("user", "tool", "function")
        and string_field(message, "tool_call_id") not in kept_server_result_ids
        for message in following
    )
    return _tool_call_ids_in_tool_messages(following) & kept_server_result_ids if a_user_turn_remains else frozenset()


def server_tool_answers_replaced_by_their_result(messages: Sequence[object]) -> frozenset[str]:
    return frozenset(
        itertools.chain.from_iterable(
            _server_tool_answers_replaced_after(messages, index)
            for index, message in enumerate(messages)
            if message_field(message, "role") == "assistant"
        )
    )


def tool_call_ids_answered_by_client(
    messages: Sequence[object], supports_mid_conversation_system: bool = True
) -> frozenset[str]:
    return tool_call_ids_answered_in(_as_the_request_builder_sends_them(messages, supports_mid_conversation_system))


def tool_call_ids_answered_in(messages: Sequence[object]) -> frozenset[str]:
    return _tool_call_ids_in_tool_messages(messages) - server_tool_answers_replaced_by_their_result(messages)


def _as_the_request_builder_sends_them(
    messages: Sequence[object], supports_mid_conversation_system: bool
) -> Sequence[object]:
    if not all(callable(getattr(message, "get", None)) for message in messages):
        return messages
    chat_messages: Final = cast(Sequence[AllMessageValues], messages)  # cast-ok: placement reads messages via get
    try:
        return _placed_and_paired(chat_messages, supports_mid_conversation_system)
    except TypeError:
        return messages


def _placed_and_paired(
    messages: Sequence[AllMessageValues], supports_mid_conversation_system: bool
) -> Sequence[AllMessageValues]:
    _, conversation = split_leading_system_run(messages)
    placed: Final = place_mid_conversation_system(
        conversation, supports_mid_conversation_system=supports_mid_conversation_system
    )
    return _pair_tool_calls_with_results(placed) if litellm.modify_params else placed


_AnthropicToolInvokeItem: TypeAlias = AnthropicMessagesToolUseParam | dict[str, object]


class _SuffixMatcher(Protocol):
    def endswith(self, suffix: str, /) -> bool: ...


def _is_server_tool_result(block: Mapping[str, object]) -> bool:
    block_type: Final = block.get("type")
    return isinstance(block_type, str) and block_type.endswith("_tool_result")


def _split_unrun_server_tool_uses(
    groups: Sequence[Sequence[_AnthropicToolInvokeItem]],
) -> tuple[tuple[Sequence[_AnthropicToolInvokeItem], ...], tuple[_AnthropicToolInvokeItem, ...]]:
    completed: Final = tuple(group for group in groups if any(_is_server_tool_result(block) for block in group))
    unrun: Final = tuple(group[0] for group in groups if not any(_is_server_tool_result(block) for block in group))
    return completed, unrun


def _block_id(block: Mapping[str, object]) -> object:
    return block.get("id")


def _tool_calls_written_before(server_tool_call: object, tool_calls: Sequence[object]) -> int | None:
    """How many of the reply's tool calls Claude wrote before this server call. A streamed reply
    records the count on the server call, and an unstreamed one gives every call its ``index``."""
    streamed_count: Final = message_field(server_tool_call, "tool_calls_before")
    if isinstance(streamed_count, int):
        return streamed_count
    written_at: Final = message_field(server_tool_call, "index")
    indexes: Final = tuple(message_field(tool_call, "index") for tool_call in tool_calls)
    if not isinstance(written_at, int) or not all(isinstance(index, int) for index in indexes):
        return None
    return sum(1 for index in indexes if isinstance(index, int) and index < written_at)


def _tool_calls_written_before_by_server_tool_call_id(
    server_tool_calls: Sequence[object], tool_calls: Sequence[object]
) -> Mapping[object, int | None]:
    server_tool_call_ids: Final = frozenset(message_field(call, "id") for call in server_tool_calls)
    regular_tool_calls: Final = tuple(
        call for call in tool_calls if message_field(call, "id") not in server_tool_call_ids
    )
    return {
        message_field(call, "id"): _tool_calls_written_before(call, regular_tool_calls) for call in server_tool_calls
    }


def _unrun_server_tool_uses_around_tool_uses(
    unrun_server_tool_uses: Sequence[_AnthropicToolInvokeItem],
    tool_uses: Sequence[_AnthropicToolInvokeItem],
    tool_calls_before_by_id: Mapping[object, int | None],
) -> tuple[_AnthropicToolInvokeItem, ...]:
    """Signed thinking in later turns is bound to the order Claude wrote these calls in. When the
    reply did not record it, Claude usually writes an unrun server call after the tool calls of
    its reply, except a code run that made one of them."""
    written_before: Final = tuple(
        tool_calls_before_by_id.get(message_field(use, "id")) for use in unrun_server_tool_uses
    )
    if unrun_server_tool_uses and all(count is not None for count in written_before):
        return tuple(
            itertools.chain.from_iterable(
                (
                    *(
                        use
                        for use, count in zip(unrun_server_tool_uses, written_before)
                        if count == position or (position == len(tool_uses) and (count or 0) > position)
                    ),
                    *tool_uses[position : position + 1],
                )
                for position in range(len(tool_uses) + 1)
            )
        )
    calling_ids: Final = frozenset(
        message_field(message_field(tool_use, "caller"), "tool_id") for tool_use in tool_uses
    )
    callers: Final = tuple(use for use in unrun_server_tool_uses if message_field(use, "id") in calling_ids)
    others: Final = tuple(use for use in unrun_server_tool_uses if message_field(use, "id") not in calling_ids)
    return (*callers, *tool_uses, *others)


def _unrun_server_tool_use_ids(blocks: Sequence[Mapping[str, object]]) -> frozenset[object]:
    result_ids: Final = frozenset(block.get("tool_use_id") for block in blocks if _is_server_tool_result(block))
    return frozenset(
        _block_id(block)
        for block in blocks
        if block.get("type") == "server_tool_use" and _block_id(block) not in result_ids
    )


def _paused_server_tool_use_ids(blocks: Sequence[Mapping[str, object]]) -> frozenset[object]:
    if any(block.get("type") == "tool_use" for block in blocks):
        return frozenset()
    return _unrun_server_tool_use_ids(blocks)


def _unrun_ids_ending_the_turn(
    blocks: Sequence[Mapping[str, object]], unrun_ids: frozenset[object], recorded_ids: frozenset[str]
) -> frozenset[object]:
    """
    The unrun calls a paused reply ends on. Without the reply's record of its server calls, a client that
    dropped it also dropped the results of the calls that ran, so only the last call is taken as unrun.
    """
    ending: Final = tuple(itertools.takewhile(unrun_ids.__contains__, map(_block_id, reversed(blocks))))
    return frozenset(ending if all(_is_one_of(call_id, recorded_ids) for call_id in ending) else ending[:1])


def _paused_turn_replay(
    tool_invokes: Sequence[_AnthropicToolInvokeItem],
    thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
    *,
    is_final_message: bool,
    recorded_ids: frozenset[str],
    continued_ids: frozenset[str],
) -> tuple[
    tuple[_AnthropicToolInvokeItem, ...],
    tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...],
]:
    unrun_ids: Final = _paused_server_tool_use_ids(tool_invokes)
    if not unrun_ids:
        return tuple(tool_invokes), tuple(thinking_blocks)
    kept_ids: Final = (
        _unrun_ids_ending_the_turn(tool_invokes, unrun_ids, recorded_ids)
        if is_final_message
        else unrun_ids & continued_ids
    )
    return tuple(block for block in tool_invokes if _block_id(block) not in unrun_ids - kept_ids), ()


def _server_tool_calls_answered_by_the_continuation(
    messages: Sequence[Mapping[str, object]], index: int, rename_tool_use_id: Callable[[str], str]
) -> frozenset[str]:
    """The calls of a paused reply whose results the assistant message right after it, its continuation, starts with."""
    following: Final = messages[index + 1] if index + 1 < len(messages) else None
    if following is None or following.get("role") != "assistant":
        return frozenset()
    provider_specific_fields: Final = as_str_mapping(following.get("provider_specific_fields")) or {}
    results: Final = (
        *_str_mappings_in(provider_specific_fields.get("web_search_results")),
        *_str_mappings_in(provider_specific_fields.get("tool_results")),
    )
    return frozenset(map(rename_tool_use_id, _server_tool_result_ids(results)))


class _PlacedToolCall(NamedTuple):
    position: int
    text_before: int | None


class _WrittenEntry(NamedTuple):
    text_before: int | None
    text_through: int | None
    blocks: tuple[AnthropicMessagesAssistantMessageValues, ...]


def _placed_tool_call(call: object, *, records_text: bool, streamed: bool) -> tuple[str, _PlacedToolCall] | None:
    call_id: Final = message_field(call, "id")
    position: Final = message_field(call, "block_index" if streamed else "index")
    text_offset: Final = message_field(call, "text_offset") or 0
    if not isinstance(call_id, str):
        return None
    if type(position) is not int or type(text_offset) is not int:
        return None
    return call_id, _PlacedToolCall(position, text_offset if records_text else None)


def _placed_tool_calls(
    message: Mapping[str, object], rename_tool_use_id: Callable[[str], str]
) -> Mapping[str, _PlacedToolCall] | None:
    """
    Where the reply wrote each tool call among its blocks, and for a server call the length of the text before
    it. An unstreamed reply gives every call its ``index``, while a stream numbers its tool calls apart and
    places only server calls, with ``block_index``. ``None`` when any call is left without a place.
    """
    provider_fields: Final = as_str_mapping(message.get("provider_specific_fields")) or {}
    server_tool_calls: Final = parts_of(provider_fields.get("server_tool_calls"))
    streamed: Final = any(message_field(call, "tool_calls_before") is not None for call in server_tool_calls)
    placed: Final = (
        *(_placed_tool_call(call, records_text=True, streamed=streamed) for call in server_tool_calls),
        *(
            _placed_tool_call(call, records_text=False, streamed=streamed)
            for call in parts_of(message.get("tool_calls"))
        ),
    )
    if not placed or None in placed:
        return None
    return MappingProxyType({rename_tool_use_id(call_id): where for call_id, where in filter(None, placed)})


_ToolBlock = TypeVar("_ToolBlock", bound=Mapping[str, object])


def _answers_only_its_call(group: Sequence[Mapping[str, object]]) -> bool:
    return all(block.get("tool_use_id") == _block_id(group[0]) for block in group[1:])


def _tool_groups(tool_invokes: Sequence[_ToolBlock]) -> tuple[tuple[_ToolBlock, ...], ...] | None:
    starts: Final = tuple(
        index for index, block in enumerate(tool_invokes) if block.get("type") in ("server_tool_use", "tool_use")
    )
    if not starts or starts[0] != 0:
        return None
    groups: Final = tuple(
        tuple(tool_invokes[start:end]) for start, end in zip(starts, (*starts[1:], len(tool_invokes)))
    )
    return groups if all(map(_answers_only_its_call, groups)) else None


def _text_entries(text: str, cuts: Iterable[int], cache_control: Mapping[str, object]) -> tuple[_WrittenEntry, ...]:
    bounds: Final = sorted(frozenset((0, len(text), *(min(cut, len(text)) for cut in cuts))))
    spans: Final = tuple((start, end) for start, end in zip(bounds, bounds[1:]) if text[start:end].strip())
    return tuple(
        _WrittenEntry(
            start,
            end,
            (
                cast(  # cast-ok: the message's own cache_control, validated where the text block is replayed
                    "AnthropicMessagesTextParam",
                    {"type": "text", "text": text[start:end], **(cache_control if index == len(spans) - 1 else {})},
                ),
            ),
        )
        for index, (start, end) in enumerate(spans)
    )


def _written_before(entry: _WrittenEntry) -> tuple[int, bool]:
    return (entry.text_before or 0, entry.text_through != entry.text_before)


def _text_through(before: int, entry: _WrittenEntry) -> int:
    return before if entry.text_through is None else entry.text_through


def _agrees_with_recorded_text(entries: Sequence[_WrittenEntry]) -> bool:
    text_written: Final = itertools.accumulate(entries, _text_through, initial=0)
    return all(entry.text_before is None or entry.text_before == before for entry, before in zip(entries, text_written))


def _str_ids(values: Iterable[object]) -> frozenset[str]:
    return frozenset(value for value in values if isinstance(value, str))


def _is_one_of(value: object, ids: Container[str]) -> bool:
    return isinstance(value, str) and value in ids


def _results_answer_own_or_carried_calls(
    message: Mapping[str, object], provider_fields: Mapping[str, object], carried_ids: frozenset[str]
) -> bool:
    own_call_ids: Final = _str_ids(
        message_field(call, "id")
        for call in (*parts_of(provider_fields.get("server_tool_calls")), *parts_of(message.get("tool_calls")))
    )
    return all(
        _is_one_of(message_field(result, "tool_use_id"), own_call_ids | carried_ids)
        for result in (
            *parts_of(provider_fields.get("web_search_results")),
            *parts_of(provider_fields.get("tool_results")),
        )
    )


def _text_of_a_placeable_turn(
    message: Mapping[str, object],
    raw_thinking: Sequence[object],
    thinking_blocks: Sequence[object],
    carried_ids: frozenset[str],
) -> str | None:
    content: Final = message.get("content")
    provider_fields: Final = as_str_mapping(message.get("provider_specific_fields")) or {}
    if not (content is None or isinstance(content, str)) or content == EMPTY_TEXT_PLACEHOLDER:
        return None
    if provider_fields.get("compaction_blocks") or len(raw_thinking) != len(thinking_blocks):
        return None
    if provider_fields.get("text_length") != len(content or ""):
        return None
    return (content or "") if _results_answer_own_or_carried_calls(message, provider_fields, carried_ids) else None


def _placed_tool_groups(
    message: Mapping[str, object],
    tool_invokes: Sequence[_AnthropicToolInvokeItem],
    rename_tool_use_id: Callable[[str], str],
) -> tuple[tuple[tuple[_AnthropicToolInvokeItem, ...], _PlacedToolCall], ...] | None:
    placed: Final = _placed_tool_calls(message, rename_tool_use_id)
    groups: Final = _tool_groups(tool_invokes)
    if placed is None or groups is None or not all(_is_one_of(_block_id(group[0]), placed) for group in groups):
        return None
    if not any(message_field(group[0], "type") == "server_tool_use" for group in groups):
        return None
    return tuple((group, placed[str(_block_id(group[0]))]) for group in groups)


_PlacedGroup: TypeAlias = tuple[tuple[_AnthropicToolInvokeItem, ...], _PlacedToolCall]


class _PlacedEntry(NamedTuple):
    position: int
    width: int
    entry: _WrittenEntry


def _group_position(placed_group: _PlacedGroup) -> int:
    return placed_group[1].position


def _run_key(numbered: tuple[int, _PlacedGroup]) -> int:
    return numbered[1][1].position - numbered[0]


def _run_entries(run: Sequence[_PlacedGroup], kept_ids: frozenset[str]) -> tuple[_PlacedEntry, ...]:
    widths: Final = tuple(len(group) - 1 for group, _ in run)
    starts: Final = itertools.accumulate(widths, initial=run[-1][1].position + 1)
    calls: Final = tuple(
        _PlacedEntry(
            where.position,
            1,
            _WrittenEntry(
                where.text_before,
                where.text_before,
                (_as_assistant_block(group[0]),) if _block_id(group[0]) in kept_ids else (),
            ),
        )
        for group, where in run
    )
    results: Final = tuple(
        _PlacedEntry(start, width, _WrittenEntry(None, None, tuple(map(_as_assistant_block, group[1:]))))
        for (group, _), start, width in zip(run, starts, widths)
        if width
    )
    return (*calls, *results)


def _placed_tool_entries(placed_groups: Sequence[_PlacedGroup], kept_ids: frozenset[str]) -> tuple[_PlacedEntry, ...]:
    """
    Claude writes the server calls it runs at once back to back, then their results in the same order,
    so the results of each run of calls at consecutive positions follow that run.
    """
    numbered: Final = enumerate(sorted(placed_groups, key=_group_position))
    return tuple(
        itertools.chain.from_iterable(
            _run_entries(tuple(group for _, group in run), kept_ids)
            for _, run in itertools.groupby(numbered, key=_run_key)
        )
    )


def _server_tool_turn_in_written_order(
    message: Mapping[str, object],
    tool_invokes: Sequence[_AnthropicToolInvokeItem],
    replayed_tool_invokes: Sequence[_AnthropicToolInvokeItem],
    thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
    rename_tool_use_id: Callable[[str], str],
    carried_results: Sequence[AnthropicMessagesAssistantMessageValues],
) -> tuple[AnthropicMessagesAssistantMessageValues, ...] | None:
    """
    An unstreamed reply gives each tool call its block ``index``, and each server call and thinking block
    the length of the text written before it, so a turn goes back exactly as Claude wrote it, which a
    resumed answer needs. ``None`` when those leave any block's place open, as after a stream, or when the
    text no longer has the ``text_length`` the reply recorded, since a client or guardrail that edits it moves
    every cut. The results of an earlier reply's calls, which a resumed reply starts with, sit ahead of the
    blocks placed here.
    """
    raw_thinking: Final = as_object_list(with_forwarded_text_offsets(message, message.get("thinking_blocks"))) or []
    carried_ids: Final = _server_tool_result_ids(carried_results)
    text: Final = _text_of_a_placeable_turn(message, raw_thinking, thinking_blocks, carried_ids)
    placed_groups: Final = _placed_tool_groups(message, tool_invokes, rename_tool_use_id)
    if text is None or placed_groups is None:
        return None
    tool_entries: Final = (
        *((_PlacedEntry(0, len(carried_results), _WrittenEntry(None, None, ())),) if carried_results else ()),
        *_placed_tool_entries(placed_groups, _str_ids(map(_block_id, replayed_tool_invokes))),
    )
    thinking_offsets: Final = tuple(_text_offset(as_str_mapping(block)) for block in raw_thinking)
    free_entries: Final = sorted(
        (
            *(_WrittenEntry(offset, offset, (block,)) for offset, block in zip(thinking_offsets, thinking_blocks)),
            *_text_entries(
                text,
                (*thinking_offsets, *(where.text_before or 0 for _, where in placed_groups)),
                {"cache_control": message["cache_control"]} if "cache_control" in message else {},
            ),
        ),
        key=_written_before,
    )
    taken: Final = tuple(
        itertools.chain.from_iterable(range(placed.position, placed.position + placed.width) for placed in tool_entries)
    )
    if len(frozenset(taken)) != len(taken) or max(taken) >= len(taken) + len(free_entries):
        return None
    gaps: Final = sorted(frozenset(range(max(taken) + 1)) - frozenset(taken))
    if len(free_entries) < len(gaps):
        return None
    by_position: Final = MappingProxyType(
        {
            **{placed.position: placed.entry for placed in tool_entries},
            **dict(zip(gaps, free_entries)),
        }
    )
    written: Final = (
        *(by_position[position] for position in sorted(by_position)),
        *free_entries[len(gaps) :],
    )
    if not _agrees_with_recorded_text(written):
        return None
    return tuple(itertools.chain.from_iterable(entry.blocks for entry in written))


def _str_mappings_in(items: object) -> tuple[Mapping[str, object], ...]:
    try:
        validated: Final = _OBJECT_LIST.validate_python(items)
    except ValidationError:
        return ()
    return tuple(filter(None, map(as_str_mapping, validated)))


def _web_search_results_of(message: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    provider_specific_fields: Final = as_str_mapping(message.get("provider_specific_fields")) or {}
    return _str_mappings_in(provider_specific_fields.get("web_search_results"))


def _results_of_earlier_server_tool_uses(
    unanswered_ids: Container[object], server_tool_results: Sequence[Mapping[str, object]]
) -> tuple[Mapping[str, object], ...]:
    """
    Anthropic returns a hosted tool's result one response after its ``server_tool_use``
    when that call shared a response with a client tool, and rejects the history
    unless the later assistant turn sends the result back.
    """
    return tuple(
        result
        for result in server_tool_results
        if _is_server_tool_result(result)
        and isinstance(tool_use_id := result.get("tool_use_id"), str)
        and tool_use_id in unanswered_ids
    )


def _has_str_tool_ids(block: Mapping[str, object]) -> bool:
    return isinstance(block.get("id", ""), str) and isinstance(block.get("tool_use_id", ""), str)


_BACK_TO_BACK_JSON_OBJECTS: Final = re.compile(r"\}\s*\{")
_NO_SPLIT_TOOL_USE_IDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({})


class _AssistantToolCall(NamedTuple):
    message_index: int
    tool_id: str
    arguments: object


def _has_tool_calls(message: object) -> bool:
    if isinstance(message, dict) and "tool_calls" not in message:
        return False
    return bool(message_field(message, "tool_calls"))


def _assistant_tool_calls_of(message_index: int, message: object) -> tuple[_AssistantToolCall, ...]:
    if message_field(message, "role") != "assistant":
        return ()
    return tuple(
        _AssistantToolCall(message_index, tool_id, message_field(message_field(tool_call, "function"), "arguments"))
        for tool_call in parts_of(message_field(message, "tool_calls"))
        if isinstance(tool_id := message_field(tool_call, "id"), str)
    )


def _assistant_turn_indexes(messages: Sequence[object]) -> tuple[int, ...]:
    is_assistant: Final = tuple(message_field(message, "role") == "assistant" for message in messages)
    return tuple(
        itertools.accumulate(
            current and not previous for previous, current in itertools.pairwise((False, *is_assistant))
        )
    )


def split_tool_use_ids_per_message(
    messages: Sequence[object], object_count: Callable[[object], int], sanitize: Callable[[str], str], infix: str
) -> tuple[Mapping[str, tuple[str, ...]], ...]:
    """Per message, the extra tool use ids each tool call of its assistant turn splits into.

    Messages of one turn share one mapping, and a tool call id repeated inside a turn reuses its extra ids.
    Empty when no tool call in the history carries concatenated JSON argument objects.
    """
    calls: Final = tuple(
        itertools.chain.from_iterable(
            _assistant_tool_calls_of(index, message)
            for index, message in enumerate(messages)
            if _has_tool_calls(message)
        )
    )
    if all(object_count(call.arguments) == 1 for call in calls):
        return ()
    turns: Final = _assistant_turn_indexes(messages)
    largest_counts: Final = MappingProxyType(
        dict(sorted(((turns[call.message_index], call.tool_id), object_count(call.arguments)) for call in calls))
    )
    id_groups: Final = _split_tool_call_ids(
        tuple((tool_id, count) for (_, tool_id), count in largest_counts.items()), sanitize, infix
    )
    by_turn: Final = MappingProxyType(
        {
            turn: MappingProxyType(
                {
                    tool_id: tuple(sanitize(extra_id) for extra_id in extra_ids if extra_id)
                    for (_, tool_id), (_, *extra_ids) in group
                    if extra_ids
                }
            )
            for turn, group in itertools.groupby(
                zip(largest_counts, id_groups, strict=True), key=lambda pair: pair[0][0]
            )
        }
    )
    return tuple(by_turn.get(turn, _NO_SPLIT_TOOL_USE_IDS) for turn in turns)


def split_tool_use_ids_of_message(
    split_tool_use_ids_by_message: Sequence[Mapping[str, tuple[str, ...]]], message_index: int
) -> Mapping[str, tuple[str, ...]]:
    return split_tool_use_ids_by_message[message_index] if split_tool_use_ids_by_message else _NO_SPLIT_TOOL_USE_IDS


def concatenated_argument_object_count(arguments: object) -> int:
    if not isinstance(arguments, str) or _BACK_TO_BACK_JSON_OBJECTS.search(arguments) is None:
        return 1
    try:
        json.loads(arguments)
    except json.JSONDecodeError:
        return max(len(salvage_concatenated_tool_arguments(arguments)), 1)
    return 1


def _anthropic_tool_inputs(
    arguments: str | None, tool_name: str, tool_id: str, split_tool_use_ids: Mapping[str, tuple[str, ...]]
) -> tuple[tuple[str, object], ...]:
    try:
        return (
            (
                tool_id,
                parse_tool_call_arguments_object(arguments, tool_name=tool_name, context="Anthropic tool invoke"),
            ),
        )
    except ValueError:
        objects: Final = salvage_concatenated_tool_arguments(arguments) if isinstance(arguments, str) else ()
        tool_use_ids: Final = (tool_id, *split_tool_use_ids.get(tool_id, ()))
        if not objects or len(objects) > len(tool_use_ids):
            raise
        return tuple(zip(tool_use_ids, objects, strict=False))


def _reject_split_server_tool_call(tool_inputs: Sequence[object], tool_name: str) -> None:
    if len(tool_inputs) != 1:
        raise ValueError(
            f"Server tool call '{tool_name}' carries {len(tool_inputs)} concatenated JSON argument objects"
        )


def _anthropic_tool_results_for_split_ids(
    tool_result: AnthropicMessagesToolResultParam, split_ids: Sequence[str]
) -> tuple[AnthropicMessagesToolResultParam, ...]:
    shared: Final = {key: value for key, value in tool_result.items() if key != "cache_control"}
    return tuple(
        cast(  # cast-ok: a TypedDict rebuilt without one optional key is a plain dict to the type checker
            AnthropicMessagesToolResultParam, {**shared, "tool_use_id": split_id}
        )
        for split_id in split_ids
    )


_PROGRAMMATIC_TOOL_CALLER: Final = TypeAdapter(CodeExecutionToolCaller)


def _programmatic_tool_caller(tool_call: object) -> CodeExecutionToolCaller | None:
    try:
        return _PROGRAMMATIC_TOOL_CALLER.validate_python(message_field(tool_call, "caller"))
    except ValidationError:
        return None


def _anthropic_tool_use(
    tool_use_id: str, tool_name: str, tool_input: object, caller: CodeExecutionToolCaller | None
) -> AnthropicMessagesToolUseParam:
    if caller is None:
        return AnthropicMessagesToolUseParam(type="tool_use", id=tool_use_id, name=tool_name, input=tool_input)
    return AnthropicMessagesToolUseParam(
        type="tool_use", id=tool_use_id, name=tool_name, input=tool_input, caller=caller
    )


_TOOL_USE_BLOCK: Final = TypeAdapter(AnthropicMessagesToolUseParam)


def _assistant_blocks(messages: Iterable[AllAnthropicPassThroughMessageValues]) -> Iterator[object]:
    for message in messages:
        if message["role"] == "assistant":
            yield from parts_of(message["content"])


def _server_tool_use_ids(blocks: Iterable[object]) -> frozenset[str]:
    return frozenset(
        block_id
        for block in blocks
        if message_field(block, "type") == "server_tool_use" and isinstance(block_id := message_field(block, "id"), str)
    )


def _server_tool_result_ids(blocks: Iterable[object]) -> frozenset[str]:
    return frozenset(
        tool_use_id
        for block in blocks
        if isinstance(block_type := message_field(block, "type"), str)
        and block_type.endswith("_tool_result")
        and isinstance(tool_use_id := message_field(block, "tool_use_id"), str)
    )


def _as_assistant_block(block: _AnthropicToolInvokeItem) -> AnthropicMessagesAssistantMessageValues:
    return cast(AnthropicMessagesAssistantMessageValues, block)


def _server_tool_mention(block: object) -> tuple[str, bool] | None:
    block_type: Final = message_field(block, "type")
    if block_type == "server_tool_use":
        block_id: Final = message_field(block, "id")
        return (block_id, False) if isinstance(block_id, str) else None
    if not isinstance(block_type, str) or not block_type.endswith("_tool_result"):
        return None
    tool_use_id: Final = message_field(block, "tool_use_id")
    return (tool_use_id, True) if isinstance(tool_use_id, str) else None


def _awaits_server_tool_result(
    tool_use_id: object, unanswered_in_earlier_messages: Container[object], pending_blocks: Sequence[object]
) -> bool:
    mentions: Final = filter(None, map(_server_tool_mention, reversed(pending_blocks)))
    return next(
        (not is_result for mentioned_id, is_result in mentions if mentioned_id == tool_use_id),
        tool_use_id in unanswered_in_earlier_messages,
    )


def _carried_server_tool_results(
    tool_results: object,
    tool_calls: Sequence[ChatCompletionAssistantToolCall] | None,
    unanswered_in_earlier_messages: Container[object],
    pending_blocks: Sequence[object],
    own_blocks: Iterable[object],
) -> tuple[AnthropicMessagesAssistantMessageValues, ...]:
    own_tool_call_ids: Final = frozenset(message_field(tool_call, "id") for tool_call in tool_calls or ())
    results: Final = tuple(
        dict(result)
        for result in map(as_str_mapping, parts_of(tool_results))
        if result is not None
        and isinstance(result.get("tool_use_id"), str)
        and result.get("tool_use_id") not in own_tool_call_ids
    )
    if not results:
        return ()
    answered_in_own_blocks: Final = _server_tool_result_ids(own_blocks)
    return tuple(
        _as_assistant_block(result)
        for result in results
        if (tool_use_id := result.get("tool_use_id")) not in answered_in_own_blocks
        and _awaits_server_tool_result(tool_use_id, unanswered_in_earlier_messages, pending_blocks)
    )


def _code_execution_caller_id(block: object) -> str | None:
    caller: Final = message_field(block, "caller") if message_field(block, "type") == "tool_use" else None
    tool_id: Final = message_field(caller, "tool_id")
    return tool_id if isinstance(tool_id, str) else None


def awaits_code_execution_result(messages: Iterable[AllAnthropicPassThroughMessageValues]) -> bool:
    blocks: Final = tuple(_assistant_blocks(messages))
    caller_ids: Final = frozenset(tool_id for tool_id in map(_code_execution_caller_id, blocks) if tool_id is not None)
    return bool(caller_ids - _server_tool_result_ids(blocks))


def replayed_container_id(messages: Sequence[object]) -> str | None:
    last_assistant_message: Final = next(
        (message for message in reversed(messages) if message_field(message, "role") == "assistant"), None
    )
    container: Final = message_field(message_field(last_assistant_message, "provider_specific_fields"), "container")
    container_id: Final = message_field(container, "id")
    return container_id if isinstance(container_id, str) else None


def _has_unknown_caller(block: object, server_tool_use_ids: frozenset[object]) -> bool:
    caller: Final = message_field(block, "caller")
    return (
        message_field(block, "type") == "tool_use"
        and caller is not None
        and message_field(caller, "tool_id") not in server_tool_use_ids
    )


def _with_known_caller(
    block: AnthropicMessagesAssistantMessageValues, server_tool_use_ids: frozenset[object]
) -> AnthropicMessagesAssistantMessageValues:
    if block["type"] != "tool_use" or not _has_unknown_caller(block, server_tool_use_ids):
        return block
    return _TOOL_USE_BLOCK.validate_python({key: value for key, value in block.items() if key != "caller"})


def _with_known_tool_callers(
    message: AllAnthropicPassThroughMessageValues, server_tool_use_ids: frozenset[object]
) -> AllAnthropicPassThroughMessageValues:
    if message["role"] != "assistant" or isinstance(message["content"], str):
        return message
    blocks: Final = tuple(message["content"])
    if not any(_has_unknown_caller(block, server_tool_use_ids) for block in blocks):
        return message
    return AnthopicMessagesAssistantMessageParam(
        role="assistant", content=[_with_known_caller(block, server_tool_use_ids) for block in blocks]
    )


def convert_to_anthropic_tool_invoke(
    tool_calls: Sequence[ChatCompletionAssistantToolCall],
    web_search_results: object = None,
    tool_results: object = None,
    answered_tool_ids: Container[str] = frozenset(),
    server_tool_call_ids: Container[str] = frozenset(),
    split_tool_use_ids: Mapping[str, tuple[str, ...]] = _NO_SPLIT_TOOL_USE_IDS,
    rename_tool_use_id: Callable[[str], str] = sanitize_anthropic_tool_use_id,
) -> list[_AnthropicToolInvokeItem]:
    """
    OpenAI tool invokes:
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_abc123",
          "type": "function",
          "function": {
            "name": "get_current_weather",
            "arguments": "{\n\"location\": \"Boston, MA\"\n}"
          }
        }
      ]
    },
    """

    """
    Anthropic tool invokes:
    {
      "role": "assistant",
      "content": [
        {
          "type": "text",
          "text": "<thinking>To answer this question, I will: 1. Use the get_weather tool to get the current weather in San Francisco. 2. Use the get_time tool to get the current time in the America/Los_Angeles timezone, which covers San Francisco, CA.</thinking>"
        },
        {
          "type": "tool_use",
          "id": "toolu_01A09q90qw90lq917835lq9",
          "name": "get_weather",
          "input": {"location": "San Francisco, CA"}
        }
      ]
    }

    For server-side tools (web_search), we need to reconstruct:
    - server_tool_use blocks (id starts with "srvtoolu_")
    - web_search_tool_result blocks (from provider_specific_fields)

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    """
    anthropic_tool_invoke: Final[list[AnthropicMessagesToolUseParam | dict[str, object]]] = []

    for tool in tool_calls:
        if get_attribute_or_key(tool, "type") != "function":
            continue

        tool_id = cast(str, get_attribute_or_key(tool, "id"))
        tool_name = cast(
            str,
            get_attribute_or_key(get_attribute_or_key(tool, "function"), "name"),
        )
        tool_inputs = _anthropic_tool_inputs(
            get_attribute_or_key(get_attribute_or_key(tool, "function"), "arguments"),
            tool_name,
            tool_id,
            split_tool_use_ids,
        )

        server_tool_result = (
            None
            if tool_id in answered_tool_ids
            else find_anthropic_server_tool_result(tool_id, web_search_results, tool_results)
        )
        if server_tool_result is not None:
            _reject_split_server_tool_call(tool_inputs, tool_name)
            anthropic_tool_invoke.append(
                {
                    "type": "server_tool_use",
                    "id": tool_id,
                    "name": tool_name,
                    "input": tool_inputs[0][1],
                }
            )
            anthropic_tool_invoke.append(server_tool_result)
        elif is_anthropic_tool_search_use(tool_id, tool_name) and tool_id not in answered_tool_ids:
            continue
        elif (
            tool_id in server_tool_call_ids or is_anthropic_server_tool_use(tool_id)
        ) and tool_id not in answered_tool_ids:
            _reject_split_server_tool_call(tool_inputs, tool_name)
            anthropic_tool_invoke.append(
                {
                    "type": "server_tool_use",
                    "id": tool_id,
                    "name": tool_name,
                    "input": tool_inputs[0][1],
                }
            )
        else:
            _tool_use_params = [
                _anthropic_tool_use(
                    rename_tool_use_id(tool_use_id), tool_name, tool_input, _programmatic_tool_caller(tool)
                )
                for tool_use_id, tool_input in tool_inputs
            ]

            _content_element = add_cache_control_to_content(
                anthropic_content_element=_tool_use_params[-1],
                original_content_element=dict(tool),
            )

            if "cache_control" in _content_element:
                _tool_use_params[-1]["cache_control"] = _content_element["cache_control"]

            anthropic_tool_invoke.extend(_tool_use_params)

    return anthropic_tool_invoke


def add_cache_control_to_content(
    anthropic_content_element: dict
    | AnthropicMessagesImageParam
    | AnthropicMessagesTextParam
    | AnthropicMessagesDocumentParam
    | AnthropicMessagesToolUseParam
    | ChatCompletionThinkingBlock,
    original_content_element: Mapping[str, object] | AllMessageValues | ChatCompletionFileObject,
):
    cache_control_param: Final = original_content_element.get("cache_control")
    if cache_control_param is not None and isinstance(cache_control_param, dict):
        transformed_param: Final = ChatCompletionCachedContent(**cache_control_param)

        anthropic_content_element["cache_control"] = transformed_param

    return anthropic_content_element


def anthropic_content_element_factory(
    image_chunk: GenericImageParsingChunk,
) -> AnthropicMessagesImageParam | AnthropicMessagesDocumentParam:
    if is_pdf_media_type(image_chunk["media_type"]):
        _anthropic_content_element: AnthropicMessagesDocumentParam | AnthropicMessagesImageParam = (
            AnthropicMessagesDocumentParam(
                type="document",
                source=AnthropicContentParamSource(
                    type="base64",
                    media_type="application/pdf",
                    data=image_chunk["data"],
                ),
            )
        )
    else:
        _anthropic_content_element = AnthropicMessagesImageParam(
            type="image",
            source=AnthropicContentParamSource(
                type="base64",
                media_type=image_chunk["media_type"],
                data=image_chunk["data"],
            ),
        )

    return _anthropic_content_element


def select_anthropic_content_block_type_for_file(
    format: str,
) -> Literal["document", "image", "container_upload"]:
    if format == "application/pdf" or format == "text/plain":
        return "document"
    elif format in ["image/jpeg", "image/png", "image/gif", "image/webp"]:
        return "image"
    else:
        return "container_upload"


def anthropic_infer_file_id_content_type(
    file_id: str,
) -> Literal["document_url", "container_upload"]:
    """
    Use when 'format' not provided.

    - URL's - assume are document_url
    - Else - assume is container_upload
    """
    if file_id.startswith("http") or file_id.startswith("https"):
        return "document_url"
    else:
        return "container_upload"


def _anthropic_file_id_block_type(
    file_id: str, format: str | None
) -> Literal["document", "image", "document_url", "container_upload"]:
    return (
        select_anthropic_content_block_type_for_file(format)
        if format
        else anthropic_infer_file_id_content_type(file_id)
    )


def becomes_anthropic_container_upload(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    file: Final = as_str_mapping(fields.get("file")) if fields is not None and fields.get("type") == "file" else None
    file_id: Final = file.get("file_id") if file is not None and not file.get("file_data") else None
    if file is None or not isinstance(file_id, str) or not file_id:
        return False
    format: Final = file.get("format", get_format_from_file_id(file_id))
    return _anthropic_file_id_block_type(file_id, format if isinstance(format, str) else None) == "container_upload"


def anthropic_process_openai_file_message(
    message: ChatCompletionFileObject,
) -> AnthropicMessagesDocumentParam | AnthropicMessagesImageParam | AnthropicMessagesContainerUploadParam:
    file_message: Final = message
    file_sub: Final = file_message.get("file")
    if file_sub is None:
        raise litellm.BadRequestError(
            message="Content block has type='file' but is missing the required 'file' field",
            model=None,
            llm_provider="anthropic",
        )
    file_data: Final = file_sub.get("file_data")
    file_id: Final = file_sub.get("file_id")
    format: Final = file_sub.get("format")
    if file_data:
        image_chunk: Final = convert_to_anthropic_image_obj(
            openai_image_url=file_data,
            format=format,
        )
        anthropic_document_param: Final = AnthropicMessagesDocumentParam(
            type="document",
            source=AnthropicContentParamSource(
                type="base64",
                media_type=image_chunk["media_type"],
                data=image_chunk["data"],
            ),
        )
        return anthropic_document_param
    elif file_id:
        content_block_type: Final = _anthropic_file_id_block_type(file_id, format)
        return_block_param: (
            AnthropicMessagesDocumentParam | AnthropicMessagesImageParam | AnthropicMessagesContainerUploadParam | None
        ) = None
        if content_block_type == "document":
            return_block_param = AnthropicMessagesDocumentParam(
                type="document",
                source=AnthropicContentParamSourceFileId(
                    type="file",
                    file_id=file_id,
                ),
            )
        elif content_block_type == "document_url":
            return_block_param = AnthropicMessagesDocumentParam(
                type="document",
                source=AnthropicContentParamSourceUrl(
                    type="url",
                    url=file_id,
                ),
            )
        elif content_block_type == "image":
            return_block_param = AnthropicMessagesImageParam(
                type="image",
                source=AnthropicContentParamSourceFileId(
                    type="file",
                    file_id=file_id,
                ),
            )
        elif content_block_type == "container_upload":
            return_block_param = AnthropicMessagesContainerUploadParam(type="container_upload", file_id=file_id)

        if return_block_param is None:
            raise Exception(f"Unable to parse anthropic file message: {message}")
        return return_block_param
    raise Exception(f"Either file_data or file_id must be present in the file message: {message}")


_S3_MIME_SUBTYPE_FORMATS: Final = MappingProxyType(
    {"jpg": "jpeg", "quicktime": "mov", "x-matroska": "mkv", "x-flv": "flv", "x-ms-wmv": "wmv", "3gpp": "3gp"}
)
_CONVERSE_VIDEO_FORMAT_NAMES: Final = MappingProxyType({"3gp": "three_gp"})
EMPTY_TEXT_PLACEHOLDER: Final = "[System: Empty message content sanitised to satisfy protocol]"


def _dict_block(block: object) -> Mapping[str, object] | None:
    if not isinstance(block, dict):
        return None
    return cast(Mapping[str, object], block)  # cast-ok: narrowed by isinstance; the converters only read dict blocks


def _is_empty_text_block(block: object) -> bool:
    match _dict_block(block):
        case {"type": "text", "text": str() as text}:
            return not text.strip()
        case {"type": "text"}:
            return True
        case _:
            return False


def carries_empty_text(message: object) -> bool:
    if message_field(message, "role") not in ("user", "assistant"):
        return False
    content: Final = message_field(message, "content")
    if isinstance(content, str):
        return not content.strip()
    blocks: Final = parts_of(content)
    return isinstance(content, list) and any(map(_is_empty_text_block, blocks))


_CONVERSE_ASSISTANT_NON_TEXT_FIELDS: Final = ("tool_calls", "thinking_blocks")


def _is_typed_block(block: object) -> bool:
    match _dict_block(block):
        case {"type": "text", "text": str()}:
            return True
        case {"type": "text"}:
            return False
        case {"type": _}:
            return True
        case _:
            return False


def _converse_reads_content(message: Mapping[str, object]) -> bool:
    return bool(message.get("content")) or any(message.get(field) for field in _CONVERSE_ASSISTANT_NON_TEXT_FIELDS)


def _assistant_turn_as_converse_sends_it(message: Mapping[str, object]) -> Mapping[str, object] | None:
    if message.get("role") != "assistant" or (message.get("content") and not carries_empty_text(message)):
        return message
    if litellm.modify_params is not False and all(map(_is_typed_block, parts_of(message.get("content")))):
        continued: Final = get_assistant_message_block_or_continue_message(
            cast(ChatCompletionAssistantMessage, message)  # cast-ok: role checked above, the helper reads only content
        )
        return continued if _converse_reads_content(continued) else None
    kept: Final = tuple(block for block in parts_of(message.get("content")) if not _is_empty_text_block(block))
    trimmed: Final = {**message, "content": list(kept) or None}
    return trimmed if _converse_reads_content(trimmed) else None


_CONVERSE_USER_BLOCK_ROLES: Final = frozenset({"user", "tool"})


def _role_runs_as_converse_sends_them(
    messages: Sequence[Mapping[str, object]],
) -> tuple[tuple[object, tuple[Mapping[str, object], ...]], ...]:
    runs: Final = itertools.groupby(messages, key=lambda message: message.get("role"))
    sent_runs: Final = (
        (role, tuple(turn for turn in map(_assistant_turn_as_converse_sends_it, run) if turn is not None))
        for role, run in runs
    )
    return tuple((role, turns) for role, turns in sent_runs if turns)


def _continue_turn_between(previous_role: object, role: object) -> tuple[Mapping[str, object], ...]:
    if litellm.modify_params is True and {previous_role, role} <= _CONVERSE_USER_BLOCK_ROLES:
        return (DEFAULT_ASSISTANT_CONTINUE_MESSAGE,)
    return ()


def _needs_user_continue_turn(message: Mapping[str, object]) -> bool:
    return message.get("role") == "assistant" and not message.get("prefix")


def _with_user_continue_turns(
    messages: Sequence[Mapping[str, object]], user_continue_message: ChatCompletionUserMessage | None
) -> tuple[Mapping[str, object], ...]:
    first: Final = next((index for index, message in enumerate(messages) if not _is_system_message(message)), None)
    if not continues_empty_user_turns(user_continue_message) or first is None:
        return tuple(messages)
    continue_message: Final = user_continue_message or DEFAULT_USER_CONTINUE_MESSAGE
    leading: Final = (continue_message,) if _needs_user_continue_turn(messages[first]) else ()
    trailing: Final = (continue_message,) if _needs_user_continue_turn(messages[-1]) else ()
    return (*messages[:first], *leading, *messages[first:], *trailing)


def assistant_turns_as_converse_sends_them(
    messages: Sequence[Mapping[str, object]], user_continue_message: ChatCompletionUserMessage | None
) -> tuple[Mapping[str, object], ...]:
    runs: Final = _role_runs_as_converse_sends_them(_with_user_continue_turns(messages, user_continue_message))
    return tuple(
        itertools.chain.from_iterable(
            (*_continue_turn_between(previous_role, role), *turns)
            for (previous_role, _), (role, turns) in itertools.pairwise(((None, ()), *runs))
        )
    )


def _is_user_turn(message: Mapping[str, object]) -> bool:
    return message.get("role") == "user"


def _user_turn_as_converse_sends_it(
    message: Mapping[str, object], user_continue_message: ChatCompletionUserMessage | None
) -> Mapping[str, object] | None:
    if not _is_user_turn(message) or not (is_empty_user_message(message) or carries_empty_text(message)):
        return message
    sent: Final = get_user_message_block_or_continue_message(
        cast(ChatCompletionUserMessage, copy.deepcopy(dict(message))),  # cast-ok: a user turn, checked above
        user_continue_message,
    )
    return sent if sent.get("content") else None


def user_turns_as_converse_sends_them(
    messages: Sequence[Mapping[str, object]],
    user_continue_message: ChatCompletionUserMessage | None,
    rejects_assistant_prefill: bool,
) -> tuple[Mapping[str, object], ...]:
    tail_start: Final = len(messages) - sum(1 for _ in itertools.takewhile(_is_user_turn, reversed(messages)))
    sends_placeholder_turn: Final = (
        rejects_assistant_prefill
        and not continues_empty_user_turns(user_continue_message)
        and 0 < tail_start < len(messages)
        and messages[tail_start - 1].get("role") == "assistant"
        and all(map(is_empty_user_message, messages[tail_start:]))
    )
    leading_turns: Final = messages[:tail_start] if sends_placeholder_turn else messages
    sent_turns: Final = (_user_turn_as_converse_sends_it(message, user_continue_message) for message in leading_turns)
    kept_turns: Final = tuple(turn for turn in sent_turns if turn is not None)
    if not sends_placeholder_turn:
        return kept_turns
    return (*kept_turns, _placeholder_user_turn(messages[tail_start:]))


def _placeholder_user_turn(trailing_messages: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    marked: Final = _first_cache_marked(trailing_messages)
    if marked is None:
        return {"role": "user", "content": EMPTY_TEXT_PLACEHOLDER}
    placeholder_block: Final = {
        "type": "text",
        "text": EMPTY_TEXT_PLACEHOLDER,
        "cache_control": message_field(marked, "cache_control"),
    }
    return {"role": "user", "content": [placeholder_block]}


def _with_placeholder_text(block: object) -> object:
    fields: Final = _dict_block(block)
    if fields is None or not _is_empty_text_block(fields):
        return block
    return {**fields, "text": EMPTY_TEXT_PLACEHOLDER}


def _survives_assistant_conversion(block: object) -> bool:
    """Whether ``anthropic_messages_pt`` keeps this list-content block of an assistant turn.

    Mirrors the assistant converter: a ``thinking`` / ``redacted_thinking`` block is kept
    unless it is unsignable (a signed block is kept even with empty text), and
    ``server_tool_use`` and ``*_tool_result`` blocks pass through. A redacted block with
    blank data is dropped under ``drop_params``, which is not known here, so it never counts.
    """
    fields: Final = _dict_block(block)
    if fields is None:
        return False
    if (thinking_block := _as_thinking_block(fields)) is not None:
        return not (is_unsignable_thinking_block(thinking_block) or has_blank_redacted_data(thinking_block))
    match fields:
        case {"type": "server_tool_use"}:
            return True
        case {"type": str() as block_type}:
            return block_type.endswith("_tool_result")
        case _:
            return False


def _tool_call_survives_conversion(tool_call: object) -> bool:
    """Whether ``convert_to_anthropic_tool_invoke`` can emit a block for this tool call.

    Non-function calls are skipped there, and a tool search call is dropped when its
    result is not replayed, which depends on the rest of the conversation, so neither counts.
    """
    if message_field(tool_call, "type") != "function":
        return False
    match message_field(tool_call, "id"), message_field(message_field(tool_call, "function"), "name"):
        case (str() as tool_id, str() as tool_name):
            return not is_anthropic_tool_search_use(tool_id, tool_name)
        case _:
            return True


def _replays_a_server_tool_call(messages: Sequence[AllMessageValues], index: int) -> bool:
    """
    Whether any server call of this message goes back: one that ran, or an unrun one that ``_paused_turn_replay``
    keeps because the message is the last one or its continuation answers it.
    """
    own_ids: Final = _server_tool_call_ids(messages[index])
    if not own_ids or index == len(messages) - 1:
        return bool(own_ids)
    provider_specific_fields: Final = as_str_mapping(message_field(messages[index], "provider_specific_fields")) or {}
    ran_ids: Final = _server_tool_result_ids(
        (
            *_str_mappings_in(provider_specific_fields.get("web_search_results")),
            *_str_mappings_in(provider_specific_fields.get("tool_results")),
        )
    )
    continued_ids: Final = _server_tool_calls_answered_by_the_continuation(messages, index, _callers_tool_use_id)
    return not own_ids.isdisjoint(ran_ids | continued_ids)


def _carries_non_text_content(message: AllMessageValues, *, replays_a_server_tool_call: bool) -> bool:
    if any(_tool_call_survives_conversion(tool_call) for tool_call in parts_of(message_field(message, "tool_calls"))):
        return True
    if replays_a_server_tool_call:
        return True
    content: Final = message_field(message, "content")
    blocks: Final = parts_of(content)
    return isinstance(content, list) and any(_survives_assistant_conversion(block) for block in blocks)


def _with_content(message: AllMessageValues, content: object, action: str) -> AllMessageValues:
    sanitized: Final = cast(AllMessageValues, {**message, "content": content})
    verbose_logger.debug("_sanitize_empty_text_content: %s in %s message", action, message_field(message, "role"))
    return sanitized


def _sanitize_empty_text_content(
    message: AllMessageValues,
    *,
    replays_a_server_tool_call: bool,
) -> AllMessageValues:
    """
    Case C: Sanitize empty text content

    Anthropic rejects empty text blocks, so empty or whitespace-only text must never be
    forwarded verbatim. What replaces it depends on what else the turn carries.

    Assistant turns that already carry substantive content (``tool_calls``, or non-text
    blocks such as ``server_tool_use``) get the empty text dropped. Anthropic accepts an
    assistant turn whose content is just ``tool_use``, so there is nothing to substitute, and
    substituting anyway leaks a protocol diagnostic into the conversation as though the
    assistant had said it, which the model then echoes on later turns.

    Every other empty turn would otherwise end up with no content at all, which Anthropic
    also rejects, so the placeholder is still substituted there.

    Returns:
        The message with sanitized content if needed, otherwise the original message
    """
    if not carries_empty_text(message):
        return message

    content: Final = message_field(message, "content")
    drop_empty_text: Final = message_field(message, "role") == "assistant" and _carries_non_text_content(
        message, replays_a_server_tool_call=replays_a_server_tool_call
    )

    if isinstance(content, str):
        if drop_empty_text:
            return _with_content(message, None, "Dropped empty text content")
        return _with_content(message, EMPTY_TEXT_PLACEHOLDER, "Replaced empty text content")

    blocks: Final = parts_of(content)
    if drop_empty_text:
        kept: Final = [block for block in blocks if not _is_empty_text_block(block)]
        return _with_content(message, kept, "Dropped empty text block(s)")

    rewritten: Final = [_with_placeholder_text(block) for block in blocks]
    return _with_content(message, rewritten, "Replaced empty text block(s)")


def _add_missing_tool_results(
    current_message: AllMessageValues,
    messages: Sequence[AllMessageValues],
    current_index: int,
) -> tuple[list[AllMessageValues], int]:
    """
    Case A: Missing tool_result for tool_use (orphaned tool calls)
    - If an assistant message has tool_calls but no corresponding tool result follows,
      add a dummy tool result message indicating the user did not provide the result.

    Returns:
        A tuple of:
        - List containing the assistant message, followed by existing tool results,
          followed by any dummy tool results needed
        - Number of original messages consumed (to adjust iteration index)
    """
    result_messages: Final[list[AllMessageValues]] = []
    tool_calls: Final = current_message.get("tool_calls")

    if not tool_calls or len(cast(list, tool_calls)) == 0:
        return ([current_message], 0)

    # Collect all tool_call_ids from this assistant message
    expected_tool_call_ids: Final = set()
    for tool_call in cast(list, tool_calls):
        tool_call_id = None
        if isinstance(tool_call, dict):
            tool_call_id = tool_call.get("id")
        else:
            tool_call_id = getattr(tool_call, "id", None)
        if tool_call_id:
            expected_tool_call_ids.add(tool_call_id)

    # Collect actual tool result messages that follow this assistant message
    found_tool_call_ids: Final = set()
    actual_tool_results: Final[list[AllMessageValues]] = []
    j = current_index + 1

    while j < len(messages):
        next_msg = messages[j]
        next_role = next_msg.get("role")

        if next_role == "assistant":
            break

        if next_role in ["tool", "function"]:
            tool_call_id = next_msg.get("tool_call_id")
            if tool_call_id and tool_call_id in expected_tool_call_ids:
                found_tool_call_ids.add(tool_call_id)
                actual_tool_results.append(next_msg)

        j += 1

    # Find missing tool results
    missing_tool_call_ids: Final = expected_tool_call_ids - found_tool_call_ids

    if missing_tool_call_ids:
        verbose_logger.debug(
            "_add_missing_tool_results: Found %s orphaned tool calls. Adding dummy tool results.",
            len(missing_tool_call_ids),
        )

        result_messages.append(current_message)

        # Add existing tool results FIRST
        result_messages.extend(actual_tool_results)

        # Then add dummy tool results for missing ones
        for tool_call_id in missing_tool_call_ids:
            tool_name = "unknown_tool"
            for tool_call in cast(list, tool_calls):
                tc_id = None
                if isinstance(tool_call, dict):
                    tc_id = tool_call.get("id")
                else:
                    tc_id = getattr(tool_call, "id", None)

                if tc_id == tool_call_id:
                    if isinstance(tool_call, dict):
                        function = tool_call.get("function", {})
                        if isinstance(function, dict):
                            tool_name = function.get("name", "unknown_tool")
                        else:
                            tool_name = getattr(function, "name", "unknown_tool")
                    else:
                        function = attribute_or_none(tool_call, "function")
                        if function:
                            tool_name = getattr(function, "name", "unknown_tool")
                    break

            dummy_tool_result: ChatCompletionToolMessage = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": f"[System: Tool execution skipped/interrupted by user. No result provided for tool '{tool_name}'.]",
            }
            result_messages.append(dummy_tool_result)

        # Return the messages and the number of original messages to skip
        return (result_messages, len(actual_tool_results))

    return ([current_message], 0)


def _is_orphaned_tool_result(
    current_message: AllMessageValues,
    latest_assistant_tool_call_ids: frozenset[object],
) -> bool:
    """
    Case B: Orphaned tool_result (unexpected result)
    - Check if a tool message references a tool_call_id that doesn't exist in the previous
      assistant message.

    Returns:
        True if this is an orphaned tool result that should be removed, False otherwise
    """
    if current_message.get("role") not in ["tool", "function"]:
        return False

    tool_call_id: Final = current_message.get("tool_call_id")

    if not tool_call_id:
        return False

    if latest_assistant_tool_call_ids and tool_call_id in latest_assistant_tool_call_ids:
        return False

    verbose_logger.debug("_is_orphaned_tool_result: Found orphaned tool result with redacted tool_call_id")
    return True


def _tool_call_id(tool_call: object) -> object:
    return tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)


def _tool_call_ids_of_the_latest_assistant(
    latest_ids: frozenset[object], message: AllMessageValues
) -> frozenset[object]:
    if message.get("role") != "assistant":
        return latest_ids
    tool_calls: Final = message.get("tool_calls") or ()
    return frozenset(
        tool_call_id for tool_call_id in map(_tool_call_id, cast(Iterable[object], tool_calls)) if tool_call_id
    )


def _declared_tool_call_ids(message: Mapping[str, object]) -> frozenset[str]:
    tool_calls: Final = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return frozenset()
    return frozenset(
        str(tool_call["id"]) for tool_call in tool_calls if isinstance(tool_call, Mapping) and tool_call.get("id")
    )


def group_tool_exchanges(messages: Sequence[Mapping[str, object]]) -> tuple[tuple[int, ...], ...]:
    """Group message indices into tool exchanges: an assistant row that made
    tool calls, together with the tool rows answering the ids it declared.

    Membership is by ``tool_call_id`` ownership rather than adjacency, so a tool
    row belonging to some other call opens its own group instead of being swept
    into the exchange it happens to sit next to. Every other row is its own
    group. Groups stay contiguous and in order, so a caller can convert or
    protect them without reordering the conversation.

    Callers need this because an assistant row and the tool rows answering it
    are only well-formed together: ``sanitize_messages_for_tool_calling`` reads
    an assistant row whose results are missing as an orphaned tool call, and
    a tool row whose call is missing as an orphaned result.
    """
    return tuple(_iter_tool_exchange_groups(messages))


def _iter_tool_exchange_groups(messages: Sequence[Mapping[str, object]]) -> Iterator[tuple[int, ...]]:
    index = 0
    while index < len(messages):
        declared = _declared_tool_call_ids(messages[index])
        end = index + 1
        while (
            declared
            and end < len(messages)
            and messages[end].get("role") in ("tool", "function")
            and str(messages[end].get("tool_call_id")) in declared
        ):
            end += 1
        yield tuple(range(index, end))
        index = end


def sanitize_messages_for_tool_calling(
    messages: list[AllMessageValues],
    *,
    keeps_trailing_tool_calls: bool = False,
) -> list[AllMessageValues]:
    """
    Sanitize messages for tool calling to handle common issues when modify_params=True:

    Case A: Missing tool_result for tool_use (orphaned tool calls)
    - If an assistant message has tool_calls but no corresponding tool result follows,
      add a dummy tool result message indicating the user did not provide the result.

    Case B: Orphaned tool_result (unexpected result)
    - If a tool message references a tool_call_id that doesn't exist in the previous
      assistant message, remove that tool message.

    Case C: Empty text content
    - Replace empty or whitespace-only text content with a placeholder message.

    Case D: Duplicate tool_result for same tool_use (duplicate results)
    - If multiple tool messages reference the same tool_call_id, keep only the last
      occurrence. Anthropic requires exactly one tool_result per tool_use and rejects
      with: "each tool_use must have a single result".

    This function operates on OpenAI format messages before they are converted to
    provider-specific formats.
    """
    if not litellm.modify_params:
        return messages
    sanitized_messages: Final = _pair_tool_calls_with_results(
        messages, keeps_trailing_tool_calls=keeps_trailing_tool_calls
    )

    # Case D: Deduplicate tool results with the same tool_call_id.
    # Anthropic requires exactly one tool_result per tool_use. Session history
    # (e.g. from conversation resume) can contain duplicate tool_result messages
    # for the same tool_call_id. Keep only the last occurrence *within each
    # contiguous block of tool results following an assistant message*. This
    # avoids dropping results from earlier turns if a tool_call_id is reused.
    #
    # NOTE: This intentionally keeps the *last* occurrence (most complete for
    # session-resume duplicates), unlike _deduplicate_bedrock_content_blocks
    # which keeps the *first*. The Bedrock case handles provider-side content
    # block duplication where the first is authoritative; here the duplicate
    # arises from history replay where the last entry is the final state.
    duplicates_to_remove: Final[set[int]] = set()
    seen_in_block: dict[str, int] = {}  # tool_call_id -> index (reset per block)
    for idx, msg in enumerate(sanitized_messages):
        role = msg.get("role")
        tcid = msg.get("tool_call_id") if role in ["tool", "function"] else None
        if tcid and isinstance(tcid, str):
            if tcid in seen_in_block:
                # Mark the earlier occurrence for removal (keep latest)
                duplicates_to_remove.add(seen_in_block[tcid])
                verbose_logger.warning(
                    "sanitize_messages_for_tool_calling: dropping duplicate "
                    "tool_result with tool_call_id=%s. This may indicate "
                    "duplicate tool messages in conversation history.",
                    tcid,
                )
            seen_in_block[tcid] = idx
        elif role not in ("tool", "function"):
            # Non-tool message (user, assistant, system) marks a
            # conversational-turn boundary — reset tracking.
            # Tool/function messages with no tool_call_id are malformed;
            # they should NOT reset the block because they don't represent
            # a turn boundary and would mask real within-block duplicates.
            seen_in_block = {}

    return [msg for idx, msg in enumerate(sanitized_messages) if idx not in duplicates_to_remove]


def _pair_tool_calls_with_results(
    messages: Sequence[AllMessageValues], *, keeps_trailing_tool_calls: bool = False
) -> tuple[AllMessageValues, ...]:
    latest_assistant_tool_call_ids: Final = tuple(
        itertools.accumulate(messages, _tool_call_ids_of_the_latest_assistant, initial=frozenset[object]())
    )
    sanitized_messages: list[AllMessageValues] = []
    i = 0

    while i < len(messages):
        current_message = messages[i]

        # Case C: Sanitize empty text content
        current_message = _sanitize_empty_text_content(
            current_message, replays_a_server_tool_call=_replays_a_server_tool_call(messages, i)
        )

        # Case A: Check if assistant message has tool_calls without following tool results
        if current_message.get("role") == "assistant" and not (keeps_trailing_tool_calls and i == len(messages) - 1):
            result_messages, messages_consumed = _add_missing_tool_results(current_message, messages, i)

            # If dummy tool results were added, extend sanitized_messages and skip consumed messages
            if len(result_messages) > 1:
                sanitized_messages.extend(result_messages)
                # Skip the assistant message and any actual tool results that were included
                i += 1 + messages_consumed
                continue

        # Case B: Check for orphaned tool results
        if _is_orphaned_tool_result(current_message, latest_assistant_tool_call_ids[i]):
            i += 1
            continue  # Skip this orphaned tool result

        # Add the message to sanitized list
        sanitized_messages.append(current_message)
        i += 1

    return tuple(sanitized_messages)


def _replayable_thinking_blocks(
    thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
    *,
    drop_params: bool = False,
    keeps_unsigned_thinking: bool = False,
) -> list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]:
    return [
        _without_keys(_with_native_redacted_data(block), _keys_to_drop_on_replay(block, drop_params=drop_params))
        for block in thinking_blocks
        if _is_replayable_thinking_block(
            block, drop_params=drop_params, keeps_unsigned_thinking=keeps_unsigned_thinking
        )
    ]


def _keys_to_drop_on_replay(
    block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, *, drop_params: bool
) -> frozenset[str]:
    keys: Final = _UNSUPPORTED_THINKING_KEYS if drop_params else _STREAM_ONLY_THINKING_KEYS
    return keys | _SIGNATURE_KEYS if is_unsignable_thinking_block(block) else keys


def _is_replayable_thinking_block(
    block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
    *,
    drop_params: bool,
    keeps_unsigned_thinking: bool,
) -> bool:
    if drop_params and has_blank_redacted_data(block):
        return False
    if not is_unsignable_thinking_block(block):
        return True
    return keeps_unsigned_thinking and _is_unsigned_thinking_with_text(block)


def _is_unsigned_thinking_with_text(block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock) -> bool:
    if is_encrypted_reasoning_block(block):
        return False
    match block:
        case {"type": "thinking", "thinking": str() as text}:
            return bool(text.strip())
        case _:
            return False


def _sequence_items(value: object) -> tuple[object, ...]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_OBJECT_LIST.validate_python(value))
    return ()


def has_replayable_thinking_block(
    message: AllMessageValues, *, drop_params: bool = False, keeps_unsigned_thinking: bool = True
) -> bool:
    candidates: Final = (
        *_sequence_items(message_field(message, "thinking_blocks")),
        *_sequence_items(message_field(message, "content")),
    )
    return any(
        _is_replayable_thinking_block(block, drop_params=drop_params, keeps_unsigned_thinking=keeps_unsigned_thinking)
        for item in candidates
        if (block := _as_thinking_block(item)) is not None
    )


def with_reasoning_content_as_thinking_block(
    message: AllMessageValues, *, drop_params: bool = False
) -> AllMessageValues:
    match message:
        case {"role": "assistant", "reasoning_content": str() as reasoning} if reasoning.strip() and not (
            has_replayable_thinking_block(message, drop_params=drop_params)
        ):
            thinking_block: Final = ChatCompletionThinkingBlock(type="thinking", thinking=reasoning)
            return cast(  # cast-ok: the pattern matched an assistant message, which carries thinking_blocks
                AllMessageValues, {**message, "thinking_blocks": [thinking_block]}
            )
        case _:
            return message


def _as_thinking_block(item: object) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock | None:
    match item:
        case {"type": "thinking" | "redacted_thinking"}:
            return cast(  # cast-ok: the mapping pattern matched a thinking block's type tag
                ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, item
            )
        case _:
            return None


def _thinking_identity(item: object) -> tuple[str | None, ...] | None:
    match item:
        case {"type": "redacted_thinking", "data": str() as data}:
            return ("redacted_thinking", native_redacted_thinking_data(data))
        case {"type": "thinking", "signature": str() as signature} if signature:
            return ("thinking", signature)
        case {"type": str() as kind} if kind in ("thinking", "redacted_thinking"):
            fields: Final = cast(Mapping[str, object], item)  # cast-ok: the mapping pattern matched
            return _unsigned_thinking_identity(kind, fields.get("thinking"), fields.get("signature"))
        case _:
            return None


def _unsigned_thinking_identity(kind: str, thinking: object, signature: object) -> tuple[str | None, ...] | None:
    if thinking is not None and not isinstance(thinking, str):
        return None
    normalized_signature: Final = signature if isinstance(signature, str) and signature else None
    return (kind, thinking, normalized_signature)


_Replayed = TypeVar("_Replayed")


def _with_missing_thinking_blocks(
    content: Iterable[_Replayed], thinking_blocks: Sequence[_Replayed]
) -> tuple[_Replayed, ...]:
    content_items: Final = tuple(content)
    block_identities: Final = tuple(map(_thinking_identity, thinking_blocks))
    content_positions: Final[Mapping[tuple[object, ...] | None, int]] = MappingProxyType(
        {
            identity: index
            for index, identity in reversed(tuple(enumerate(map(_thinking_identity, content_items))))
            if identity is not None
        }
    )
    anchors: Final = tuple(index for index, identity in enumerate(block_identities) if identity in content_positions)
    if not anchors:
        return (*thinking_blocks, *content_items)
    missing_before: Final = MappingProxyType(
        {
            content_positions[block_identities[end]]: thinking_blocks[start + 1 : end]
            for start, end in zip((-1, *anchors), anchors)
        }
    )
    missing_after: Final = MappingProxyType(
        {content_positions[block_identities[anchors[-1]]]: thinking_blocks[anchors[-1] + 1 :]}
    )
    return tuple(_interleave(content_items, missing_before, missing_after))


def _without_repeated_thinking(
    items: Sequence[_Replayed], identity: Callable[[_Replayed], tuple[object, ...] | None]
) -> tuple[_Replayed, ...]:
    identities: Final = tuple(map(identity, items))
    first_positions: Final[Mapping[tuple[object, ...], int]] = MappingProxyType(
        {key: index for index, key in reversed(tuple(enumerate(identities))) if key is not None}
    )
    return tuple(
        item for index, (item, key) in enumerate(zip(items, identities)) if key is None or first_positions[key] == index
    )


def _interleave(
    content: Sequence[_Replayed],
    before: Mapping[int, Sequence[_Replayed]],
    after: Mapping[int, Sequence[_Replayed]],
) -> Iterator[_Replayed]:
    for index, item in enumerate(content):
        yield from before.get(index, ())
        yield item
        yield from after.get(index, ())


def _thinking_in_replay_order(
    content: str | Iterable[object] | None, thinking_blocks: Sequence[object] | None
) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
    content_items: Final = content if isinstance(content, list) else ()
    return tuple(
        block
        for item in _with_missing_thinking_blocks(content_items, thinking_blocks or ())
        if (block := _as_thinking_block(item)) is not None
    )


def _text_offset(block: object) -> int:
    match block:
        case {"text_offset": int() as offset} if not isinstance(offset, bool) and offset > 0:
            return offset
        case _:
            return 0


def text_split_at_thinking_blocks(
    content: object, thinking_blocks: object
) -> tuple[tuple[str, Mapping[str, object] | None], ...] | None:
    """
    A thinking block written after text carries the length of that text as
    ``text_offset``. Pairs each block with the text written just before it, and
    the text after the last block with ``None``, so a string ``content`` goes
    back as the blocks the model wrote. ``None`` when no block follows text.
    """
    if not isinstance(content, str) or not isinstance(thinking_blocks, (list, tuple)):
        return None
    blocks: Final[tuple[Mapping[str, object], ...]] = tuple(
        block
        for block in map(as_str_mapping, cast("Sequence[object]", thinking_blocks))  # cast-ok: isinstance above
        if block is not None
    )
    cuts: Final = tuple(itertools.accumulate((min(_text_offset(block), len(content)) for block in blocks), max))
    if not any(cuts):
        return None
    texts: Final = tuple(content[start:end] for start, end in zip((0, *cuts), (*cuts, len(content))))
    return (*zip(texts, blocks), (texts[-1], None))


def assistant_content_in_written_order(message: Mapping[str, object]) -> tuple[Mapping[str, object], ...] | None:
    """The text and thinking blocks of an assistant message as the model wrote them, ``None`` when no thinking follows text."""
    written: Final = _content_in_written_order(message, message.get("thinking_blocks"))
    if written is None:
        return None
    return tuple(
        {key: value for key, value in part.items() if key not in _STREAM_ONLY_THINKING_KEYS} for part in written
    )


_WrittenPart: TypeAlias = ChatCompletionTextObject | ChatCompletionThinkingBlock


def _text_then_block(
    text: str, block: Mapping[str, object] | None, cache_control: Mapping[str, object]
) -> tuple[_WrittenPart, ...]:
    text_part: Final[tuple[_WrittenPart, ...]] = (
        (
            cast(  # cast-ok: the message's own cache_control, validated where the text block is replayed
                "ChatCompletionTextObject", {"type": "text", "text": text, **cache_control}
            ),
        )
        if text.strip()
        else ()
    )
    if block is None:
        return text_part
    return (
        *text_part,
        cast("ChatCompletionThinkingBlock", block),  # cast-ok: a block of the message's thinking_blocks
    )


def _content_in_written_order(
    message: Mapping[str, object], thinking_blocks: object
) -> tuple[_WrittenPart, ...] | None:
    if message.get("content") == EMPTY_TEXT_PLACEHOLDER:
        return None
    written: Final = text_split_at_thinking_blocks(
        message.get("content"), with_forwarded_text_offsets(message, thinking_blocks)
    )
    if written is None:
        return None
    last_text: Final = max((index for index, (text, _) in enumerate(written) if text.strip()), default=None)
    cache_control: Final = {"cache_control": message["cache_control"]} if "cache_control" in message else {}
    return tuple(
        itertools.chain.from_iterable(
            _text_then_block(text, block, cache_control if index == last_text else {})
            for index, (text, block) in enumerate(written)
        )
    )


_AssistantContentPart: TypeAlias = (
    ChatCompletionTextObject
    | ChatCompletionThinkingBlock
    | ChatCompletionRedactedThinkingBlock
    | ChatCompletionImageObject
    | ChatCompletionAudioObject
    | ChatCompletionFileObject
)


def _converse_content_in_written_order(
    message: Mapping[str, object],
) -> list[_AssistantContentPart] | None:  # mutable-ok: the Converse builders only walk list content
    """
    The assistant content with each thinking block where the model wrote it,
    or ``None`` when the message does not say where its thinking blocks go.
    """
    thinking_blocks: Final = message.get("thinking_blocks")
    written: Final = _content_in_written_order(message, thinking_blocks)
    if written is not None:
        return list(written)
    content: Final = message.get("content")
    if not isinstance(content, list):
        return None
    parts: Final = cast("list[object]", content)  # cast-ok: isinstance above
    if not any(_as_thinking_block(item) is not None for item in parts):
        return None
    missing: Final = (
        cast("Sequence[object]", thinking_blocks)  # cast-ok: isinstance on this line's condition
        if isinstance(thinking_blocks, (list, tuple))
        else ()
    )
    return cast(  # cast-ok: the message's own content parts and thinking blocks
        "list[_AssistantContentPart]", list(_with_missing_thinking_blocks(parts, missing))
    )


def _has_thinking_after_text(written: Sequence[_AssistantContentPart] | None) -> bool:
    """Content that opens with its thinking keeps the order Converse always got."""
    if written is None:
        return False
    thinking_at: Final = tuple(_as_thinking_block(part) is not None for part in written)
    first_text: Final = next(
        (index for index, part in enumerate(written) if not thinking_at[index] and not _is_blank_text_block(part)),
        len(written),
    )
    return any(thinking_at[first_text:])


_STREAM_ONLY_THINKING_KEYS: Final = frozenset({"index", "text_offset"})
_UNSUPPORTED_THINKING_KEYS: Final = frozenset({"index", "text_offset", "cache_control"})
_SIGNATURE_KEYS: Final = frozenset({"signature"})


def _without_keys(
    block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
    keys: frozenset[str],
) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock:
    if keys.isdisjoint(block):
        return block
    return cast(  # cast-ok: dropping keys keeps the block's TypedDict shape
        ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
        {key: value for key, value in block.items() if key not in keys},
    )


def _with_native_redacted_data(
    block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock:
    match block:
        case {"type": "redacted_thinking", "data": str() as data}:
            native: Final[ChatCompletionRedactedThinkingBlock] = {**block, "data": native_redacted_thinking_data(data)}
            return native
        case _:
            return block


_AnthropicMessageList: TypeAlias = list[AllAnthropicPassThroughMessageValues]


def _client_tool_result(message: AllMessageValues, replaced_server_tool_answers: frozenset[str]) -> bool:
    return (
        message_field(message, "role") in ("tool", "function")
        and message_field(message, "tool_call_id") not in replaced_server_tool_answers
    )


def _tool_result_later_in_turn(
    messages: Sequence[AllMessageValues], replaced_server_tool_answers: frozenset[str]
) -> tuple[bool, ...]:
    from_the_end: Final = itertools.accumulate(
        reversed(messages),
        lambda later, message: (
            message_field(message, "role") in ("user", "tool", "function")
            and (later or _client_tool_result(message, replaced_server_tool_answers))
        ),
        initial=False,
    )
    return tuple(from_the_end)[::-1][1:]


def _empty_text_placeholder(message: AllMessageValues) -> AnthropicMessagesTextParam:
    placeholder: Final = AnthropicMessagesTextParam(type="text", text=EMPTY_TEXT_PLACEHOLDER)
    add_cache_control_to_content(anthropic_content_element=placeholder, original_content_element=message)
    return placeholder


def _cache_breakpoint_placeholder(
    message: AllMessageValues, tool_result_follows: bool
) -> tuple[AnthropicMessagesTextParam, ...]:
    if tool_result_follows or not message_field(message, "cache_control"):
        return ()
    return (_empty_text_placeholder(message),)


def _empty_user_turn_placeholder(span: Sequence[AllMessageValues]) -> AnthropicMessagesTextParam | None:
    empty_user_message: Final = next(
        (message for message in reversed(span) if message["role"] == "user" and not message.get("content")), None
    )
    return None if empty_user_message is None else _empty_text_placeholder(empty_user_message)


def anthropic_messages_pt(
    messages: list[AllMessageValues],
    model: str,
    llm_provider: str,
    drop_params: bool = False,
    rewrites_tool_use_ids: bool = True,
    *,
    keeps_unsigned_thinking: bool = False,
    resumes_a_paused_answer: bool = False,
) -> _AnthropicMessageList:
    """
    format messages for anthropic
    1. Anthropic supports roles like "user" and "assistant" (system prompt sent separately).
       Models flagged ``supports_mid_conversation_system`` also accept "system" inside
       messages after a user turn; the caller decides placement, this keeps such messages.
    2. The first message always needs to be of role "user"
    3. Each message must alternate between "user" and "assistant" (this is not addressed as now by litellm)
    4. final assistant content cannot end with trailing whitespace (anthropic raises an error otherwise)
    5. System messages are a separate param to the Messages API
    6. Ensure we only accept role, content. (message.name is not supported)
    """
    # Sanitize messages for tool calling issues when modify_params=True
    messages = sanitize_messages_for_tool_calling(messages, keeps_trailing_tool_calls=resumes_a_paused_answer)

    # Anthropic rejects empty text content blocks with:
    #   "messages: text content blocks must be non-empty"
    # OpenAI/other providers silently tolerate `{"role": "user", "content": ""}`,
    # so callers (and upstream agent frameworks like pydantic-ai) routinely
    # send empty user/assistant turns. We always rewrite these to a placeholder
    # for Anthropic-shaped requests, independent of `litellm.modify_params`,
    # because there is no way to "pass through" an empty text block — the
    # request will always 400 otherwise. The richer tool-call sanitization
    # (Cases A/B/D in `sanitize_messages_for_tool_calling`) remains gated on
    # `modify_params` because it actually mutates conversation structure.
    messages = [
        _sanitize_empty_text_content(message, replays_a_server_tool_call=_replays_a_server_tool_call(messages, index))
        for index, message in enumerate(messages)
    ]
    replaced_server_tool_answers: Final = server_tool_answers_replaced_by_their_result(messages)
    client_answered_tool_ids: Final = _tool_call_ids_in_tool_messages(messages) - replaced_server_tool_answers
    rename_tool_use_id: Final = sanitize_anthropic_tool_use_id if rewrites_tool_use_ids else _callers_tool_use_id
    split_tool_use_ids_by_message: Final = split_tool_use_ids_per_message(
        messages, concatenated_argument_object_count, rename_tool_use_id, "__concat_"
    )

    # add role=tool support to allow function call result/error submission
    user_message_types: Final = {"user", "tool", "function"}
    # reformat messages to ensure user/assistant are alternating, if there's either 2 consecutive 'user' messages or 2 consecutive 'assistant' message, merge them.
    new_messages: Final[_AnthropicMessageList] = []
    unanswered_server_tool_use_ids: Final[set[object]] = set()  # mutable-ok: tracked across the turns built below

    if len(messages) == 0:
        if not litellm.modify_params:
            raise litellm.BadRequestError(
                message=f"Anthropic requires at least one non-system message. Either provide one, or set `litellm.modify_params = True` // `litellm_settings::modify_params: True` to add the dummy user message - {DEFAULT_USER_CONTINUE_MESSAGE_TYPED}.",
                model=model,
                llm_provider=llm_provider,
            )
        else:
            messages.append(DEFAULT_USER_CONTINUE_MESSAGE_TYPED)

    # Bedrock invoke models have format: invoke/...
    # Vertex AI Anthropic also doesn't support URL sources for images
    is_bedrock_invoke = model.lower().startswith("invoke/")
    is_vertex_ai = llm_provider.startswith("vertex_ai") if llm_provider else False
    force_base64 = is_bedrock_invoke or is_vertex_ai

    tool_result_later_in_turn: Final = _tool_result_later_in_turn(messages, replaced_server_tool_answers)
    msg_i = 0
    while msg_i < len(messages):
        user_content: list[AnthropicMessagesUserMessageValues] = []
        init_msg_i = msg_i
        if isinstance(messages[msg_i], BaseModel):
            messages[msg_i] = dict(messages[msg_i])
        ## MERGE CONSECUTIVE USER CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] in user_message_types:
            user_message_types_block: (
                ChatCompletionToolMessage | ChatCompletionUserMessage | ChatCompletionFunctionMessage
            ) = messages[msg_i]
            if user_message_types_block["role"] == "user":
                if not (user_block_content := user_message_types_block.get("content")):
                    user_content.extend(
                        _cache_breakpoint_placeholder(user_message_types_block, tool_result_later_in_turn[msg_i])
                    )
                elif isinstance(user_block_content, list):
                    for m in user_block_content:
                        if m.get("type", "") == "image_url":
                            m = cast(ChatCompletionImageObject, m)
                            format = m["image_url"].get("format") if isinstance(m["image_url"], dict) else None
                            # Convert ChatCompletionImageUrlObject to dict if needed
                            image_url_value = m["image_url"]
                            if isinstance(image_url_value, str):
                                image_url_input: str | dict[str, object] = image_url_value
                            else:
                                # ChatCompletionImageUrlObject or dict case - convert to dict
                                image_url_input = {
                                    "url": image_url_value["url"],
                                    "format": image_url_value.get("format"),
                                }
                            # Bedrock invoke models have format: invoke/...
                            # Vertex AI Anthropic also doesn't support URL sources for images
                            is_bedrock_invoke = model.lower().startswith("invoke/")
                            is_vertex_ai = llm_provider.startswith("vertex_ai") if llm_provider else False
                            force_base64 = is_bedrock_invoke or is_vertex_ai
                            _anthropic_content_element = create_anthropic_image_param(
                                image_url_input,
                                format=format,
                                is_bedrock_invoke=force_base64,
                            )
                            _content_element = add_cache_control_to_content(
                                anthropic_content_element=_anthropic_content_element,
                                original_content_element=dict(m),
                            )

                            if "cache_control" in _content_element:
                                _anthropic_content_element["cache_control"] = _content_element["cache_control"]
                            user_content.append(_anthropic_content_element)
                        elif m.get("type", "") == "text":
                            m = cast(ChatCompletionTextObject, m)
                            _anthropic_text_content_element = AnthropicMessagesTextParam(
                                type="text",
                                text=m["text"],
                            )
                            _content_element = add_cache_control_to_content(
                                anthropic_content_element=_anthropic_text_content_element,
                                original_content_element=dict(m),
                            )
                            _content_element = cast(AnthropicMessagesTextParam, _content_element)

                            user_content.append(_content_element)
                        elif m.get("type", "") == "document":
                            _document_content_element = cast(
                                AnthropicMessagesDocumentParam,
                                add_cache_control_to_content(
                                    anthropic_content_element=cast(AnthropicMessagesDocumentParam, m),
                                    original_content_element=dict(m),
                                ),
                            )
                            user_content.append(_document_content_element)
                        elif str(m.get("type", "")) == "search_result":
                            _search_result_content_element = _build_anthropic_search_result_param(m)
                            user_content.append(_search_result_content_element)
                        elif m.get("type", "") == "file":
                            _file_content_element = anthropic_process_openai_file_message(
                                cast(ChatCompletionFileObject, m)
                            )
                            _file_content_element = add_cache_control_to_content(
                                anthropic_content_element=cast(
                                    AnthropicMessagesDocumentParam,
                                    _file_content_element,
                                ),
                                original_content_element=dict(m),
                            )
                            user_content.append(
                                cast(
                                    AnthropicMessagesDocumentParam,
                                    _file_content_element,
                                )
                            )
                elif isinstance(user_block_content, str):
                    _anthropic_content_text_element: AnthropicMessagesTextParam = {
                        "type": "text",
                        "text": user_block_content,
                    }
                    _content_element = add_cache_control_to_content(
                        anthropic_content_element=_anthropic_content_text_element,
                        original_content_element=dict(user_message_types_block),
                    )

                    if "cache_control" in _content_element:
                        _anthropic_content_text_element["cache_control"] = _content_element["cache_control"]

                    user_content.append(_anthropic_content_text_element)

            elif (
                user_message_types_block["role"] == "tool" or user_message_types_block["role"] == "function"
            ) and message_field(user_message_types_block, "tool_call_id") not in replaced_server_tool_answers:
                # OpenAI's tool message content will always be a string
                _tool_result = convert_to_anthropic_tool_result(
                    user_message_types_block, force_base64=force_base64, rename_tool_use_id=rename_tool_use_id
                )
                user_content.append(_tool_result)
                user_content.extend(
                    _anthropic_tool_results_for_split_ids(
                        _tool_result,
                        split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i).get(
                            str(message_field(user_message_types_block, "tool_call_id")), ()
                        ),
                    )
                )

            msg_i += 1

        if user_content:
            new_messages.append({"role": "user", "content": user_content})
        elif (placeholder := _empty_user_turn_placeholder(messages[init_msg_i:msg_i])) is not None:
            new_messages.append({"role": "user", "content": [placeholder]})

        # Track unique tool IDs in this merge block to avoid duplication
        unique_tool_ids: set[object] = set()

        assistant_content: list[AnthropicMessagesAssistantMessageValues] = []
        assistant_turn_start = msg_i
        ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "assistant":
            assistant_content_block: ChatCompletionAssistantMessage = messages[msg_i]

            # Extract compaction_blocks from provider_specific_fields and add them first
            _provider_specific_fields_raw = assistant_content_block.get("provider_specific_fields")
            if isinstance(_provider_specific_fields_raw, dict):
                _compaction_blocks = _provider_specific_fields_raw.get("compaction_blocks")
                if _compaction_blocks and isinstance(_compaction_blocks, list):
                    # Add compaction blocks at the beginning of assistant content : https://platform.claude.com/docs/en/build-with-claude/compaction
                    assistant_content.extend(_compaction_blocks)

            _raw_thinking_blocks = assistant_content_block.get("thinking_blocks", None)
            thinking_blocks = (
                _replayable_thinking_blocks(
                    _raw_thinking_blocks, drop_params=drop_params, keeps_unsigned_thinking=keeps_unsigned_thinking
                )
                if _raw_thinking_blocks is not None
                else None
            )

            # Check if tool_calls contain server tool calls (web search, etc.)
            # If so, we need to interleave thinking blocks with tool call groups
            # to preserve the original content block ordering.
            # Fixes: https://github.com/BerriAI/litellm/issues/23047
            assistant_tool_calls = _assistant_tool_calls_with_server_tool_calls(assistant_content_block)
            _has_server_tool_calls = False
            if assistant_tool_calls is not None:
                for _tc in assistant_tool_calls:
                    _tc_id = _tc.get("id") if isinstance(_tc, dict) else getattr(_tc, "id", None)
                    if _tc_id and isinstance(_tc_id, str) and _tc_id.startswith("srvtoolu_"):
                        _has_server_tool_calls = True
                        break

            # Get web_search_results and tool_results from provider_specific_fields
            # for server_tool_use reconstruction.
            # Fixes: https://github.com/BerriAI/litellm/issues/17737
            _provider_specific_fields_raw = assistant_content_block.get("provider_specific_fields")
            _provider_specific_fields: Mapping[str, object] = (
                as_str_mapping(_DECODED_JSON.validate_python(_provider_specific_fields_raw))
                if isinstance(_provider_specific_fields_raw, dict)
                else None
            ) or {}
            tool_invoke_results = (
                convert_to_anthropic_tool_invoke(
                    assistant_tool_calls,
                    web_search_results=_provider_specific_fields.get("web_search_results"),
                    tool_results=_provider_specific_fields.get("tool_results"),
                    answered_tool_ids=client_answered_tool_ids,
                    server_tool_call_ids=_server_tool_call_ids(assistant_content_block),
                    split_tool_use_ids=split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i),
                    rename_tool_use_id=rename_tool_use_id,
                )
                if assistant_tool_calls is not None
                else ()
            )
            turn_paused = bool(_paused_server_tool_use_ids(tool_invoke_results))
            replayed_tool_invokes, replayed_thinking_blocks = _paused_turn_replay(
                tool_invoke_results,
                thinking_blocks or (),
                is_final_message=msg_i == len(messages) - 1,
                recorded_ids=frozenset(map(rename_tool_use_id, _server_tool_call_ids(assistant_content_block))),
                continued_ids=_server_tool_calls_answered_by_the_continuation(messages, msg_i, rename_tool_use_id),
            )
            assistant_content.extend(
                carried_results := (
                    *_carried_server_tool_results(
                        _provider_specific_fields.get("tool_results"),
                        assistant_tool_calls,
                        unanswered_server_tool_use_ids,
                        assistant_content,
                        parts_of(assistant_content_block.get("content")),
                    ),
                    *_carried_server_tool_results(
                        _provider_specific_fields.get("web_search_results"),
                        assistant_tool_calls,
                        frozenset(),
                        assistant_content,
                        parts_of(assistant_content_block.get("content")),
                    ),
                )
            )

            if (
                written_turn := _server_tool_turn_in_written_order(
                    assistant_content_block,
                    tool_invoke_results,
                    replayed_tool_invokes,
                    thinking_blocks or (),
                    rename_tool_use_id,
                    carried_results,
                )
            ) is not None:
                assistant_content.extend(
                    block for block in written_turn if message_field(block, "id") not in unique_tool_ids
                )
                unique_tool_ids.update(filter(None, (message_field(block, "id") for block in written_turn)))
            elif (
                thinking_blocks is not None
                and _has_server_tool_calls
                and isinstance(assistant_content_block.get("content", None), (str, type(None)))
            ):
                # INTERLEAVED MODE: When we have both thinking blocks and server
                # tool calls (e.g. web search), Anthropic's original response
                # interleaves them: [thinking_1, server_tool_use_1, result_1,
                # thinking_2, text, server_tool_use_2, result_2, ...].
                # We must preserve this interleaved order because Anthropic
                # verifies thinking block signatures based on position.

                # Group tool invoke results into (server_tool_use, result) pairs
                # and separate regular tool_use blocks
                server_tool_groups: list[list[_AnthropicToolInvokeItem]] = []
                regular_tool_uses: list[_AnthropicToolInvokeItem] = []
                _current_group: list[_AnthropicToolInvokeItem] = []
                for item in replayed_tool_invokes:
                    item_type = item.get("type", "") if isinstance(item, dict) else getattr(item, "type", "")
                    if item_type == "server_tool_use":
                        if _current_group:
                            server_tool_groups.append(_current_group)
                        _current_group = [item]
                    elif require_attributes(item_type, _SuffixMatcher, "endswith").endswith("_tool_result"):
                        _current_group.append(item)
                    elif item_type == "tool_use":
                        regular_tool_uses.append(item)
                    else:
                        _current_group.append(item)
                if _current_group:
                    server_tool_groups.append(_current_group)
                completed_server_tool_groups, pending_server_tool_uses = _split_unrun_server_tool_uses(
                    server_tool_groups
                )

                # Build the text block if content is a non-empty string
                text_element = None
                _acb_content = assistant_content_block.get("content")
                if isinstance(_acb_content, str) and _acb_content:
                    _anthropic_text_content_element = AnthropicMessagesTextParam(
                        type="text",
                        text=_acb_content,
                    )
                    _content_element = add_cache_control_to_content(
                        anthropic_content_element=_anthropic_text_content_element,
                        original_content_element=dict(assistant_content_block),
                    )
                    if "cache_control" in _content_element:
                        _anthropic_text_content_element["cache_control"] = _content_element["cache_control"]
                    text_element = _anthropic_text_content_element

                # Interleave: each thinking block precedes its server tool group.
                # Pattern: thinking[0], group[0], thinking[1], group[1], ...
                # Any remaining thinking blocks (after all groups) go before text.
                # Any remaining groups (after all thinking blocks) go after.
                tb_idx = 0
                grp_idx = 0
                num_tb = len(replayed_thinking_blocks)
                num_grp = len(completed_server_tool_groups)

                while tb_idx < num_tb or grp_idx < num_grp:
                    if tb_idx < num_tb and grp_idx < num_grp:
                        # Emit thinking block then its tool group
                        assistant_content.append(replayed_thinking_blocks[tb_idx])
                        tb_idx += 1
                        for block in completed_server_tool_groups[grp_idx]:
                            item_id = block.get("id") if isinstance(block, dict) else getattr(block, "id", None)
                            if item_id and item_id in unique_tool_ids:
                                continue
                            if item_id:
                                unique_tool_ids.add(item_id)
                            assistant_content.append(_as_assistant_block(block))
                        grp_idx += 1
                    elif tb_idx < num_tb:
                        # More thinking blocks than tool groups - emit before text
                        assistant_content.append(replayed_thinking_blocks[tb_idx])
                        tb_idx += 1
                    else:
                        # More tool groups than thinking blocks - emit remaining
                        for block in completed_server_tool_groups[grp_idx]:
                            item_id = block.get("id") if isinstance(block, dict) else getattr(block, "id", None)
                            if item_id and item_id in unique_tool_ids:
                                continue
                            if item_id:
                                unique_tool_ids.add(item_id)
                            assistant_content.append(_as_assistant_block(block))
                        grp_idx += 1

                # Add text block (if any)
                if text_element is not None:
                    assistant_content.append(text_element)

                for item in _unrun_server_tool_uses_around_tool_uses(
                    pending_server_tool_uses,
                    regular_tool_uses,
                    _tool_calls_written_before_by_server_tool_call_id(
                        parts_of(_provider_specific_fields.get("server_tool_calls")), assistant_tool_calls or ()
                    ),
                ):
                    item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
                    if item_id and item_id in unique_tool_ids:
                        continue
                    if item_id:
                        unique_tool_ids.add(item_id)
                    assistant_content.append(_as_assistant_block(item))

                # Mark tool_calls as already processed so they are not added again
                assistant_tool_calls = None

            else:
                # SEQUENTIAL MODE: No server tool calls, or no thinking blocks,
                # or content is a list. Use the original sequential approach.

                _written_order = _content_in_written_order(assistant_content_block, _raw_thinking_blocks)
                _content_is_list = _written_order is not None or (
                    "content" in assistant_content_block and isinstance(assistant_content_block["content"], list)
                )
                _content_list = (
                    _written_order
                    if _written_order is not None
                    else assistant_content_block.get("content")
                    if _content_is_list
                    else None
                )

                if not _content_is_list:  # IMPORTANT: ADD THIS FIRST, ELSE ANTHROPIC WILL RAISE AN ERROR
                    assistant_content.extend(replayed_thinking_blocks)
                if _content_is_list and _content_list is not None:
                    for m in _with_missing_thinking_blocks(_content_list, replayed_thinking_blocks):
                        if not isinstance(m, dict):
                            continue
                        # handle thinking blocks
                        if (thinking_block := _as_thinking_block(m)) is not None:
                            assistant_content.extend(
                                ()
                                if turn_paused
                                else _replayable_thinking_blocks(
                                    [thinking_block],
                                    drop_params=drop_params,
                                    keeps_unsigned_thinking=keeps_unsigned_thinking,
                                )
                            )
                            continue
                        text_block = cast(str, m.get("text", ""))
                        # handle text
                        if (
                            m.get("type", "") == "text" and len(text_block) > 0
                        ):  # don't pass empty text blocks. anthropic api raises errors.
                            anthropic_message = AnthropicMessagesTextParam(type="text", text=text_block)
                            _cached_message = add_cache_control_to_content(
                                anthropic_content_element=anthropic_message,
                                original_content_element=dict(m),
                            )

                            assistant_content.append(cast(AnthropicMessagesTextParam, _cached_message))
                        # handle server_tool_use blocks (tool search, web search, etc.)
                        # Pass through as-is since these are Anthropic-native content types
                        elif m.get("type", "") == "server_tool_use" or m.get("type", "").endswith("_tool_result"):
                            assistant_content.append(m)
                elif (
                    "content" in assistant_content_block
                    and isinstance(assistant_content_block["content"], str)
                    and assistant_content_block["content"]  # don't pass empty text blocks. anthropic api raises errors.
                ):
                    _anthropic_text_content_element = AnthropicMessagesTextParam(
                        type="text",
                        text=assistant_content_block["content"],
                    )

                    _content_element = add_cache_control_to_content(
                        anthropic_content_element=_anthropic_text_content_element,
                        original_content_element=dict(assistant_content_block),
                    )

                    if "cache_control" in _content_element:
                        _anthropic_text_content_element["cache_control"] = _content_element["cache_control"]

                    assistant_content.append(_anthropic_text_content_element)

            if assistant_tool_calls is not None and written_turn is None:  # support assistant tool invoke conversion
                # Prevent "tool_use ids must be unique" errors by filtering duplicates
                # This can happen when merging history that already contains the tool calls
                for item in replayed_tool_invokes:
                    # tool_use items are typically dicts, but handle objects just in case
                    item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)

                    if item_id:
                        if item_id in unique_tool_ids:
                            continue
                        unique_tool_ids.add(item_id)

                    assistant_content.append(_as_assistant_block(item))

            assistant_function_call = assistant_content_block.get("function_call")

            if assistant_function_call is not None:
                assistant_content.extend(convert_function_to_anthropic_tool_invoke(assistant_function_call))

            msg_i += 1

        assistant_turn_blocks = tuple(filter(_has_str_tool_ids, _str_mappings_in(assistant_content)))
        answered_in_turn = frozenset(
            block.get("tool_use_id") for block in assistant_turn_blocks if _is_server_tool_result(block)
        )
        late_server_tool_results = _results_of_earlier_server_tool_uses(
            unanswered_server_tool_use_ids - answered_in_turn,
            tuple(itertools.chain.from_iterable(map(_web_search_results_of, messages[assistant_turn_start:msg_i]))),
        )
        if assistant_content or late_server_tool_results:
            new_messages.append(
                {
                    "role": "assistant",
                    "content": [
                        *cast(  # cast-ok: Anthropic's own result blocks, replayed as it returned them
                            "tuple[AnthropicMessagesAssistantMessageValues, ...]", late_server_tool_results
                        ),
                        *_without_repeated_thinking(assistant_content, _thinking_identity),
                    ],
                }
            )
            unanswered_server_tool_use_ids.difference_update(
                answered_in_turn, (result.get("tool_use_id") for result in late_server_tool_results)
            )
            unanswered_server_tool_use_ids.update(_unrun_server_tool_use_ids(assistant_turn_blocks))

        ## MID-CONVERSATION SYSTEM MESSAGES (placement is the caller's job) ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "system":
            new_messages.extend(anthropic_system_messages(messages[msg_i]))
            msg_i += 1

        if msg_i == init_msg_i:  # prevent infinite loops
            raise litellm.BadRequestError(
                message=BAD_MESSAGE_ERROR_STR + f"passed in {messages[msg_i]}",
                model=model,
                llm_provider=llm_provider,
            )

    if len(new_messages) > 0 and new_messages[-1]["role"] == "assistant":
        if isinstance(new_messages[-1]["content"], str):
            new_messages[-1]["content"] = new_messages[-1]["content"].rstrip()
        elif isinstance(new_messages[-1]["content"], list):
            for content in new_messages[-1]["content"]:
                if isinstance(content, dict) and content["type"] == "text":
                    content["text"] = content["text"].rstrip()  # no trailing whitespace for final assistant message

    server_tool_use_ids: Final = _server_tool_use_ids(_assistant_blocks(new_messages))
    return [_with_known_tool_callers(message, server_tool_use_ids) for message in new_messages]


def parse_xml_params(xml_content: str | bytes, json_schema: dict | None = None):
    """
    Compare the xml output to the json schema

    check if a value is a list - if so, get it's child elements
    """
    root: Final = ET.fromstring(xml_content)
    params: Final = {}

    if json_schema is not None:  # check if we have a json schema for this function call
        # iterate over all properties in the schema
        for prop in json_schema["properties"]:
            # If property is an array, get the nested items
            _element = root.find(f"parameters/{prop}")
            if json_schema["properties"][prop]["type"] == "array":
                items = []
                if _element is not None:
                    for value in _element:
                        try:
                            if value.text is not None:
                                _value = _DECODED_JSON.validate_python(json.loads(value.text))
                            else:
                                continue
                        except json.JSONDecodeError:
                            _value = value.text
                        items.append(_value)
                    params[prop] = items
            # If property is not an array, append the value directly
            elif _element is not None and _element.text is not None:
                try:
                    _value = _DECODED_JSON.validate_python(json.loads(_element.text))
                except json.JSONDecodeError:
                    _value = _element.text
                params[prop] = _value
    else:
        for child in root.findall(".//parameters/*"):
            if child is not None and child.text is not None:
                try:
                    # Attempt to decode the element's text as JSON
                    params[child.tag] = json.loads(child.text)
                except json.JSONDecodeError:
                    # If JSON decoding fails, use the original text
                    params[child.tag] = child.text

    return params


### GEMINI HELPER FUNCTIONS ###


from litellm.types.llms.cohere import (
    CallObject,
    ChatHistory,
    ChatHistoryChatBot,
    ChatHistorySystem,
    ChatHistoryToolResult,
    ChatHistoryUser,
    ToolCallObject,
    ToolResultObject,
)


def _cohere_tool_output(content_str: str) -> object:
    if not content_str:
        return {}
    try:
        return _DECODED_JSON.validate_python(json.loads(content_str))
    except json.JSONDecodeError:
        return {"result": content_str}


def convert_openai_message_to_cohere_tool_result(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    tool_calls: list,
) -> ToolResultObject:
    """
    OpenAI message with a tool result looks like:
    {
            "tool_call_id": "tool_1",
            "role": "tool",
            "content": {"location": "San Francisco, CA", "unit": "fahrenheit", "temperature": "72"},
    },
    """
    """
    OpenAI message with a function call looks like:
    {
        "role": "function",
        "name": "get_current_weather",
        "content": "function result goes here",
    }
    """

    """
    Cohere tool_results look like:
    {
       "call": {
           "name": "query_daily_sales_report",
           "parameters": {
               "day": "2023-09-29"
           },
       },
       "outputs": [
           {
               "date": "2023-09-29",
               "summary": "Total Sales Amount: 10000, Total Units Sold: 250"
           }
       ]
   },
    """

    content_str: str = ""
    if isinstance(message["content"], str):
        content_str = message["content"]
    elif isinstance(message["content"], list):
        content_list: Final = message["content"]
        for content in content_list:
            if content["type"] == "text":
                content_str += content["text"]
    tool_output: Final = _cohere_tool_output(content_str)
    name = ""
    arguments: object = {}
    # Recover name from last message with tool calls
    if len(tool_calls) > 0:
        tools: Final = tool_calls
        msg_tool_call_id: Final = message.get("tool_call_id", None)
        for tool in tools:
            prev_tool_call_id = tool.get("id", None)
            if msg_tool_call_id and prev_tool_call_id and msg_tool_call_id == prev_tool_call_id:
                name = tool.get("function", {}).get("name", "")
                arguments_str = tool.get("function", {}).get("arguments", "")
                if arguments_str is not None and len(arguments_str) > 0:
                    arguments = _DECODED_JSON.validate_python(json.loads(arguments_str))

    if message["role"] == "function":
        function_message: Final[ChatCompletionFunctionMessage] = message
        name = function_message["name"]
        cohere_tool_result: ToolResultObject = {
            "call": CallObject(name=name, parameters=arguments),
            "outputs": [tool_output],
        }
        return cohere_tool_result
    else:
        # We can't determine from openai message format whether it's a successful or
        # error call result so default to the successful result template

        cohere_tool_result = {
            "call": CallObject(name=name, parameters=arguments),
            "outputs": [tool_output],
        }
        return cohere_tool_result


def get_all_tool_calls(messages: Sequence[Mapping[str, object]]) -> list:
    """
    Returns extracted list of `tool_calls`.

    Done to handle openai no longer returning tool call 'name' in tool results.
    """
    tool_calls: Final[list[object]] = []
    for m in messages:
        if m.get("tool_calls", None) is not None:
            if isinstance(m["tool_calls"], list):
                tool_calls.extend(m["tool_calls"])

    return tool_calls


def convert_to_cohere_tool_invoke(tool_calls: Sequence[object]) -> list[ToolCallObject]:
    """
    OpenAI tool invokes:
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_abc123",
          "type": "function",
          "function": {
            "name": "get_current_weather",
            "arguments": "{\n\"location\": \"Boston, MA\"\n}"
          }
        }
      ]
    },
    """

    """
    Cohere tool invokes:
    {
      "role": "CHATBOT",
      "tool_calls": [{"name": "get_weather", "parameters": {"location": "San Francisco, CA"}}]
    }
    """

    cohere_tool_invoke: Final[list[ToolCallObject]] = [
        {
            "name": get_attribute_or_key(get_attribute_or_key(tool, "function"), "name"),
            "parameters": json.loads(get_attribute_or_key(get_attribute_or_key(tool, "function"), "arguments")),
        }
        for tool in tool_calls
        if get_attribute_or_key(tool, "type") == "function"
    ]

    return cohere_tool_invoke


def cohere_messages_pt_v2(
    messages: list,
    model: str,
    llm_provider: str,
) -> tuple[str | ToolResultObject, ChatHistory]:
    """
    Returns a tuple(Union[tool_result, message], chat_history)

    - if last message is tool result -> return 'tool_result'
    - if last message is text -> return message (str)

    - return preceding messages as 'chat_history'

    Note:
    - cannot specify message if the last entry in chat history contains tool results
    - message must be at least 1 token long or tool results must be specified.
    - cannot specify tool_results if the last entry in chat history contains a user message
    """
    tool_calls: Final[list[object]] = get_all_tool_calls(messages=messages)

    ## GET MOST RECENT MESSAGE
    most_recent_message: Final = messages.pop(-1)
    returned_message: ToolResultObject | str = ""
    if most_recent_message.get("role", "") is not None and most_recent_message["role"] == "tool":
        # tool result
        returned_message = convert_openai_message_to_cohere_tool_result(most_recent_message, tool_calls)
    else:
        content: Final[str | list] = most_recent_message.get("content")
        if isinstance(content, str):
            returned_message = content
        else:
            for chunk in content:
                if chunk.get("type") == "text":
                    returned_message += chunk.get("text")

    ## CREATE CHAT HISTORY
    user_message_types: Final = {"user"}
    tool_message_types: Final = {"tool", "function"}
    # reformat messages to ensure user/assistant are alternating, if there's either 2 consecutive 'user' messages or 2 consecutive 'assistant' message, merge them.
    new_messages: Final[ChatHistory] = []
    msg_i = 0

    while msg_i < len(messages):
        user_content: str = ""
        init_msg_i = msg_i
        ## MERGE CONSECUTIVE USER CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] in user_message_types:
            if isinstance(messages[msg_i]["content"], list):
                for m in messages[msg_i]["content"]:
                    if m.get("type", "") == "text":
                        user_content += m["text"]
            else:
                user_content += messages[msg_i]["content"]
            msg_i += 1

        if len(user_content) > 0:
            new_messages.append(ChatHistoryUser(role="USER", message=user_content))

        system_content: str = ""
        ## MERGE CONSECUTIVE SYSTEM CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "system":
            if isinstance(messages[msg_i]["content"], list):
                for m in messages[msg_i]["content"]:
                    if m.get("type", "") == "text":
                        system_content += m["text"]
            else:
                system_content += messages[msg_i]["content"]
            msg_i += 1

        if len(system_content) > 0:
            new_messages.append(ChatHistorySystem(role="SYSTEM", message=system_content))

        assistant_content: str = ""
        assistant_tool_calls: list[ToolCallObject] = []
        ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
        while msg_i < len(messages) and messages[msg_i]["role"] == "assistant":
            if messages[msg_i].get("content", None) is not None and isinstance(messages[msg_i]["content"], list):
                for m in messages[msg_i]["content"]:
                    if m.get("type", "") == "text":
                        assistant_content += m["text"]
            elif messages[msg_i].get("content") is not None and isinstance(messages[msg_i]["content"], str):
                assistant_content += messages[msg_i]["content"]
            if messages[msg_i].get("tool_calls", []):  # support assistant tool invoke conversion
                assistant_tool_calls.extend(convert_to_cohere_tool_invoke(messages[msg_i]["tool_calls"]))

            if messages[msg_i].get("function_call"):
                assistant_tool_calls.extend(convert_to_cohere_tool_invoke(messages[msg_i]["function_call"]))

            msg_i += 1

        if len(assistant_content) > 0:
            new_messages.append(
                ChatHistoryChatBot(
                    role="CHATBOT",
                    message=assistant_content,
                    tool_calls=assistant_tool_calls,
                )
            )

        ## MERGE CONSECUTIVE TOOL RESULTS
        tool_results: list[ToolResultObject] = []
        while msg_i < len(messages) and messages[msg_i]["role"] in tool_message_types:
            tool_results.append(convert_openai_message_to_cohere_tool_result(messages[msg_i], tool_calls))

            msg_i += 1

        if len(tool_results) > 0:
            new_messages.append(ChatHistoryToolResult(role="TOOL", tool_results=tool_results))

        if msg_i == init_msg_i:  # prevent infinite loops
            raise litellm.BadRequestError(
                message=BAD_MESSAGE_ERROR_STR + f"passed in {messages[msg_i]}",
                model=model,
                llm_provider=llm_provider,
            )

    return returned_message, new_messages


def cohere_message_pt(messages: list):
    tool_calls: Final[list[object]] = get_all_tool_calls(messages=messages)
    prompt = ""
    tool_results: Final = []
    for message in messages:
        # check if this is a tool_call result
        if message["role"] == "tool":
            tool_result = convert_openai_message_to_cohere_tool_result(message, tool_calls=tool_calls)
            tool_results.append(tool_result)
        elif message.get("content"):
            prompt += message["content"] + "\n\n"
    prompt = prompt.rstrip()
    return prompt, tool_results


def amazon_titan_pt(
    messages: Sequence[Mapping[str, object]],
):  # format - https://github.com/BerriAI/litellm/issues/1896
    """
    Amazon Titan uses 'User:' and 'Bot: in it's prompt template
    """

    class AmazonTitanConstants(Enum):
        HUMAN_PROMPT = "\n\nUser: "  # Assuming this is similar to Anthropic prompt formatting, since amazon titan's prompt formatting is currently undocumented
        AI_PROMPT = "\n\nBot: "

    prompt = ""
    for idx, message in enumerate(messages):
        if message["role"] == "user":
            prompt += f"{AmazonTitanConstants.HUMAN_PROMPT.value}{message['content']}"
        elif message["role"] == "system":
            prompt += f"{AmazonTitanConstants.HUMAN_PROMPT.value}<admin>{message['content']}</admin>"
        else:
            prompt += f"{AmazonTitanConstants.AI_PROMPT.value}{message['content']}"
        if idx == 0 and message["role"] == "assistant":  # ensure the prompt always starts with `\n\nHuman: `
            prompt = f"{AmazonTitanConstants.HUMAN_PROMPT.value}" + prompt
    if messages[-1]["role"] != "assistant":
        prompt += f"{AmazonTitanConstants.AI_PROMPT.value}"
    return prompt


def _load_image_from_url(image_url: str):
    try:
        from PIL import Image
    except Exception:
        raise Exception("image conversion failed please run `pip install Pillow`")
    from io import BytesIO

    try:
        # Send a GET request to the image URL
        client: Final = HTTPHandler(concurrent_limit=1)
        response: Final[httpx.Response] = safe_get(client, image_url)
        response.raise_for_status()  # Raise an exception for HTTP errors

        # Check the response's content type to ensure it is an image
        content_type: Final = header_value(response.headers, "content-type")
        if not content_type or "image" not in content_type:
            raise ValueError(f"URL does not point to a valid image (content-type: {content_type})")

        # Load the image from the response content
        return Image.open(BytesIO(response.content))

    except Exception as e:
        raise e


def _gemini_vision_convert_messages(messages: Sequence[Mapping[str, object]]):
    """
    Converts given messages for GPT-4 Vision to Gemini format.

    Args:
        messages (list): The messages to convert. Each message can be a dictionary with a "content" key. The content can be a string or a list of elements. If it is a string, it will be concatenated to the prompt. If it is a list, each element will be processed based on its type:
            - If the element is a dictionary with a "type" key equal to "text", its "text" value will be concatenated to the prompt.
            - If the element is a dictionary with a "type" key equal to "image_url", its "image_url" value will be added to the list of images.

    Returns:
        tuple: A tuple containing the prompt (a string) and the processed images (a list of objects representing the images).
    """

    try:
        # given messages for gpt-4 vision, convert them for gemini
        # https://github.com/GoogleCloudPlatform/generative-ai/blob/main/gemini/getting-started/intro_gemini_python.ipynb
        prompt = ""
        images: Final = []
        for message in messages:
            if isinstance(message["content"], str):
                prompt += message["content"]
            elif isinstance(message["content"], list):
                # see https://docs.litellm.ai/docs/providers/openai#openai-vision-models
                for element in message["content"]:
                    if isinstance(element, dict):
                        if element["type"] == "text":
                            prompt += element["text"]
                        elif element["type"] == "image_url":
                            image_url = element["image_url"]["url"]
                            images.append(image_url)
        # processing images passed to gemini
        processed_images: Final = []
        for img in images:
            if "https:/" in img:
                # Case 1: Image from URL
                image = _load_image_from_url(img)
                processed_images.append(image)

            else:
                try:
                    from PIL import Image
                except Exception:
                    raise Exception("gemini image conversion failed please run `pip install Pillow`")

                if "base64" in img:
                    # Case 2: Base64 image data
                    import base64
                    import io

                    # Extract the base64 image data
                    base64_data = img.split("base64,")[1]

                    # Decode the base64 image data
                    image_data = base64.b64decode(base64_data)

                    # Load the image from the decoded data
                    image = Image.open(io.BytesIO(image_data))
                else:
                    # Case 3: Image filepath (e.g. temp.jpeg) given
                    image = Image.open(img)
                processed_images.append(image)
        content: Final = [prompt] + processed_images
        return content
    except Exception as e:
        raise e


def gemini_text_image_pt(messages: Sequence[Mapping[str, object]]):
    """
    {
        "contents":[
            {
            "parts":[
                {"text": "What is this picture?"},
                {
                "inline_data": {
                    "mime_type":"image/jpeg",
                    "data": "'$(base64 -w0 image.jpg)'"
                }
                }
            ]
            }
        ]
    }
    """
    prompt = ""
    images: Final = []
    for message in messages:
        if isinstance(message["content"], str):
            prompt += message["content"]
        elif isinstance(message["content"], list):
            # see https://docs.litellm.ai/docs/providers/openai#openai-vision-models
            for element in message["content"]:
                if isinstance(element, dict):
                    if element["type"] == "text":
                        prompt += element["text"]
                    elif element["type"] == "image_url":
                        image_url = element["image_url"]["url"]
                        images.append(image_url)

    content: Final = [prompt] + images
    return content


def azure_text_pt(messages: Sequence[Mapping[str, object]]):
    prompt = ""
    for message in messages:
        if isinstance(message["content"], str):
            prompt += message["content"]
        elif isinstance(message["content"], list):
            # see https://docs.litellm.ai/docs/providers/openai#openai-vision-models
            for element in message["content"]:
                if isinstance(element, dict):
                    if element["type"] == "text":
                        prompt += element["text"]
    return prompt


###### AZURE AI #######
def stringify_json_tool_call_content(messages: list[AllMessageValues]) -> list[AllMessageValues]:
    """

    - Check 'content' in tool role -> convert to dict (if not) -> stringify

    Done for azure_ai/cohere calls to handle results of a tool call
    """

    for m in messages:
        if m["role"] == "tool" and isinstance(m["content"], str):
            # check if content is a valid json object
            try:
                json.loads(m["content"])
            except json.JSONDecodeError:
                m["content"] = json.dumps({"result": m["content"]})

    return messages


###### AMAZON BEDROCK #######

from email.message import Message

import httpx

from litellm.types.llms.bedrock import (
    BedrockConverseReasoningContentBlock,
    BedrockConverseReasoningSigner,
    BedrockConverseReasoningTarget,
    BedrockConverseReasoningTextBlock,
    BedrockToolSpec,
    SearchResultBlock,
)
from litellm.types.llms.bedrock import ContentBlock as BedrockContentBlock
from litellm.types.llms.bedrock import DocumentBlock as BedrockDocumentBlock
from litellm.types.llms.bedrock import ImageBlock as BedrockImageBlock
from litellm.types.llms.bedrock import S3Location as BedrockS3Location
from litellm.types.llms.bedrock import SourceBlock as BedrockSourceBlock
from litellm.types.llms.bedrock import ToolBlock as BedrockToolBlock
from litellm.types.llms.bedrock import ToolResultBlock as BedrockToolResultBlock
from litellm.types.llms.bedrock import (
    ToolResultContentBlock as BedrockToolResultContentBlock,
)
from litellm.types.llms.bedrock import ToolUseBlock as BedrockToolUseBlock
from litellm.types.llms.bedrock import VideoBlock as BedrockVideoBlock


def _parse_content_type(content_type: str) -> str:
    m: Final = Message()
    m["content-type"] = content_type
    return m.get_content_type()


def parse_mime_type(base64_data: str) -> str | None:
    mime_type_match: Final = re.match(r"data:(.*?);base64", base64_data)
    if mime_type_match:
        return mime_type_match.group(1)
    else:
        return None


_parse_mime_type = parse_mime_type


_STORED_CUT_MARKER: Final = re.compile(LITELLM_TRUNCATION_MARKER_PATTERN)
_STORED_CUT_DATA_URL_MESSAGE: Final = (
    "Bedrock Converse cannot send this file or image, because LiteLLM stored it in its spend logs cut to the "
    "MAX_STRING_LENGTH_PROMPT_IN_DB limit. Send the file again, which for a previous_response_id follow-up means "
    "sending the whole conversation in input without previous_response_id, or ask the proxy admin to raise "
    "MAX_STRING_LENGTH_PROMPT_IN_DB."
)
_UNREADABLE_DATA_URL_MESSAGE: Final = (
    "Bedrock Converse cannot read this base64 data URL. "
    "Send it as `data:<media type>;base64,<data>`, with exactly one comma, right before the data."
)


class BedrockImageProcessor:
    """Handles both sync and async image processing for Bedrock conversations."""

    @staticmethod
    def _post_call_image_processing(response: httpx.Response, image_url: str = "") -> tuple[str, str]:
        # Check the response's content type to ensure it is an image
        content_type: str | None = header_value(response.headers, "content-type")

        # Use helper function to infer content type with fallback logic
        content_type = infer_content_type_from_url_and_content(
            url=image_url,
            content=response.content,
            current_content_type=content_type,
        )

        content_type = _parse_content_type(content_type)

        # Convert the image content to base64 bytes
        base64_bytes: Final = base64.b64encode(response.content).decode("utf-8")

        return base64_bytes, content_type

    @staticmethod
    async def get_image_details_async(image_url: str) -> tuple[str, str]:
        try:
            client: Final = get_async_httpx_client(
                llm_provider=httpxSpecialProvider.PromptFactory,
                params={"concurrent_limit": 1},
            )
            # Send a GET request to the image URL
            response: Final[httpx.Response] = await async_safe_get(client, image_url)
            response.raise_for_status()  # Raise an exception for HTTP errors

            return BedrockImageProcessor._post_call_image_processing(response, image_url)

        except Exception as e:
            raise e

    @staticmethod
    def get_image_details(image_url: str) -> tuple[str, str]:
        try:
            client: Final = HTTPHandler(concurrent_limit=1)
            # Send a GET request to the image URL
            response: Final[httpx.Response] = safe_get(client, image_url)
            response.raise_for_status()  # Raise an exception for HTTP errors

            return BedrockImageProcessor._post_call_image_processing(response, image_url)

        except Exception as e:
            raise e

    @staticmethod
    def _parse_base64_image(image_url: str) -> tuple[str, str, str]:
        """Parse base64 encoded image data."""
        if LITELLM_TRUNCATED_PAYLOAD_FIELD in image_url and _STORED_CUT_MARKER.search(image_url):
            raise litellm.BadRequestError(message=_STORED_CUT_DATA_URL_MESSAGE, model="", llm_provider="bedrock")
        image_metadata, separator, img_without_base_64 = image_url.partition(",")
        if not separator or "," in img_without_base_64:
            raise litellm.BadRequestError(message=_UNREADABLE_DATA_URL_MESSAGE, model="", llm_provider="bedrock")

        # Extract MIME type using regular expression
        mime_type_match: Final = re.match(r"data:(.*?);base64", image_metadata)

        if mime_type_match:
            mime_type = mime_type_match.group(1)
            mime_type = mime_type.split(";")[0]
            image_format = mime_type.split("/")[1]
        else:
            mime_type = "image/jpeg"
            image_format = "jpeg"

        return img_without_base_64, mime_type, image_format

    @staticmethod
    def validate_format(mime_type: str, image_format: str) -> str:
        """Validate image format and mime type for both images and documents."""

        supported_image_formats: Final = litellm.AmazonConverseConfig().get_supported_image_types()
        supported_doc_formats: Final = litellm.AmazonConverseConfig().get_supported_document_types()
        supported_video_formats: Final = litellm.AmazonConverseConfig().get_supported_video_types()

        document_types: Final = ["application", "text"]
        is_document: Final = any(mime_type.startswith(doc_type) for doc_type in document_types)

        supported_image_and_video_formats: Final[list[str]] = supported_video_formats + supported_image_formats

        if is_document:
            return BedrockImageProcessor._get_document_format(
                mime_type=mime_type, supported_doc_formats=supported_doc_formats
            )

        else:
            #########################################################
            # Check if image_format is an image or video
            #########################################################
            if image_format not in supported_image_and_video_formats:
                raise ValueError(
                    f"Unsupported image format: {image_format}. Supported formats: {supported_image_and_video_formats}"
                )
            return image_format

    _validate_format = validate_format

    @staticmethod
    def _get_document_format(mime_type: str, supported_doc_formats: Sequence[str]) -> str:
        """
        Get the document format from the mime type

        - Primary method - uses `mimetypes.guess_all_extensions`
        - Fallback method - uses `get_file_extension_from_mime_type`

        Relevant Issue: https://github.com/BerriAI/litellm/issues/12260

        `mimetypes` is not available in docker containers, so we fallback to `get_file_extension_from_mime_type`

        Args:
            mime_type: The mime type of the document
            supported_doc_formats: The supported document formats for the current model

        Returns:
            The document format
        """
        valid_extensions: list[str] | None = None
        potential_extensions: Final = mimetypes.guess_all_extensions(mime_type, strict=False)
        valid_extensions = [ext[1:] for ext in potential_extensions if ext[1:] in supported_doc_formats]

        # Fallback to types/files.py if mimetypes doesn't return valid extensions
        #################
        # litellm runs on docker containers and `mimetypes` depends on the installed mimetypes of the OS
        # we fallback to well known mime types in types/files.py if mimetypes doesn't return valid extensions
        if not valid_extensions:
            try:
                fallback_extension: Final = get_file_extension_from_mime_type(mime_type)
                if fallback_extension in supported_doc_formats:
                    valid_extensions = [fallback_extension]
            except ValueError:
                # Neither mimetypes nor files.py could handle this MIME type
                # get_file_extension_from_mime_type raises ValueError if the mime type is not supported
                pass

        if not valid_extensions:
            raise ValueError(
                f"No supported extensions for MIME type: {mime_type}. Supported formats: {supported_doc_formats}"
            )

        # Use first valid extension instead of provided image_format
        return valid_extensions[0]

    @staticmethod
    def _create_bedrock_block(source: BedrockSourceBlock, mime_type: str, image_format: str) -> BedrockContentBlock:
        """Create appropriate Bedrock content block based on mime type."""
        document_types: Final = ["application", "text"]
        is_document: Final = any(mime_type.startswith(doc_type) for doc_type in document_types)

        supported_video_formats: Final = litellm.AmazonConverseConfig().get_supported_video_types()
        is_video: Final = any(image_format.startswith(video_type) for video_type in supported_video_formats)

        HASH_SAMPLE_BYTES: Final = 64 * 1024  # hash up to 64 KB of data

        if is_document:
            s3_location: Final = source.get("s3Location")
            hashed_content: Final = s3_location["uri"] if s3_location is not None else source.get("bytes") or ""
            # Remove whitespace/newlines so base64 variations hash identically
            normalized: Final = "".join(hashed_content.split()).encode("utf-8")

            # --- Use only the first 64 KB for speed ---
            if len(normalized) <= HASH_SAMPLE_BYTES:
                sample = normalized
            else:
                sample = normalized[:HASH_SAMPLE_BYTES]

            # --- Compute deterministic hash (sample + total length) ---
            hasher: Final = hashlib.sha256()
            hasher.update(sample)
            hasher.update(str(len(normalized)).encode("utf-8"))  # include full length for uniqueness
            full_hash: Final = hasher.hexdigest()
            content_hash: Final = full_hash[:16]  # short deterministic ID

            document_name: Final = f"DocumentPDFmessages_{content_hash}_{image_format}"

            # --- Return content block ---
            return BedrockContentBlock(
                document=BedrockDocumentBlock(
                    source=source,
                    format=image_format,
                    name=document_name,
                )
            )
        elif is_video:
            return BedrockContentBlock(
                video=BedrockVideoBlock(
                    source=source, format=_CONVERSE_VIDEO_FORMAT_NAMES.get(image_format, image_format)
                )
            )
        else:
            return BedrockContentBlock(image=BedrockImageBlock(source=source, format=image_format))

    @staticmethod
    def _s3_key_mime_type(uri: str) -> str | None:
        extension: Final = PurePosixPath(uri).suffix.removeprefix(".").lower()
        if not extension:
            return None
        config: Final = litellm.AmazonConverseConfig()
        if extension in config.get_supported_image_types():
            return f"image/{extension}"
        if extension in config.get_supported_video_types():
            return f"video/{extension}"
        try:
            return get_file_mime_type_from_extension(extension)
        except ValueError:
            return None

    @classmethod
    def _create_s3_block(cls, uri: str, format: str | None, bucket_owner: str | None) -> BedrockContentBlock:
        declared_type: Final = format or cls._s3_key_mime_type(uri)
        if declared_type is None:
            raise litellm.BadRequestError(
                message=f"Cannot tell the media type of {uri} from its file extension. "
                "Set the part's `format` to its MIME type, e.g. `image/png`.",
                model="",
                llm_provider="bedrock",
            )
        mime_type: Final = declared_type.partition(";")[0].strip().lower()
        if mime_type.startswith("audio/"):
            raise litellm.BadRequestError(
                message=f"Bedrock Converse does not accept {uri} as {mime_type}. "
                "Audio is not one of its image, document, or video formats.",
                model="",
                llm_provider="bedrock",
            )
        try:
            subtype: Final = mime_type.partition("/")[2]
            image_format: Final = cls.validate_format(mime_type, _S3_MIME_SUBTYPE_FORMATS.get(subtype, subtype))
        except ValueError as e:
            raise litellm.BadRequestError(
                message=f"Bedrock Converse does not accept {uri} as {mime_type}. {e}",
                model="",
                llm_provider="bedrock",
            ) from e
        s3_location: Final = (
            BedrockS3Location(uri=uri) if bucket_owner is None else BedrockS3Location(uri=uri, bucketOwner=bucket_owner)
        )
        return cls._create_bedrock_block(BedrockSourceBlock(s3Location=s3_location), mime_type, image_format)

    @classmethod
    def process_image_sync(
        cls, image_url: str, format: str | None = None, bucket_owner: str | None = None
    ) -> BedrockContentBlock:
        """Synchronous image processing."""

        if is_s3_uri(image_url):
            return cls._create_s3_block(image_url, format, bucket_owner)
        if "base64" in image_url and not image_url.startswith(("http://", "https://")):
            img_bytes, mime_type, image_format = cls._parse_base64_image(image_url)
        elif "http://" in image_url or "https://" in image_url:
            img_bytes, mime_type = BedrockImageProcessor.get_image_details(image_url)
            image_format = mime_type.split("/")[1]
        else:
            raise ValueError("Unsupported image type. Expected either image url or base64 encoded string")

        if format:
            mime_type = format
            image_format = mime_type.split("/")[1]

        image_format = cls.validate_format(mime_type, image_format)
        return cls._create_bedrock_block(BedrockSourceBlock(bytes=img_bytes), mime_type, image_format)

    @classmethod
    async def process_image_async(
        cls, image_url: str, format: str | None = None, bucket_owner: str | None = None
    ) -> BedrockContentBlock:
        """Asynchronous image processing."""

        if is_s3_uri(image_url):
            return cls._create_s3_block(image_url, format, bucket_owner)
        if "base64" in image_url and not image_url.startswith(("http://", "https://")):
            img_bytes, mime_type, image_format = cls._parse_base64_image(image_url)
        elif "http://" in image_url or "https://" in image_url:
            img_bytes, mime_type = await BedrockImageProcessor.get_image_details_async(image_url)
            image_format = mime_type.split("/")[1]
        else:
            raise ValueError("Unsupported image type. Expected either image url or base64 encoded string")

        if format:  # override with user-defined params
            mime_type = format
            image_format = mime_type.split("/")[1]

        image_format = cls.validate_format(mime_type, image_format)
        return cls._create_bedrock_block(BedrockSourceBlock(bytes=img_bytes), mime_type, image_format)


def _bedrock_argument_object_count(arguments: object) -> int:
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS,
        split_concatenated_json_objects,
    )

    if not isinstance(arguments, str) or not arguments.strip():
        return 1
    try:
        json.loads(arguments)
    except json.JSONDecodeError:
        return min(max(len(split_concatenated_json_objects(arguments)), 1), MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS)
    return 1


def _bedrock_split_tool_use_ids(
    tool_id: str, object_count: int, split_tool_use_ids: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    reserved: Final = split_tool_use_ids.get(tool_id, ())
    ids: Final = (
        (tool_id, *reserved[: object_count - 1])
        if len(reserved) >= object_count - 1
        else (tool_id, *(f"{tool_id}_{index}" for index in range(1, object_count)))
    )
    return tuple(_sanitize_bedrock_tool_use_id(block_id) for block_id in ids)


def _bedrock_tool_results_for_split_ids(
    tool_result: BedrockContentBlock, split_ids: Sequence[str]
) -> tuple[BedrockContentBlock, ...]:
    result: Final = tool_result.get("toolResult")
    if result is None:
        return ()
    return tuple(
        BedrockContentBlock(toolResult={**result, "toolUseId": _sanitize_bedrock_tool_use_id(split_id)})
        for split_id in split_ids
    )


def _convert_to_bedrock_tool_call_invoke(
    tool_calls: list,
    model: str | None = None,
    deployment_model: str | None = None,
    model_info: Mapping[str, object] | None = None,
    split_tool_use_ids: Mapping[str, tuple[str, ...]] = _NO_SPLIT_TOOL_USE_IDS,
) -> list[BedrockContentBlock]:
    """
    OpenAI tool invokes:
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_abc123",
          "type": "function",
          "function": {
            "name": "get_current_weather",
            "arguments": "{\n\"location\": \"Boston, MA\"\n}"
          }
        }
      ]
    },
    """
    """
    Bedrock tool invokes: 
    [   
        {
            "role": "assistant",
            "toolUse": {
                "input": {"location": "Boston, MA", ..},
                "name": "get_current_weather",
                "toolUseId": "call_abc123"
            }
        }
    ]
    """
    """
    - json.loads argument
    - extract name 
    - extract id
    """
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS,
        split_concatenated_json_objects,
    )

    try:
        _parts_list: Final[list[BedrockContentBlock]] = []
        for tool in tool_calls:
            if "function" in tool:
                tool_id = tool["id"]
                name = make_valid_bedrock_tool_name(tool["function"].get("name", ""))
                arguments = tool["function"].get("arguments", "")

                if not arguments or not arguments.strip():
                    arguments_dict = {}
                else:
                    try:
                        decoded_arguments = as_str_mapping(_DECODED_JSON.validate_python(json.loads(arguments)))
                        # Ensure arguments_dict is always a dict
                        # (Bedrock requires toolUse.input to be an object).
                        # Some providers return arguments: '""' which
                        # json.loads decodes to a bare string.
                        if decoded_arguments is None:
                            arguments_dict = {}
                        else:
                            arguments_dict = dict(decoded_arguments)
                    except json.JSONDecodeError:
                        # The model may return multiple JSON objects
                        # concatenated in a single arguments string, e.g.
                        #   '{"cmd":"a"}{"cmd":"b"}{"cmd":"c"}'
                        # Split them and emit one toolUse block per object.
                        # Fixes: https://github.com/BerriAI/litellm/issues/20543
                        parsed_objects = split_concatenated_json_objects(arguments)
                        if len(parsed_objects) > MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS:
                            raise ValueError(
                                f"Tool call '{name}' carries {len(parsed_objects)} concatenated JSON argument objects, "
                                f"more than the {MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS} supported"
                            ) from None
                        if parsed_objects:
                            # First object keeps the original tool id.
                            for block_id, obj in zip(
                                _bedrock_split_tool_use_ids(tool_id, len(parsed_objects), split_tool_use_ids),
                                parsed_objects,
                                strict=True,
                            ):
                                bedrock_tool = BedrockToolUseBlock(input=obj, name=name, toolUseId=block_id)
                                _parts_list.append(BedrockContentBlock(toolUse=bedrock_tool))
                            # cache_control applies to the whole original
                            # tool call; attach after the last split block.
                            if tool.get("cache_control", None) is not None:
                                _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                                    {"cache_control": tool["cache_control"]},
                                    block_type="content_block",
                                    model=model,
                                    deployment_model=deployment_model,
                                    model_info=model_info,
                                )
                                if _cache_point_block is not None:
                                    _parts_list.append(_cache_point_block)
                            continue
                        # Fallback: no objects extracted — use empty dict.
                        arguments_dict = {}

                bedrock_tool = BedrockToolUseBlock(
                    input=arguments_dict, name=name, toolUseId=_sanitize_bedrock_tool_use_id(tool_id)
                )
                bedrock_content_block = BedrockContentBlock(toolUse=bedrock_tool)
                _parts_list.append(bedrock_content_block)

                # Check for cache_control and add a separate cachePoint block
                if tool.get("cache_control", None) is not None:
                    cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                        {"cache_control": tool["cache_control"]},
                        block_type="content_block",
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                    )
                    if cache_point_block is not None:
                        _parts_list.append(cache_point_block)
        return _parts_list
    except Exception as e:
        tool_call_ids: Final = tuple(tool.get("id") for tool in tool_calls if isinstance(tool, dict))
        raise litellm.BadRequestError(
            message=f"Unable to convert openai tool calls with ids={tool_call_ids} to bedrock tool calls. "
            f"Received error={e}",
            model=model or "",
            llm_provider="bedrock",
        ) from e


def _append_bedrock_tool_result_media_block(
    tool_result_content_blocks: list[BedrockToolResultContentBlock],
    processed_block: BedrockContentBlock,
    content: Mapping[str, object],
    content_type: str,
    *,
    drop_params: bool,
) -> None:
    if "image" in processed_block:
        tool_result_content_blocks.append(BedrockToolResultContentBlock(image=processed_block["image"]))
    elif "document" in processed_block:
        tool_result_content_blocks.append(BedrockToolResultContentBlock(document=processed_block["document"]))
    elif "video" in processed_block and "s3Location" in processed_block["video"]["source"]:
        tool_result_content_blocks.append(BedrockToolResultContentBlock(video=processed_block["video"]))
    elif "video" in processed_block and not drop_params:
        raise litellm.BadRequestError(
            message=(
                "Bedrock tool results take a video only from S3. "
                "Use an s3:// URL, move the video to a user message, or set drop_params=True."
            ),
            model="",
            llm_provider="bedrock",
        )
    else:
        verbose_logger.warning(
            "Bedrock Converse: unrecognized BedrockContentBlock keys %s for %s tool-result block %s; dropping.",
            list(processed_block.keys()),
            content_type,
            content,
        )


def _s3_bucket_owner(media: object, url: str) -> str | None:
    fields: Final = as_str_mapping(media)
    owner: Final = fields.get("bucket_owner") if fields is not None else None
    if owner is None or (isinstance(owner, str) and owner):
        return owner
    if not is_s3_uri(url):
        return None
    raise litellm.BadRequestError(
        message=f"`bucket_owner` for {url} must be the AWS account id as a non-empty string, not {owner!r}.",
        model="",
        llm_provider="bedrock",
    )


def _append_bedrock_tool_result_image_url_block(
    tool_result_content_blocks: list[BedrockToolResultContentBlock],
    content: ChatCompletionImageObject,
    *,
    drop_params: bool,
) -> None:
    format: str | None = None
    if isinstance(content["image_url"], dict):
        image_url = content["image_url"]["url"]
        format = content["image_url"].get("format")
    else:
        image_url = content["image_url"]
    processed_block: Final = BedrockImageProcessor.process_image_sync(
        image_url=image_url,
        format=format,
        bucket_owner=_s3_bucket_owner(content["image_url"], image_url),
    )
    _append_bedrock_tool_result_media_block(
        tool_result_content_blocks, processed_block, content, "image_url", drop_params=drop_params
    )


def _append_bedrock_tool_result_file_block(
    tool_result_content_blocks: list[BedrockToolResultContentBlock],
    content: ChatCompletionFileObject,
    *,
    drop_params: bool,
) -> None:
    # Match the user-message path (_process_file_message): accept either
    # file_data (base64 data URI) or file_id (server-side reference / URL).
    file_obj: Final = content.get("file") or ChatCompletionFileObjectFile()
    file_data: Final = file_obj.get("file_data")
    file_id: Final = file_obj.get("file_id")
    if file_data is None and file_id is None:
        raise litellm.BadRequestError(
            message=f"file_data and file_id cannot both be None. Got={content}",
            model="",
            llm_provider="bedrock",
        )
    url: Final = cast(str, file_id or file_data)
    processed_block: Final = BedrockImageProcessor.process_image_sync(
        image_url=url,
        format=file_obj.get("format"),
        bucket_owner=_s3_bucket_owner(file_obj, url),
    )
    _append_bedrock_tool_result_media_block(
        tool_result_content_blocks, processed_block, content, "file", drop_params=drop_params
    )


def _parse_bedrock_tool_result_content_list(
    content_list: list,
    *,
    drop_params: bool,
) -> list[BedrockToolResultContentBlock]:
    tool_result_content_blocks: Final[list[BedrockToolResultContentBlock]] = []
    for content in content_list:
        if content["type"] == "text":
            tool_result_content_blocks.append(BedrockToolResultContentBlock(text=content["text"]))
        elif content["type"] == "image_url":
            _append_bedrock_tool_result_image_url_block(tool_result_content_blocks, content, drop_params=drop_params)
        elif content["type"] == "file":
            _append_bedrock_tool_result_file_block(tool_result_content_blocks, content, drop_params=drop_params)
        elif content["type"] == "tool_reference":
            content_map = cast(dict[str, object], content)  # cast-ok: untyped anthropic json
            tool_name = content_map.get("tool_name")
            if isinstance(tool_name, str):
                tool_result_content_blocks.append(BedrockToolResultContentBlock(text=tool_name))
    return tool_result_content_blocks


_SEARCH_RESULT_CACHE_CONTROL: Final = TypeAdapter(ChatCompletionCachedContent)


def _build_anthropic_search_result_param(element: Mapping[str, object]) -> AnthropicSearchResultParam:
    raw_content: Final = as_object_list(element.get("content"))
    content_blocks: Final[tuple[AnthropicMessagesTextParam, ...]] = (
        tuple(
            AnthropicMessagesTextParam(type="text", text=str(parsed["text"]))
            for block in raw_content
            if (parsed := as_str_mapping(block)) is not None and "text" in parsed
        )
        if raw_content is not None
        else ()
    )
    citations_mapping: Final = as_str_mapping(element.get("citations"))
    citations_enabled: Final[object] = citations_mapping.get("enabled") if citations_mapping is not None else None
    citations_block: Final[CitationsObject | None] = (
        CitationsObject(enabled=citations_enabled) if isinstance(citations_enabled, bool) else None
    )
    raw_cache_control: Final = as_str_mapping(element.get("cache_control"))
    cache_block: Final[ChatCompletionCachedContent | None] = (
        _SEARCH_RESULT_CACHE_CONTROL.validate_python(raw_cache_control) if raw_cache_control is not None else None
    )
    if citations_block is not None and cache_block is not None:
        return AnthropicSearchResultParam(
            type="search_result",
            source=str(element.get("source", "")),
            title=str(element.get("title", "")),
            content=list(content_blocks),
            citations=citations_block,
            cache_control=cache_block,
        )
    if citations_block is not None:
        return AnthropicSearchResultParam(
            type="search_result",
            source=str(element.get("source", "")),
            title=str(element.get("title", "")),
            content=list(content_blocks),
            citations=citations_block,
        )
    if cache_block is not None:
        return AnthropicSearchResultParam(
            type="search_result",
            source=str(element.get("source", "")),
            title=str(element.get("title", "")),
            content=list(content_blocks),
            cache_control=cache_block,
        )
    return AnthropicSearchResultParam(
        type="search_result",
        source=str(element.get("source", "")),
        title=str(element.get("title", "")),
        content=list(content_blocks),
    )


def _convert_search_result_part_to_bedrock_block(element: Mapping[str, object]) -> BedrockContentBlock:
    raw_content: Final = as_object_list(element.get("content"))
    bedrock_content: Final[tuple[Mapping[str, str], ...]] = (
        tuple(
            {"text": str(parsed["text"])}
            for block in raw_content
            if (parsed := as_str_mapping(block)) is not None and "text" in parsed
        )
        if raw_content is not None
        else ()
    )
    citations_mapping: Final = as_str_mapping(element.get("citations"))
    citations_enabled: Final[object] = citations_mapping.get("enabled") if citations_mapping is not None else None
    if isinstance(citations_enabled, bool):
        return BedrockContentBlock(
            searchResult=SearchResultBlock(
                source=str(element.get("source", "")),
                title=str(element.get("title", "")),
                content=[dict(block) for block in bedrock_content],
                citations={"enabled": citations_enabled},
            )
        )
    return BedrockContentBlock(
        searchResult=SearchResultBlock(
            source=str(element.get("source", "")),
            title=str(element.get("title", "")),
            content=[dict(block) for block in bedrock_content],
        )
    )


def _build_bedrock_tool_result_content_blocks(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    *,
    drop_params: bool,
) -> tuple[list[BedrockToolResultContentBlock], bool]:
    # Optional OpenAI tool-message extension:
    # allow structured Bedrock search results on tool messages and map them
    # directly to toolResult.content[].searchResult for Converse API.
    #
    # If `search_results` is present, we intentionally prefer it over `content`
    # to avoid generating mixed text + searchResult blocks.
    search_results: Final = message.get("search_results")
    if isinstance(search_results, list):
        tool_result_content_blocks: Final[list[BedrockToolResultContentBlock]] = []
        for result in search_results:
            if not isinstance(result, dict):
                continue
            tool_result_content_blocks.append(
                BedrockToolResultContentBlock(searchResult=cast(SearchResultBlock, result))
            )
        if tool_result_content_blocks:
            return tool_result_content_blocks, True

    message_content: Final = message.get("content")
    if isinstance(message_content, str):
        return [BedrockToolResultContentBlock(text=message_content)], False
    if isinstance(message_content, list):
        return _parse_bedrock_tool_result_content_list(message_content, drop_params=drop_params), False
    return [], False


def _convert_to_bedrock_tool_call_result(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    drop_params: bool = False,
) -> BedrockContentBlock:
    """
    OpenAI message with a tool result looks like:
    {
        "tool_call_id": "tool_1",
        "role": "tool",
        "name": "get_current_weather",
        "content": "function result goes here",
    },

    OpenAI message with a function call result looks like:
    {
        "role": "function",
        "name": "get_current_weather",
        "content": "function result goes here",
    }
    """
    """
    Bedrock result looks like this: 
    {
        "role": "user",
        "content": [
            {
                "toolResult": {
                    "toolUseId": "tooluse_kZJMlvQmRJ6eAyJE5GIl7Q",
                    "content": [
                        {
                            "json": {
                                "song": "Elemental Hotel",
                                "artist": "8 Storey Hike"
                            }
                        }
                    ]
                }
            }
        ]
    }
    """
    """
    - 
    """
    tool_result_content_blocks, used_search_results = _build_bedrock_tool_result_content_blocks(
        message, drop_params=drop_params
    )

    message.get("name", "")
    id: Final = _sanitize_bedrock_tool_use_id(str(message.get("tool_call_id", str(uuid.uuid4()))))

    tool_result: Final = BedrockToolResultBlock(content=tool_result_content_blocks, toolUseId=id)
    if used_search_results:
        tool_result["status"] = "success"

    content_block: Final = BedrockContentBlock(toolResult=tool_result)

    return content_block


def _reasoning_identity(block: BedrockContentBlock) -> tuple[object, ...] | None:
    match block:
        case {"reasoningContent": {"redactedContent": redacted}}:
            return ("redacted_thinking", redacted)
        case {"reasoningContent": {"reasoningText": {"signature": str() as signature}}} if signature:
            return ("thinking", signature)
        case _:
            return None


def _deduplicate_bedrock_content_blocks(
    blocks: list[BedrockContentBlock],
    block_key: str,
    id_key: str = "toolUseId",
) -> list[BedrockContentBlock]:
    """
    Remove duplicate content blocks that share the same ID under ``block_key``.

    Bedrock requires all toolResult and toolUse IDs within a single message to
    be unique.  When merging consecutive messages, duplicates can occur if the
    same tool_call_id appears multiple times in conversation history.

    When duplicates exist, the first occurrence is retained and subsequent ones
    are discarded.  A warning is logged for every dropped block so that
    upstream duplication bugs remain visible.

    Blocks that do not contain ``block_key`` (e.g., cachePoint, text) are
    always preserved.

    Args:
        blocks: The list of Bedrock content blocks to deduplicate.
        block_key: The dict key to inspect (e.g. ``"toolResult"`` or ``"toolUse"``).
        id_key: The nested key that holds the unique ID (default ``"toolUseId"``).
    """
    seen_ids: Final[set[str]] = set()
    deduplicated: Final[list[BedrockContentBlock]] = []
    for block in blocks:
        keyed = block.get(block_key)
        if keyed is not None and isinstance(keyed, dict):
            block_id = keyed.get(id_key)
            if block_id:
                if block_id in seen_ids:
                    verbose_logger.warning(
                        "Bedrock Converse: dropping duplicate %s block with "
                        "%s=%s. This may indicate duplicate tool messages in "
                        "conversation history.",
                        block_key,
                        id_key,
                        block_id,
                    )
                    continue
                seen_ids.add(block_id)
        deduplicated.append(block)
    return deduplicated


@dataclass(frozen=True, slots=True)
class _AnsweredBedrockToolResult:
    sent: list[BedrockToolResultBlock]  # mutable-ok: search results cannot share a toolResult with other content
    outputs: list[Sequence[BedrockToolResultContentBlock]]  # mutable-ok: grows as later outputs fold into `sent`


def _on_a_new_line(
    sent: Sequence[BedrockToolResultContentBlock], later: Sequence[BedrockToolResultContentBlock]
) -> Sequence[BedrockToolResultContentBlock]:
    """
    Models read the text parts of one toolResult as one string, so "41" then "7" would arrive as "417". Parts of
    other kinds do not separate them, some models get those moved out of the toolResult.
    """
    if not any("text" in part for part in sent):
        return later
    for index, part in enumerate(later):
        match part:
            case {"text": text}:
                return [*later[:index], {**part, "text": "\n" + text}, *later[index + 1 :]]
            case _:
                continue
    return later


def _mixes_search_results(content: Sequence[BedrockToolResultContentBlock]) -> bool:
    return len({"searchResult" in part for part in content}) > 1


def _fold_repeated_bedrock_tool_results(
    tool_content: Sequence[BedrockContentBlock],
    answered: dict[str, _AnsweredBedrockToolResult],  # mutable-ok: records the result answering each ID across calls
) -> list[BedrockContentBlock]:
    kept: Final[list[BedrockContentBlock]] = []  # mutable-ok: built in the loop below
    for block in tool_content:
        tool_result = block.get("toolResult")
        if tool_result is None:
            kept.append(block)
            continue
        answer = answered.setdefault(tool_result["toolUseId"], _AnsweredBedrockToolResult([], []))
        if tool_result["content"] in answer.outputs:
            continue
        target = next(
            (sent for sent in answer.sent if not _mixes_search_results([*sent["content"], *tool_result["content"]])),
            None,
        )
        if target is None:
            sent_ids = {id(sent) for sent in answer.sent}
            if any(id(earlier.get("toolResult")) in sent_ids for earlier in kept):
                continue
            answer.sent.append(tool_result)
            answer.outputs.append(tool_result["content"])
            kept.append(block)
            continue
        verbose_logger.warning(
            "Bedrock Converse: folding repeated toolResult for toolUseId=%s into the first result for that ID.",
            tool_result["toolUseId"],
        )
        answer.outputs.append(tool_result["content"])
        target["content"] = [*target["content"], *_on_a_new_line(target["content"], tool_result["content"])]
        if "status" in tool_result:
            target["status"] = tool_result["status"]
    return kept


def _has_bedrock_tool_result(blocks: Sequence[BedrockContentBlock]) -> bool:
    return any("toolResult" in block for block in blocks)


def _bedrock_documents(contents: Sequence[BedrockMessageBlock]) -> Iterator[BedrockDocumentBlock]:
    for message in contents:
        for block in message.get("content") or []:
            if "document" in block:
                yield block["document"]
            if "toolResult" in block:
                yield from (part["document"] for part in block["toolResult"]["content"] if "document" in part)


def _rename_duplicate_bedrock_document_names(
    contents: list[BedrockMessageBlock],
) -> list[BedrockMessageBlock]:
    """
    Rename duplicate document names across all messages in a Bedrock request.

    Document names are derived from a content hash, so the same file appearing
    in multiple conversation turns produces identical names and Bedrock rejects
    the request with "Messages can not contain duplicate document names".  The
    first occurrence keeps its original name so prompt-cache prefixes stay
    stable; later occurrences get a deterministic positional suffix
    (``_2``, ``_3``, ...), bumped further if the suffixed name already
    belongs to another document (e.g. an organic name ending in ``_2``).
    """
    used_names: Final[set[str]] = set()
    for document in _bedrock_documents(contents):
        if document.get("name"):
            used_names.add(document["name"])

    name_counts: Final[dict[str, int]] = {}
    for document in _bedrock_documents(contents):
        name = document.get("name")
        if not name:
            continue
        count = name_counts.get(name, 0) + 1
        name_counts[name] = count
        if count > 1:
            suffix = count
            new_name = f"{name}_{suffix}"
            while new_name in used_names:
                suffix += 1
                new_name = f"{name}_{suffix}"
            used_names.add(new_name)
            document["name"] = new_name
    return contents


BEDROCK_DOCUMENT_PLACEHOLDER_TEXT: Final = "."


def _with_text_when_document_only(message: BedrockMessageBlock) -> BedrockMessageBlock:
    blocks: Final = message["content"]
    needs_text: Final = (
        message["role"] == "user"
        and any("document" in block for block in blocks)
        and all("text" not in block for block in blocks)
    )
    if not needs_text:
        return message
    placeholder: Final = BedrockContentBlock(text=BEDROCK_DOCUMENT_PLACEHOLDER_TEXT)
    cut: Final = len(blocks) - 1 if "cachePoint" in blocks[-1] else len(blocks)
    return BedrockMessageBlock(role="user", content=[*blocks[:cut], placeholder, *blocks[cut:]])


def _rstripped_text_block(block: BedrockContentBlock) -> BedrockContentBlock | None:
    match block:
        case {"text": str() as text}:
            return BedrockContentBlock(text=text.rstrip())
        case {"guardContent": {"text": {"text": str() as text}}}:
            return BedrockContentBlock(guardContent={"text": {"text": text.rstrip()}})
        case _:
            return None


def _assistant_turn_rstripped(message: BedrockMessageBlock) -> BedrockMessageBlock:
    """Claude on Converse rejects a final assistant turn that ends in whitespace, as the Anthropic path strips it."""
    if message["role"] != "assistant":
        return message
    blocks: Final = message["content"]
    stripped: Final = tuple(_rstripped_text_block(block) for block in blocks)
    last_text_index: Final = max((index for index, block in enumerate(stripped) if block is not None), default=None)
    return BedrockMessageBlock(
        role="assistant",
        content=[
            stripped_block if index == last_text_index and stripped_block is not None else block
            for index, (block, stripped_block) in enumerate(zip(blocks, stripped, strict=True))
        ],
    )


def _ensure_document_messages_have_text(
    contents: list[BedrockMessageBlock],
) -> list[BedrockMessageBlock]:
    """
    Bedrock Converse rejects any user message that carries a document block
    without a sibling text block ("A text block must be included when using
    documents"), e.g. Claude Code sends the PDF as a document-only user turn.
    Inject a placeholder text block, kept ahead of a trailing cachePoint so
    the caller's cache boundary stays the final block.
    """
    return [_with_text_when_document_only(message) for message in contents]


def _thinking_follows_earlier_text(
    assistant_content: Sequence[BedrockContentBlock], message: Mapping[str, object]
) -> bool:
    """
    The Responses API sends a turn that wrote thinking after text back as a text
    message followed by the message with the thinking, whose blocks keep
    ``text_offset`` to say they do not open the turn.
    """
    thinking_blocks: Final = with_forwarded_text_offsets(message, message.get("thinking_blocks"))
    return (
        isinstance(thinking_blocks, (list, tuple))
        and any(
            "text_offset" in block
            for block in map(as_str_mapping, cast("Sequence[object]", thinking_blocks))  # cast-ok: isinstance above
            if block is not None
        )
        and any("text" in block for block in assistant_content)
    )


def _sort_bedrock_assistant_content_blocks(
    blocks: list[BedrockContentBlock],
    *,
    thinking_in_written_order: bool = False,
) -> list[BedrockContentBlock]:
    """
    Sort assistant content blocks so that ``text`` blocks appear before
    ``toolUse`` blocks.

    Bedrock requires all ``text`` blocks to precede any ``toolUse`` blocks
    within an assistant message.  When the Responses API converts
    function_call items before message items, the resulting ``toolUse``
    blocks can end up before ``text`` blocks, causing Bedrock to reject
    the request with a 400 error because the ``toolUse`` → ``toolResult``
    pairing is broken by the intervening ``text`` block.

    Sort order (stable):
      0 - reasoningContent
      1 - text / image / document / video / other non-tool blocks
      2 - toolUse

    A thinking block is signed over the text written before it, so with
    ``thinking_in_written_order`` a ``reasoningContent`` block keeps its place
    among the text blocks. Only a target that takes signed thinking back
    gets this order.
    """

    def _sort_key(block: BedrockContentBlock) -> int:
        if "reasoningContent" in block:
            return 1 if thinking_in_written_order else 0
        if "toolUse" in block:
            return 2
        if "cachePoint" in block:
            # cachePoint blocks are paired with their preceding toolUse block.
            # Same key as toolUse so Python's stable sort keeps them together.
            return 2
        return 1

    ordered: Final = sorted(blocks, key=_sort_key)
    return _cache_points_ahead_of_reasoning(ordered) if thinking_in_written_order else ordered


def _cache_points_ahead_of_reasoning(
    blocks: Sequence[BedrockContentBlock],
) -> list[BedrockContentBlock]:  # mutable-ok: the Converse message content is a list
    """
    Bedrock rejects a cache point placed right after a reasoning block, so a
    cache point that lands there moves back to the text it was set on.
    """
    placed: Final[list[BedrockContentBlock]] = []  # mutable-ok: built in order below
    for block in blocks:
        if "cachePoint" in block and placed and "reasoningContent" in placed[-1]:
            reasoning_start = next(
                (index + 1 for index in range(len(placed) - 1, -1, -1) if "reasoningContent" not in placed[index]),
                0,
            )
            if reasoning_start > 0:
                placed.insert(reasoning_start, block)
                continue
        placed.append(block)
    return placed


def _is_blank_text_block(block: object) -> bool:
    text: Final = message_field(block, "text")
    return message_field(block, "type") in ("text", "guarded_text") and not (isinstance(text, str) and text.strip())


def _has_no_content(message: object) -> bool:
    content: Final = message_field(message, "content")
    blocks: Final = as_object_list(content)
    if blocks is not None:
        return all(map(_is_blank_text_block, blocks))
    return not content or (isinstance(content, str) and not content.strip())


def is_empty_user_message(message: object) -> bool:
    return message_field(message, "role") == "user" and _has_no_content(message)


def continues_empty_user_turns(user_continue_message: object) -> bool:
    return user_continue_message is not None or bool(litellm.modify_params)


def _ends_on_empty_user_turn(
    messages: Sequence[object],
    start: int,
    contents: Sequence[BedrockMessageBlock],
    user_continue_message: ChatCompletionUserMessage | None,
) -> bool:
    if continues_empty_user_turns(user_continue_message):
        return False
    if not contents or contents[-1]["role"] != "assistant":
        return False
    return all(is_empty_user_message(messages[index]) for index in range(start, len(messages)))


def _has_cache_mark(holder: object) -> bool:
    return message_field(holder, "cache_control") is not None


def _cache_mark_holders(message: object) -> Sequence[object]:
    return (message, *(as_object_list(message_field(message, "content")) or ()))


def _first_cache_marked(trailing_messages: Sequence[object]) -> object | None:
    holders: Final = itertools.chain.from_iterable(map(_cache_mark_holders, trailing_messages))
    return next(filter(_has_cache_mark, holders), None)


def _bedrock_placeholder_turn(
    trailing_messages: Sequence[object],
    model: str,
    deployment_model: str | None,
    model_info: Mapping[str, object] | None,
) -> BedrockMessageBlock:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    marked: Final = _first_cache_marked(trailing_messages)
    cache_point: Final = (
        None
        if marked is None
        else AmazonConverseConfig().get_cache_point_block(
            cast(ChatCompletionUserMessage, marked),  # cast-ok: get_cache_point_block only reads cache_control
            block_type="content_block",
            model=model,
            deployment_model=deployment_model,
            model_info=model_info,
        )
    )
    return BedrockMessageBlock(
        role="user",
        content=[BedrockContentBlock(text=EMPTY_TEXT_PLACEHOLDER), *([] if cache_point is None else [cache_point])],
    )


def _insert_assistant_continue_message(
    messages: list[BedrockMessageBlock],
    assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
) -> list[BedrockMessageBlock]:
    """
    Add dummy message between user/tool result blocks.

    Conversation blocks and tool result blocks cannot be provided in the same turn. Issue: https://github.com/BerriAI/litellm/issues/6053
    """
    if assistant_continue_message is not None:
        if isinstance(assistant_continue_message, str):
            messages.append(
                BedrockMessageBlock(
                    role="assistant",
                    content=[BedrockContentBlock(text=assistant_continue_message)],
                )
            )
        elif isinstance(assistant_continue_message, dict):
            text = convert_content_list_to_str(assistant_continue_message)
            messages.append(
                BedrockMessageBlock(
                    role="assistant",
                    content=[BedrockContentBlock(text=text)],
                )
            )
    elif litellm.modify_params:
        text = convert_content_list_to_str(DEFAULT_ASSISTANT_CONTINUE_MESSAGE)
        messages.append(
            BedrockMessageBlock(
                role="assistant",
                content=[
                    BedrockContentBlock(text=text),
                ],
            )
        )
    return messages


def get_user_message_block_or_continue_message(
    message: ChatCompletionUserMessage,
    user_continue_message: ChatCompletionUserMessage | None = None,
) -> ChatCompletionUserMessage:
    """
    Returns the user content block
    if content block is missing or an empty string, then return the default continue message

    Relevant Issue: https://github.com/BerriAI/litellm/issues/7169
    """
    content_block: Final = message.get("content", None)

    if user_continue_message is None and litellm.modify_params is False:
        return skip_empty_text_blocks(message=message)

    if content_block is None or (isinstance(content_block, str) and not content_block.strip()):
        return ChatCompletionUserMessage(**(user_continue_message or DEFAULT_USER_CONTINUE_MESSAGE))

    if isinstance(content_block, str):
        return message

    # Handle list case
    if isinstance(content_block, list):
        """
        CHECK FOR
            "content": [
                {
                "type": "text",
                "text": ""
                }
            ],
        """
        if not content_block:
            return ChatCompletionUserMessage(**(user_continue_message or DEFAULT_USER_CONTINUE_MESSAGE))
        # Create a copy of the message to avoid modifying the original
        modified_content_block: Final = content_block.copy()

        for item in modified_content_block:
            # Check if the list is empty
            if item["type"] == "text":
                if not item["text"].strip():
                    # Replace empty text with continue message
                    _user_continue_message = ChatCompletionUserMessage(
                        **(user_continue_message or DEFAULT_USER_CONTINUE_MESSAGE)
                    )
                    text = convert_content_list_to_str(_user_continue_message)
                    item["text"] = text
                    break
        modified_message: Final = message.copy()
        modified_message["content"] = modified_content_block
        return modified_message

    # Handle unsupported type
    raise ValueError(f"Unsupported content type: {type(content_block)}")


def return_assistant_continue_message(
    assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
) -> ChatCompletionAssistantMessage:
    if assistant_continue_message and isinstance(assistant_continue_message, str):
        return ChatCompletionAssistantMessage(
            role="assistant",
            content=assistant_continue_message,
        )
    elif assistant_continue_message and isinstance(assistant_continue_message, dict):
        return ChatCompletionAssistantMessage(**assistant_continue_message)
    else:
        return DEFAULT_ASSISTANT_CONTINUE_MESSAGE


def _skip_empty_dict_blocks(blocks: list[dict]) -> list[dict]:
    """
    Filter out empty text blocks from a list of dictionaries.

    Args:
        blocks: List of dictionaries representing message content blocks

    Returns:
        Filtered list of non-empty text blocks
    """
    return [item for item in blocks if not (item.get("type") == "text" and not item.get("text", "").strip())]


@overload
def skip_empty_text_blocks(
    message: ChatCompletionAssistantMessage,
) -> ChatCompletionAssistantMessage:
    pass


@overload
def skip_empty_text_blocks(
    message: ChatCompletionUserMessage,
) -> ChatCompletionUserMessage:
    pass


def skip_empty_text_blocks(
    message: ChatCompletionAssistantMessage | ChatCompletionUserMessage,
) -> ChatCompletionAssistantMessage | ChatCompletionUserMessage:
    """
    Skips empty text blocks in message content text blocks.

    Do not insert content here. This is a helper function, which can also be used in base case.
    """
    content_block: Final = message.get("content", None)
    if content_block is None:
        return message
    if (
        isinstance(content_block, str)
        and not content_block.strip()
        and is_non_content_values_set(message)
        and message["role"] == "assistant"
    ):
        modified_message = message.copy()
        modified_message["content"] = None  # user message content cannot be None
        return modified_message
    elif isinstance(content_block, list):
        modified_content_block: Final = _skip_empty_dict_blocks(cast(list[dict], content_block))

        # If no content remains and it's an assistant message, set content to None
        if not modified_content_block and message["role"] == "assistant":
            modified_message = message.copy()
            modified_message["content"] = None
            return modified_message

        modified_message_alt: Final = message.copy()

        # Type-specific casting based on message role
        if message["role"] == "assistant":
            modified_message_alt["content"] = cast(
                list[OpenAIMessageContentListBlock] | None,
                modified_content_block or None,
            )
        elif message["role"] == "user" and modified_content_block is not None:
            modified_message_alt["content"] = cast(list[ChatCompletionTextObject] | None, modified_content_block)

        return modified_message_alt

    return message


def process_empty_text_blocks(
    message: ChatCompletionAssistantMessage,
    assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
) -> ChatCompletionAssistantMessage:
    modified_content_block = message.get("content", None)
    ## BASE CASE ##
    if modified_content_block is None or not isinstance(modified_content_block, list):
        return message

    # Check if all items are empty text blocks
    if all(item["type"] == "text" and not item["text"].strip() for item in modified_content_block):
        # Replace with a single continue message
        _assistant_continue_message: Final = return_assistant_continue_message(assistant_continue_message)
        modified_content_block = [
            {
                "type": "text",
                "text": convert_content_list_to_str(_assistant_continue_message),
            }
        ]
    else:
        # Filter out only empty text blocks, keeping non-empty text and other block types
        modified_content_block = [
            item for item in modified_content_block if not (item["type"] == "text" and not item["text"].strip())
        ]

    modified_message: Final = message.copy()
    modified_message["content"] = cast(
        list[ChatCompletionTextObject] | list[ChatCompletionThinkingBlock],
        modified_content_block,
    )
    return modified_message


def get_assistant_message_block_or_continue_message(
    message: ChatCompletionAssistantMessage,
    assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
) -> ChatCompletionAssistantMessage:
    """
    Returns the user content block
    if content block is an empty string, then return the default continue message

    Relevant Issue: https://github.com/BerriAI/litellm/issues/7169
    """
    content_block: Final = message.get("content", None)

    # Handle Base case
    if content_block is None or (assistant_continue_message is None and litellm.modify_params is False):
        return skip_empty_text_blocks(message=message)

    # Handle string case
    if isinstance(content_block, str):
        # check if content is empty
        if content_block.strip():
            return message
        else:
            if is_non_content_values_set(message):
                modified_message: Final = message.copy()
                modified_message["content"] = None
                return modified_message
            return return_assistant_continue_message(assistant_continue_message)

    # Handle list case
    if isinstance(content_block, list):
        """
        CHECK FOR
            "content": [
                {
                "type": "text",
                "text": ""
                }
            ],
        """
        return process_empty_text_blocks(message=message, assistant_continue_message=assistant_continue_message)

    # Handle unsupported type
    raise ValueError(f"Unsupported content type: {type(content_block)}")


def _non_string_guarded_text(item: object, model: str, llm_provider: str) -> BadRequestError:
    return BadRequestError(
        message=f"Bedrock Converse needs a string `text` in every guarded_text part, got {item!r}",
        model=model,
        llm_provider=llm_provider,
    )


def _guard_content_block(item: object, model: str, llm_provider: str) -> BedrockContentBlock | None:
    match item:
        case {"type": "guarded_text", "text": str() as text}:
            return BedrockContentBlock(guardContent={"text": {"text": text}}) if text.strip() else None
        case {"type": "guarded_text"} if message_field(item, "text"):
            raise _non_string_guarded_text(item, model, llm_provider)
        case _:
            return None


def _user_guard_content_block(item: object, model: str, llm_provider: str) -> BedrockContentBlock:
    match item:
        case {"text": str() as text}:
            return BedrockContentBlock(guardContent={"text": {"text": text}})
        case _:
            raise _non_string_guarded_text(item, model, llm_provider)


class BedrockConverseMessagesProcessor:
    @staticmethod
    def _initial_message_setup(
        messages: list,
        model: str,
        llm_provider: str,
        user_continue_message: ChatCompletionUserMessage | None = None,
    ) -> list:
        # gracefully handle base case of no messages at all
        if len(messages) == 0:
            if user_continue_message is not None:
                messages.append(user_continue_message)
            elif litellm.modify_params:
                messages.append(DEFAULT_USER_CONTINUE_MESSAGE)
            else:
                raise litellm.BadRequestError(
                    message=BAD_MESSAGE_ERROR_STR + "bedrock requires at least one non-system message",
                    model=model,
                    llm_provider=llm_provider,
                )

        # if initial message is assistant message
        if messages[0].get("role") is not None and messages[0]["role"] == "assistant":
            if not messages[0].get("prefix"):
                if user_continue_message is not None:
                    messages.insert(0, user_continue_message)
                elif litellm.modify_params:
                    messages.insert(0, DEFAULT_USER_CONTINUE_MESSAGE)

        # if final message is assistant message
        if messages[-1].get("role") is not None and messages[-1]["role"] == "assistant":
            if not messages[-1].get("prefix"):
                if user_continue_message is not None:
                    messages.append(user_continue_message)
                elif litellm.modify_params:
                    messages.append(DEFAULT_USER_CONTINUE_MESSAGE)
        return messages

    @staticmethod
    async def _bedrock_converse_messages_pt_async(
        messages: list,
        model: str,
        llm_provider: str,
        user_continue_message: ChatCompletionUserMessage | None = None,
        assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
        deployment_model: str | None = None,
        base_model: str | None = None,
        drop_params: bool = False,
        model_info: Mapping[str, object] | None = None,
    ) -> list[BedrockMessageBlock]:
        from litellm.llms.bedrock.common_utils import (
            bedrock_converse_reasoning_target,
            bedrock_converse_rejects_assistant_prefill,
            bedrock_converse_rejects_signed_thinking,
        )

        contents: list[BedrockMessageBlock] = []
        answered_tool_results: Final[dict[str, _AnsweredBedrockToolResult]] = {}  # mutable-ok: tracked across turns
        msg_i = 0
        reasoning_target: Final = bedrock_converse_reasoning_target(model, base_model, model_info)
        drop_signed_thinking: Final = bedrock_converse_rejects_signed_thinking(model, base_model)

        messages = BedrockConverseMessagesProcessor._initial_message_setup(
            messages, model, llm_provider, user_continue_message
        )
        message_objects: Final = cast(Sequence[object], messages)  # cast-ok: the builders take an untyped list
        split_tool_use_ids_by_message: Final = split_tool_use_ids_per_message(
            messages, _bedrock_argument_object_count, _sanitize_bedrock_tool_use_id, "_"
        )
        message_count: Final = len(messages)

        while msg_i < message_count:
            if _ends_on_empty_user_turn(
                message_objects, msg_i, contents, user_continue_message
            ) and bedrock_converse_rejects_assistant_prefill(model, base_model):
                contents.append(_bedrock_placeholder_turn(message_objects[msg_i:], model, deployment_model, model_info))
                break
            user_content: list[BedrockContentBlock] = []
            init_msg_i = msg_i
            ## MERGE CONSECUTIVE USER CONTENT ##
            while msg_i < message_count and messages[msg_i]["role"] == "user":
                message_block = get_user_message_block_or_continue_message(
                    message=messages[msg_i],
                    user_continue_message=user_continue_message,
                )
                message_content = message_block.get("content")
                if isinstance(message_content, list):
                    _parts: list[BedrockContentBlock] = []
                    for element in message_content:
                        if isinstance(element, dict):
                            if element["type"] == "text":
                                _part = BedrockContentBlock(text=element["text"])
                                _parts.append(_part)
                            elif element["type"] == "guarded_text":
                                _parts.append(_user_guard_content_block(element, model, llm_provider))
                            elif element["type"] in ("grounding_source", "query"):
                                # Contextual grounding tags are guardrail metadata; the
                                # model only needs the underlying text, so render them
                                # as plain text on the generate path.
                                _part = BedrockContentBlock(text=element["text"])
                                _parts.append(_part)
                            elif element["type"] == "image_url":
                                format: str | None = None
                                if isinstance(element["image_url"], dict):
                                    image_url = element["image_url"]["url"]
                                    format = element["image_url"].get("format")
                                else:
                                    image_url = element["image_url"]
                                _part = await BedrockImageProcessor.process_image_async(
                                    image_url=image_url,
                                    format=format,
                                    bucket_owner=_s3_bucket_owner(element["image_url"], image_url),
                                )
                                _parts.append(_part)
                            elif element["type"] == "file":
                                _part = await BedrockConverseMessagesProcessor._async_process_file_message(
                                    message=element
                                )
                                _parts.append(_part)
                            elif element["type"] == "document":
                                _part = BedrockConverseMessagesProcessor._process_document_message(element)
                                _parts.append(_part)
                            elif str(element.get("type", "")) == "search_result":
                                _part = _convert_search_result_part_to_bedrock_block(element)
                                _parts.append(_part)
                            _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                                message_block=element,
                                block_type="content_block",
                                model=model,
                                deployment_model=deployment_model,
                                model_info=model_info,
                            )
                            if _cache_point_block is not None:
                                _parts.append(_cache_point_block)
                    user_content.extend(_parts)
                elif message_content and isinstance(message_content, str):
                    _part = BedrockContentBlock(text=message_content)
                    _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                        message_block,
                        block_type="content_block",
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                    )
                    user_content.append(_part)
                    if _cache_point_block is not None:
                        user_content.append(_cache_point_block)

                msg_i += 1
            if user_content:
                if len(contents) > 0 and contents[-1]["role"] == "user":
                    if assistant_continue_message is not None or litellm.modify_params is True:
                        # if last message was a 'user' message, then add a dummy assistant message (bedrock requires alternating roles)
                        contents = _insert_assistant_continue_message(
                            messages=contents,
                            assistant_continue_message=assistant_continue_message,
                        )
                        contents.append(BedrockMessageBlock(role="user", content=user_content))
                    else:
                        verbose_logger.warning(
                            "Potential consecutive user/tool blocks. Trying to merge. If error occurs, please set a 'assistant_continue_message' or set 'modify_params=True' to insert a dummy assistant message for bedrock calls."
                        )
                        contents[-1]["content"].extend(user_content)
                else:
                    contents.append(BedrockMessageBlock(role="user", content=user_content))

            ## MERGE CONSECUTIVE TOOL CALL MESSAGES ##
            tool_content: list[BedrockContentBlock] = []
            while msg_i < message_count and messages[msg_i]["role"] == "tool":
                current_message = messages[msg_i]
                tool_call_result = _convert_to_bedrock_tool_call_result(current_message, drop_params=drop_params)
                tool_content.append(tool_call_result)
                tool_content.extend(
                    _bedrock_tool_results_for_split_ids(
                        tool_call_result,
                        split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i).get(
                            str(message_field(current_message, "tool_call_id")), ()
                        ),
                    )
                )

                # Check if we need to add a separate cachePoint block
                tool_msg_cache_control = None

                # Check for message-level cache_control
                if current_message.get("cache_control", None) is not None:
                    tool_msg_cache_control = current_message["cache_control"]
                # Check for content-level cache_control in list content
                elif isinstance(current_message.get("content"), list):
                    for content_element in current_message["content"]:
                        if isinstance(content_element, dict) and content_element.get("cache_control", None) is not None:
                            tool_msg_cache_control = content_element["cache_control"]
                            break

                # Add a separate cachePoint block if cache_control is present
                if tool_msg_cache_control is not None:
                    cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                        {"cache_control": tool_msg_cache_control},
                        block_type="content_block",
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                    )
                    if cache_point_block is not None:
                        tool_content.append(cache_point_block)

                msg_i += 1
            tool_content = _fold_repeated_bedrock_tool_results(tool_content, answered_tool_results)
            if tool_content:
                # if last message was a 'user' message, then add a blank assistant message (bedrock requires alternating roles)
                if len(contents) > 0 and contents[-1]["role"] == "user":
                    if _has_bedrock_tool_result(tool_content) and (
                        assistant_continue_message is not None or litellm.modify_params is True
                    ):
                        # if last message was a 'user' message, then add a dummy assistant message (bedrock requires alternating roles)
                        contents = _insert_assistant_continue_message(
                            messages=contents,
                            assistant_continue_message=assistant_continue_message,
                        )
                        contents.append(BedrockMessageBlock(role="user", content=tool_content))
                    else:
                        verbose_logger.warning(
                            "Potential consecutive user/tool blocks. Trying to merge. If error occurs, please set a 'assistant_continue_message' or set 'modify_params=True' to insert a dummy assistant message for bedrock calls."
                        )
                        contents[-1]["content"].extend(tool_content)
                else:
                    contents.append(BedrockMessageBlock(role="user", content=tool_content))
            assistant_content: list[BedrockContentBlock] = []
            _thinking_in_written_order = False
            ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
            while msg_i < message_count and messages[msg_i]["role"] == "assistant":
                assistant_message_block = get_assistant_message_block_or_continue_message(
                    message=messages[msg_i],
                    assistant_continue_message=assistant_continue_message,
                )
                _written_content = (
                    None if drop_signed_thinking else _converse_content_in_written_order(assistant_message_block)
                )
                _thinking_in_written_order = (
                    _thinking_in_written_order
                    or _has_thinking_after_text(_written_content)
                    or (
                        not drop_signed_thinking
                        and _thinking_follows_earlier_text(assistant_content, assistant_message_block)
                    )
                )
                _assistant_content = (
                    assistant_message_block.get("content", None) if _written_content is None else _written_content
                )
                thinking_blocks = assistant_message_block.get("thinking_blocks")
                converted_thinking_blocks = (
                    BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
                        ()
                        if _written_content is not None
                        else _thinking_in_replay_order(_assistant_content, thinking_blocks),
                        reasoning_target=reasoning_target,
                        drop_signed=drop_signed_thinking,
                    )
                )
                assistant_content = BedrockConverseMessagesProcessor.add_thinking_blocks_to_assistant_content(
                    thinking_blocks=converted_thinking_blocks,
                    assistant_parts=assistant_content,
                )

                if _assistant_content is not None and isinstance(_assistant_content, list):
                    assistants_parts: list[BedrockContentBlock] = []
                    for element in _assistant_content:
                        if isinstance(element, dict):
                            if (
                                _written_content is not None
                                and (_written_thinking := _as_thinking_block(element)) is not None
                            ):
                                assistants_parts = BedrockConverseMessagesProcessor.add_thinking_blocks_to_assistant_content(
                                    thinking_blocks=BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
                                        (_written_thinking,),
                                        reasoning_target=reasoning_target,
                                        drop_signed=drop_signed_thinking,
                                    ),
                                    assistant_parts=assistants_parts,
                                )
                            elif element["type"] == "text":
                                # Skip completely empty strings to avoid blank content blocks
                                if element.get("text", "").strip():
                                    assistants_part = BedrockContentBlock(text=element["text"])
                                    assistants_parts.append(assistants_part)
                            elif (guard_block := _guard_content_block(element, model, llm_provider)) is not None:
                                assistants_parts.append(guard_block)
                            elif element["type"] == "image_url":
                                if isinstance(element["image_url"], dict):
                                    image_url = element["image_url"]["url"]
                                else:
                                    image_url = element["image_url"]
                                assistants_part = await BedrockImageProcessor.process_image_async(
                                    image_url=image_url,
                                    format=(
                                        element["image_url"].get("format")
                                        if isinstance(element["image_url"], dict)
                                        else None
                                    ),
                                    bucket_owner=_s3_bucket_owner(element["image_url"], image_url),
                                )
                                assistants_parts.append(assistants_part)
                                # Add cache point block for assistant content elements
                        _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                            message_block=cast(OpenAIMessageContentListBlock, element),
                            block_type="content_block",
                            model=model,
                            deployment_model=deployment_model,
                            model_info=model_info,
                        )
                        if _cache_point_block is not None and BedrockConverseMessagesProcessor.keeps_cache_point(
                            element,
                            drop_params=drop_params,
                            reasoning_target=reasoning_target,
                            drop_signed=drop_signed_thinking,
                        ):
                            assistants_parts.append(_cache_point_block)
                    assistant_content.extend(assistants_parts)
                elif _assistant_content is not None and isinstance(_assistant_content, str):
                    # Skip completely empty strings to avoid blank content blocks
                    if _assistant_content.strip():
                        assistant_content.append(BedrockContentBlock(text=_assistant_content))
                    # If content is empty/whitespace, skip it (don't add a placeholder)
                    # Add cache point block for assistant string content
                    _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                        assistant_message_block,
                        block_type="content_block",
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                    )
                    if _cache_point_block is not None:
                        assistant_content.append(_cache_point_block)

                _tool_calls = assistant_message_block.get("tool_calls", [])
                if _tool_calls:
                    assistant_content.extend(
                        _convert_to_bedrock_tool_call_invoke(
                            _tool_calls,
                            model=model,
                            deployment_model=deployment_model,
                            model_info=model_info,
                            split_tool_use_ids=split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i),
                        )
                    )

                msg_i += 1

            assistant_content = list(
                _without_repeated_thinking(
                    _deduplicate_bedrock_content_blocks(assistant_content, "toolUse"), _reasoning_identity
                )
            )
            assistant_content = _sort_bedrock_assistant_content_blocks(
                assistant_content, thinking_in_written_order=_thinking_in_written_order
            )

            if assistant_content:
                contents.append(BedrockMessageBlock(role="assistant", content=assistant_content))
                answered_tool_results.clear()

            if msg_i == init_msg_i:  # prevent infinite loops
                raise litellm.BadRequestError(
                    message=BAD_MESSAGE_ERROR_STR + f"passed in {messages[msg_i]}",
                    model=model,
                    llm_provider=llm_provider,
                )

        converse_messages: Final = _ensure_document_messages_have_text(
            _rename_duplicate_bedrock_document_names(contents)
        )
        if not (reasoning_target == "claude" and converse_messages):
            return converse_messages
        return [*converse_messages[:-1], _assistant_turn_rstripped(converse_messages[-1])]

    @staticmethod
    def translate_thinking_blocks_to_reasoning_content_blocks(
        thinking_blocks: Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
        *,
        reasoning_target: BedrockConverseReasoningTarget = "other",
        drop_signed: bool = False,
    ) -> list[BedrockContentBlock]:
        return [
            BedrockContentBlock(
                reasoningContent=BedrockConverseMessagesProcessor._to_reasoning_content_block(
                    thinking_block, reasoning_target=reasoning_target
                )
            )
            for thinking_block in thinking_blocks
            if not (reasoning_target == "claude" and is_encrypted_reasoning_block(thinking_block))
            and BedrockConverseMessagesProcessor._keeps_signature(
                thinking_block, reasoning_target=reasoning_target, drop_signed=drop_signed
            )
        ]

    @staticmethod
    def keeps_cache_point(
        element: object,
        *,
        drop_params: bool,
        reasoning_target: BedrockConverseReasoningTarget,
        drop_signed: bool,
    ) -> bool:
        match _as_thinking_block(element):
            case None:
                return True
            case thinking_block:
                return not drop_params and BedrockConverseMessagesProcessor._keeps_signature(
                    thinking_block, reasoning_target=reasoning_target, drop_signed=drop_signed
                )

    @staticmethod
    def _keeps_signature(
        thinking_block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
        *,
        reasoning_target: BedrockConverseReasoningTarget,
        drop_signed: bool,
    ) -> bool:
        match thinking_block:
            case {"signature": str() as signature} if signature:
                return BedrockConverseMessagesProcessor._replays_signature(
                    signature, reasoning_target=reasoning_target, drop_signed=drop_signed
                )
            case {"signature": signature} if signature:
                return not (drop_signed or isinstance(reasoning_target, BedrockConverseReasoningSigner))
            case _:
                return True

    @staticmethod
    def _replays_signature(
        signature: str, *, reasoning_target: BedrockConverseReasoningTarget, drop_signed: bool
    ) -> bool:
        match reasoning_target:
            case BedrockConverseReasoningSigner(name=signer):
                signers: Final = converse_reasoning_signature_signers(signature)
                return signers is not None and signer in signers
            case "claude":
                return not is_converse_reasoning_signature(signature)
            case _:
                return not drop_signed

    @staticmethod
    def _to_reasoning_content_block(
        thinking_block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
        *,
        reasoning_target: BedrockConverseReasoningTarget,
    ) -> BedrockConverseReasoningContentBlock:
        match thinking_block, reasoning_target:
            case {"type": "redacted_thinking", "data": str() as data}, "claude" if data.strip() and not (
                is_converse_signed_redacted_reasoning(data)
            ):
                return BedrockConverseReasoningContentBlock(redactedContent=converse_redacted_content(data))
            case {"type": "redacted_thinking", "data": str() as data}, BedrockConverseReasoningSigner(name=signer) if (
                signer in converse_redacted_reasoning_signers(data)
            ):
                return BedrockConverseReasoningContentBlock(redactedContent=data)
            case {"signature": signature}, _ if signature is not None:
                return BedrockConverseReasoningContentBlock(
                    reasoningText=BedrockConverseReasoningTextBlock(
                        text=BedrockConverseMessagesProcessor._thinking_text(thinking_block), signature=signature
                    )
                )
            case _:
                return BedrockConverseReasoningContentBlock(
                    reasoningText=BedrockConverseReasoningTextBlock(
                        text=BedrockConverseMessagesProcessor._thinking_text(thinking_block)
                    )
                )

    @staticmethod
    def _thinking_text(thinking_block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock) -> str:
        match thinking_block:
            case {"thinking": str() as text}:
                return text
            case _:
                return ""

    @staticmethod
    def process_file_message(message: ChatCompletionFileObject) -> BedrockContentBlock:
        file_message: Final = message.get("file")
        if file_message is None:
            raise litellm.BadRequestError(
                message="Content block has type='file' but is missing the required 'file' field",
                model=None,
                llm_provider="bedrock",
            )
        file_data: Final = file_message.get("file_data")
        file_id: Final = file_message.get("file_id")

        if file_data is None and file_id is None:
            raise litellm.BadRequestError(
                message=f"file_data and file_id cannot both be None. Got={message}",
                model="",
                llm_provider="bedrock",
            )
        format: Final = file_message.get("format")
        url: Final = cast(str, file_id or file_data)
        return BedrockImageProcessor.process_image_sync(
            image_url=url, format=format, bucket_owner=_s3_bucket_owner(file_message, url)
        )

    _process_file_message = process_file_message

    @staticmethod
    async def _async_process_file_message(
        message: ChatCompletionFileObject,
    ) -> BedrockContentBlock:
        file_message: Final = message.get("file")
        if file_message is None:
            raise litellm.BadRequestError(
                message="Content block has type='file' but is missing the required 'file' field",
                model=None,
                llm_provider="bedrock",
            )
        file_data: Final = file_message.get("file_data")
        file_id: Final = file_message.get("file_id")
        format: Final = file_message.get("format")
        if file_data is None and file_id is None:
            raise litellm.BadRequestError(
                message=f"file_data and file_id cannot both be None. Got={message}",
                model="",
                llm_provider="bedrock",
            )
        url: Final = cast(str, file_id or file_data)
        return await BedrockImageProcessor.process_image_async(
            image_url=url, format=format, bucket_owner=_s3_bucket_owner(file_message, url)
        )

    @staticmethod
    def _process_document_message(element: dict) -> BedrockContentBlock:
        """Convert a document content block to a Bedrock DocumentBlock.

        Handles the Anthropic-style document format:
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "..."}}
        """
        source: Final = element["source"]
        source_type: Final = source.get("type")
        if source_type != "base64":
            raise ValueError(
                f"Bedrock Converse only supports base64-encoded document sources, got '{source_type}'. "
                "Please convert the document to base64 before sending to Bedrock."
            )
        media_type: Final[str] = source["media_type"]
        data: Final[str] = source["data"]
        doc_format = BedrockImageProcessor.validate_format(mime_type=media_type, image_format=media_type.split("/")[1])

        # Deterministic name using the same hashing pattern as _create_bedrock_block
        HASH_SAMPLE_BYTES: Final = 64 * 1024
        normalized: Final = "".join(data.split()).encode("utf-8")
        sample: Final = normalized[:HASH_SAMPLE_BYTES]
        hasher: Final = hashlib.sha256()
        hasher.update(sample)
        hasher.update(str(len(normalized)).encode("utf-8"))
        content_hash: Final = hasher.hexdigest()[:16]
        document_name: Final = f"Document_{content_hash}_{doc_format}"

        return BedrockContentBlock(
            document=BedrockDocumentBlock(
                source=BedrockSourceBlock(bytes=data),
                format=doc_format,
                name=document_name,
            )
        )

    @staticmethod
    def add_thinking_blocks_to_assistant_content(
        thinking_blocks: list[BedrockContentBlock],
        assistant_parts: list[BedrockContentBlock],
    ) -> list[BedrockContentBlock]:
        """
        If contains 'signature', it is a thinking block.
        If missing 'signature', it is a text block - e.g. when using a non-anthropic model.

        Handle error raised by bedrock if thinking blocks are provided for a non-thinking model (e.g. nova with tool use)

        Relevant Issue: https://github.com/BerriAI/litellm/issues/9063
        """
        filtered_thinking_blocks: Final = []
        for block in thinking_blocks:
            reasoning_content = block.get("reasoningContent", None)
            reasoning_text = reasoning_content.get("reasoningText", None) if reasoning_content is not None else None
            if reasoning_text and not reasoning_text.get("signature"):
                reasoning_text_text = reasoning_text["text"]
                if reasoning_text_text.strip():
                    assistants_part = BedrockContentBlock(text=reasoning_text_text)
                    assistant_parts.append(assistants_part)
            else:
                filtered_thinking_blocks.append(block)
        if len(filtered_thinking_blocks) > 0:
            assistant_parts.extend(filtered_thinking_blocks)
        return assistant_parts


def _bedrock_converse_messages_pt(
    messages: list,
    model: str,
    llm_provider: str,
    user_continue_message: ChatCompletionUserMessage | None = None,
    assistant_continue_message: str | ChatCompletionAssistantMessage | None = None,
    deployment_model: str | None = None,
    base_model: str | None = None,
    drop_params: bool = False,
    model_info: Mapping[str, object] | None = None,
) -> list[BedrockMessageBlock]:
    """
    Converts given messages from OpenAI format to Bedrock format

    - Roles must alternate b/w 'user' and 'model' (same as anthropic -> merge consecutive roles)
    - Please ensure that function response turn comes immediately after a function call turn
    - Conversation blocks and tool result blocks cannot be provided in the same turn. Issue: https://github.com/BerriAI/litellm/issues/6053
    """
    from litellm.llms.bedrock.common_utils import (
        bedrock_converse_reasoning_target,
        bedrock_converse_rejects_assistant_prefill,
        bedrock_converse_rejects_signed_thinking,
    )

    contents: list[BedrockMessageBlock] = []
    answered_tool_results: Final[dict[str, _AnsweredBedrockToolResult]] = {}  # mutable-ok: tracked across turns
    msg_i = 0
    reasoning_target: Final = bedrock_converse_reasoning_target(model, base_model, model_info)
    drop_signed_thinking: Final = bedrock_converse_rejects_signed_thinking(model, base_model)

    messages = BedrockConverseMessagesProcessor._initial_message_setup(
        messages, model, llm_provider, user_continue_message
    )
    message_objects: Final = cast(Sequence[object], messages)  # cast-ok: the builders take an untyped list
    split_tool_use_ids_by_message: Final = split_tool_use_ids_per_message(
        messages, _bedrock_argument_object_count, _sanitize_bedrock_tool_use_id, "_"
    )
    message_count: Final = len(messages)

    while msg_i < message_count:
        if _ends_on_empty_user_turn(
            message_objects, msg_i, contents, user_continue_message
        ) and bedrock_converse_rejects_assistant_prefill(model, base_model):
            contents.append(_bedrock_placeholder_turn(message_objects[msg_i:], model, deployment_model, model_info))
            break
        user_content: list[BedrockContentBlock] = []
        init_msg_i = msg_i
        ## MERGE CONSECUTIVE USER CONTENT ##
        while msg_i < message_count and messages[msg_i]["role"] == "user":
            message_block = get_user_message_block_or_continue_message(
                message=messages[msg_i],
                user_continue_message=user_continue_message,
            )
            message_content = message_block.get("content")
            if isinstance(message_content, list):
                _parts: list[BedrockContentBlock] = []
                for element in message_content:
                    if isinstance(element, dict):
                        if element["type"] == "text":
                            _part = BedrockContentBlock(text=element["text"])
                            _parts.append(_part)
                        elif element["type"] == "guarded_text":
                            _parts.append(_user_guard_content_block(element, model, llm_provider))
                        elif element["type"] in ("grounding_source", "query"):
                            # Contextual grounding tags are guardrail metadata; the
                            # model only needs the underlying text, so render them as
                            # plain text on the generate path.
                            _part = BedrockContentBlock(text=element["text"])
                            _parts.append(_part)
                        elif element["type"] == "image_url":
                            format: str | None = None
                            if isinstance(element["image_url"], dict):
                                image_url = element["image_url"]["url"]
                                format = element["image_url"].get("format")
                            else:
                                image_url = element["image_url"]
                            _part = BedrockImageProcessor.process_image_sync(
                                image_url=image_url,
                                format=format,
                                bucket_owner=_s3_bucket_owner(element["image_url"], image_url),
                            )
                            _parts.append(_part)
                        elif element["type"] == "file":
                            _part = BedrockConverseMessagesProcessor.process_file_message(message=element)
                            _parts.append(_part)
                        elif element["type"] == "document":
                            _part = BedrockConverseMessagesProcessor._process_document_message(element)
                            _parts.append(_part)
                        elif str(element.get("type", "")) == "search_result":
                            _part = _convert_search_result_part_to_bedrock_block(element)
                            _parts.append(_part)
                        _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                            message_block=element,
                            block_type="content_block",
                            model=model,
                            deployment_model=deployment_model,
                            model_info=model_info,
                        )
                        if _cache_point_block is not None:
                            _parts.append(_cache_point_block)
                user_content.extend(_parts)
            elif message_content and isinstance(message_content, str):
                _part = BedrockContentBlock(text=message_content)
                _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                    message_block,
                    block_type="content_block",
                    model=model,
                    deployment_model=deployment_model,
                    model_info=model_info,
                )
                user_content.append(_part)
                if _cache_point_block is not None:
                    user_content.append(_cache_point_block)

            msg_i += 1
        if user_content:
            if len(contents) > 0 and contents[-1]["role"] == "user":
                if assistant_continue_message is not None or litellm.modify_params is True:
                    # if last message was a 'user' message, then add a dummy assistant message (bedrock requires alternating roles)
                    contents = _insert_assistant_continue_message(
                        messages=contents,
                        assistant_continue_message=assistant_continue_message,
                    )
                    contents.append(BedrockMessageBlock(role="user", content=user_content))
                else:
                    verbose_logger.warning(
                        "Potential consecutive user/tool blocks. Trying to merge. If error occurs, please set a 'assistant_continue_message' or set 'modify_params=True' to insert a dummy assistant message for bedrock calls."
                    )
                    contents[-1]["content"].extend(user_content)
            else:
                contents.append(BedrockMessageBlock(role="user", content=user_content))

        ## MERGE CONSECUTIVE TOOL CALL MESSAGES ##
        tool_content: list[BedrockContentBlock] = []
        while msg_i < message_count and messages[msg_i]["role"] == "tool":
            tool_call_result = _convert_to_bedrock_tool_call_result(messages[msg_i], drop_params=drop_params)
            current_message = messages[msg_i]

            # Add the tool result first
            tool_content.append(tool_call_result)
            tool_content.extend(
                _bedrock_tool_results_for_split_ids(
                    tool_call_result,
                    split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i).get(
                        str(message_field(current_message, "tool_call_id")), ()
                    ),
                )
            )

            # Check if we need to add a separate cachePoint block
            tool_msg_cache_control = None

            # Check for message-level cache_control
            if current_message.get("cache_control", None) is not None:
                tool_msg_cache_control = current_message["cache_control"]
            # Check for content-level cache_control in list content
            elif isinstance(current_message.get("content"), list):
                for content_element in current_message["content"]:
                    if isinstance(content_element, dict) and content_element.get("cache_control", None) is not None:
                        tool_msg_cache_control = content_element["cache_control"]
                        break

            # Add a separate cachePoint block if cache_control is present
            if tool_msg_cache_control is not None:
                cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                    {"cache_control": tool_msg_cache_control},
                    block_type="content_block",
                    model=model,
                    deployment_model=deployment_model,
                    model_info=model_info,
                )
                if cache_point_block is not None:
                    tool_content.append(cache_point_block)

            msg_i += 1
        tool_content = _fold_repeated_bedrock_tool_results(tool_content, answered_tool_results)
        if tool_content:
            # if last message was a 'user' message, then add a blank assistant message (bedrock requires alternating roles)
            if len(contents) > 0 and contents[-1]["role"] == "user":
                if _has_bedrock_tool_result(tool_content) and (
                    assistant_continue_message is not None or litellm.modify_params is True
                ):
                    # if last message was a 'user' message, then add a dummy assistant message (bedrock requires alternating roles)
                    contents = _insert_assistant_continue_message(
                        messages=contents,
                        assistant_continue_message=assistant_continue_message,
                    )
                    contents.append(BedrockMessageBlock(role="user", content=tool_content))
                else:
                    verbose_logger.warning(
                        "Potential consecutive user/tool blocks. Trying to merge. If error occurs, please set a 'assistant_continue_message' or set 'modify_params=True' to insert a dummy assistant message for bedrock calls."
                    )
                    contents[-1]["content"].extend(tool_content)
            else:
                contents.append(BedrockMessageBlock(role="user", content=tool_content))
        assistant_content: list[BedrockContentBlock] = []
        _thinking_in_written_order = False
        ## MERGE CONSECUTIVE ASSISTANT CONTENT ##
        while msg_i < message_count and messages[msg_i]["role"] == "assistant":
            assistant_message_block = get_assistant_message_block_or_continue_message(
                message=messages[msg_i],
                assistant_continue_message=assistant_continue_message,
            )
            _written_content = (
                None if drop_signed_thinking else _converse_content_in_written_order(assistant_message_block)
            )
            _thinking_in_written_order = (
                _thinking_in_written_order
                or _has_thinking_after_text(_written_content)
                or (
                    not drop_signed_thinking
                    and _thinking_follows_earlier_text(assistant_content, assistant_message_block)
                )
            )
            _assistant_content = (
                assistant_message_block.get("content", None) if _written_content is None else _written_content
            )
            thinking_blocks = assistant_message_block.get("thinking_blocks")
            converted_thinking_blocks = (
                BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
                    ()
                    if _written_content is not None
                    else _thinking_in_replay_order(_assistant_content, thinking_blocks),
                    reasoning_target=reasoning_target,
                    drop_signed=drop_signed_thinking,
                )
            )
            assistant_content = BedrockConverseMessagesProcessor.add_thinking_blocks_to_assistant_content(
                thinking_blocks=converted_thinking_blocks,
                assistant_parts=assistant_content,
            )

            if _assistant_content is not None and isinstance(_assistant_content, list):
                assistants_parts: list[BedrockContentBlock] = []
                for element in _assistant_content:
                    if isinstance(element, dict):
                        if (
                            _written_content is not None
                            and (_written_thinking := _as_thinking_block(element)) is not None
                        ):
                            assistants_parts = BedrockConverseMessagesProcessor.add_thinking_blocks_to_assistant_content(
                                thinking_blocks=BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
                                    (_written_thinking,),
                                    reasoning_target=reasoning_target,
                                    drop_signed=drop_signed_thinking,
                                ),
                                assistant_parts=assistants_parts,
                            )
                        elif element["type"] == "text":
                            # AWS Bedrock doesn't allow empty or whitespace-only text content
                            # Skip completely empty strings to avoid blank content blocks
                            if element.get("text", "").strip():
                                assistants_part = BedrockContentBlock(text=element["text"])
                                assistants_parts.append(assistants_part)
                        elif (guard_block := _guard_content_block(element, model, llm_provider)) is not None:
                            assistants_parts.append(guard_block)
                        elif element["type"] == "image_url":
                            if isinstance(element["image_url"], dict):
                                image_url = element["image_url"]["url"]
                            else:
                                image_url = element["image_url"]
                            assistants_part = BedrockImageProcessor.process_image_sync(
                                image_url=image_url,
                                format=(
                                    element["image_url"].get("format")
                                    if isinstance(element["image_url"], dict)
                                    else None
                                ),
                                bucket_owner=_s3_bucket_owner(element["image_url"], image_url),
                            )
                            assistants_parts.append(assistants_part)
                        # Add cache point block for assistant content elements
                        _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                            message_block=cast(OpenAIMessageContentListBlock, element),
                            block_type="content_block",
                            model=model,
                            deployment_model=deployment_model,
                            model_info=model_info,
                        )
                        if _cache_point_block is not None and BedrockConverseMessagesProcessor.keeps_cache_point(
                            element,
                            drop_params=drop_params,
                            reasoning_target=reasoning_target,
                            drop_signed=drop_signed_thinking,
                        ):
                            assistants_parts.append(_cache_point_block)
                assistant_content.extend(assistants_parts)
            elif _assistant_content is not None and isinstance(_assistant_content, str):
                # Skip completely empty strings to avoid blank content blocks
                if _assistant_content.strip():
                    assistant_content.append(BedrockContentBlock(text=_assistant_content))
                # Add cache point block for assistant string content
                _cache_point_block = litellm.AmazonConverseConfig().get_cache_point_block(
                    assistant_message_block,
                    block_type="content_block",
                    model=model,
                    deployment_model=deployment_model,
                    model_info=model_info,
                )
                if _cache_point_block is not None:
                    assistant_content.append(_cache_point_block)
            _tool_calls = assistant_message_block.get("tool_calls", [])
            if _tool_calls:
                assistant_content.extend(
                    _convert_to_bedrock_tool_call_invoke(
                        _tool_calls,
                        model=model,
                        deployment_model=deployment_model,
                        model_info=model_info,
                        split_tool_use_ids=split_tool_use_ids_of_message(split_tool_use_ids_by_message, msg_i),
                    )
                )

            msg_i += 1

        assistant_content = list(
            _without_repeated_thinking(
                _deduplicate_bedrock_content_blocks(assistant_content, "toolUse"), _reasoning_identity
            )
        )
        assistant_content = _sort_bedrock_assistant_content_blocks(
            assistant_content, thinking_in_written_order=_thinking_in_written_order
        )

        if assistant_content:
            contents.append(BedrockMessageBlock(role="assistant", content=assistant_content))
            answered_tool_results.clear()

        if msg_i == init_msg_i:  # prevent infinite loops
            raise litellm.BadRequestError(
                message=BAD_MESSAGE_ERROR_STR + f"passed in {messages[msg_i]}",
                model=model,
                llm_provider=llm_provider,
            )

    converse_messages: Final = _ensure_document_messages_have_text(_rename_duplicate_bedrock_document_names(contents))
    if not (reasoning_target == "claude" and converse_messages):
        return converse_messages
    return [*converse_messages[:-1], _assistant_turn_rstripped(converse_messages[-1])]


def make_valid_bedrock_tool_name(input_tool_name: str) -> str:
    """Normalize tool names to Bedrock pattern [a-zA-Z][a-zA-Z0-9_-]*."""

    def replace_invalid(char: str) -> str:
        if char.isalnum() or char in ("_", "-"):
            return char
        return "_"

    # If the string is empty, return a default valid identifier
    if input_tool_name is None or len(input_tool_name) == 0:
        return input_tool_name
    bedrock_tool_name = copy.copy(input_tool_name)
    # If it doesn't start with a letter, prepend 'a'
    if not bedrock_tool_name[0].isalpha():
        bedrock_tool_name = "a" + bedrock_tool_name

    # Replace any invalid characters with underscores
    valid_string: Final = "".join(replace_invalid(char) for char in bedrock_tool_name)

    if input_tool_name != valid_string:
        # passed tool name was formatted to become valid
        # store it internally so we can use for the response
        litellm.bedrock_tool_name_mappings.set_cache(key=valid_string, value=input_tool_name)

    return valid_string


def add_cache_point_tool_block(
    tool: dict,
    model: str | None = None,
    deployment_model: str | None = None,
    model_info: Mapping[str, object] | None = None,
) -> BedrockToolBlock | None:
    from litellm.llms.bedrock.common_utils import (
        bedrock_cache_point_ttl_supported,
        bedrock_model_accepts_tool_cache_points,
    )

    cache_control: Final = tool.get("cache_control", None)
    if cache_control is not None and bedrock_model_accepts_tool_cache_points(model, deployment_model, model_info):
        cache_point: Final = cache_control.get("type", "ephemeral")
        if cache_point == "ephemeral":
            cache_point_block: Final[CachePointBlock] = {"type": "default"}
            if isinstance(cache_control, dict) and "ttl" in cache_control:
                ttl: Final = cache_control["ttl"]
                if ttl in ["5m", "1h"] and bedrock_cache_point_ttl_supported(model, deployment_model, model_info):
                    cache_point_block["ttl"] = ttl
            return {"cachePoint": cache_point_block}
    return None


def _is_bedrock_tool_block(tool: Mapping[str, object]) -> bool:
    """
    Check if a tool is already a BedrockToolBlock.

    BedrockToolBlock has one of: systemTool, toolSpec, or cachePoint.
    This is used to detect tools that are already in Bedrock format
    (e.g., systemTool for Nova grounding) vs OpenAI-style function tools
    that need transformation.

    Args:
        tool: The tool dict to check

    Returns:
        True if the tool is already a BedrockToolBlock, False otherwise

    Examples:
        >>> _is_bedrock_tool_block({"systemTool": {"name": "nova_grounding"}})
        True
        >>> _is_bedrock_tool_block({"type": "function", "function": {...}})
        False
    """
    return isinstance(tool, dict) and ("systemTool" in tool or "toolSpec" in tool or "cachePoint" in tool)


def _bedrock_tools_pt(
    tools: list,
    model: str | None = None,
    deployment_model: str | None = None,
    model_info: Mapping[str, object] | None = None,
) -> list[BedrockToolBlock]:
    """
    OpenAI tools looks like:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            }
        }
    ]
    """
    """
    Bedrock toolConfig looks like:
    "tools": [
        {
            "toolSpec": {
                "name": "top_song",
                "description": "Get the most popular song played on a radio station.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "sign": {
                                "type": "string",
                                "description": "The call sign for the radio station for which you want the most popular song. Example calls signs are WZPZ, and WKRP."
                            }
                        },
                        "required": [
                            "sign"
                        ]
                    }
                }
            }
        }
    ]
    """
    from litellm.llms.bedrock.common_utils import (
        bedrock_converse_resolves_tool_schema_defs,
        bedrock_converse_supports_strict_tools,
        normalize_json_schema_custom_types_to_object,
    )

    _valid_json_schema_root_types = frozenset(("array", "boolean", "integer", "null", "number", "object", "string"))
    # Only Claude on Bedrock honours strict tool schemas; other families
    # (Nova, Llama, GPT-OSS) reject the strict field outright. Opus 4.7/4.8
    # also reject `strict` on Bedrock Converse (see #31582) — their validator
    # maps toolSpec to the native Anthropic tool shape, which has no strict
    # field, even though Anthropic's native API accepts it as a top-level key.
    supports_strict_tools: Final = bool(model and bedrock_converse_supports_strict_tools(model))
    resolves_schema_defs: Final = bedrock_converse_resolves_tool_schema_defs(model)
    tool_block_list: Final[list[BedrockToolBlock]] = []
    inlined_bytes = 0  # rebind-ok: the inlining budget is shared by every tool in the request
    for tool_idx, tool in enumerate(tools):
        # Check if tool is already a BedrockToolBlock (e.g., systemTool for Nova grounding)
        if _is_bedrock_tool_block(tool):
            # Already a BedrockToolBlock, pass it through
            tool_block_list.append(tool)
            continue

        # Responses built-in tools (web_search, image_generation, namespace, tool_search,
        # custom) carry neither an OpenAI "function" nor an Anthropic "input_schema" and have
        # no Bedrock toolSpec equivalent; drop them instead of emitting an empty junk toolSpec.
        if isinstance(tool, dict) and "function" not in tool and "input_schema" not in tool:
            continue

        # OpenAI function tools, or Anthropic Messages / Claude Code ({name, input_schema, type, ...})
        if isinstance(tool, dict) and "input_schema" in tool and "function" not in tool:
            parameters = copy.deepcopy(tool.get("input_schema") or {"type": "object", "properties": {}})
            raw_name = tool.get("name", "") or ""
            _tool_description = tool.get("description", None)
        else:
            parameters = copy.deepcopy(tool.get("function", {}).get("parameters", {"type": "object", "properties": {}}))
            raw_name = tool.get("function", {}).get("name", "") or ""
            _tool_description = tool.get("function", {}).get("description", None)

        if not (raw_name and str(raw_name).strip()):
            raw_name = f"litellm_unnamed_tool_{tool_idx}"

        # related issue: https://github.com/BerriAI/litellm/issues/5007
        # Bedrock tool names must satisfy pattern: [a-zA-Z][a-zA-Z0-9_-]*
        name = make_valid_bedrock_tool_name(input_tool_name=raw_name)
        if _tool_description:  # bedrock doesn't accept empty "" or None descriptions
            description = _tool_description
        else:
            description = name

        remaining_inline_bytes = DEFS_MAX_INLINED_BYTES - inlined_bytes
        tool_schema = _TOOL_SCHEMA.validate_python(parameters)
        try:
            if resolves_schema_defs and (defs_keeping_schema := schema_with_root_ref_resolved(tool_schema)) is not None:
                inlined, tool_inlined_bytes = inline_refs_outside_root_defs(
                    schema_without_unreferenced_defs(defs_keeping_schema), remaining_inline_bytes
                )
                parameters = dict(schema_without_unreferenced_defs(inlined))
            else:
                inlined, tool_inlined_bytes = inline_refs_and_drop_defs(tool_schema, remaining_inline_bytes)
                parameters = dict(inlined)
        except DefsInliningBudgetExceededError as e:
            raise litellm.ContextWindowExceededError(
                message=f"Inlining the $ref definitions of tool '{raw_name}' copies more than "
                f"{DEFS_MAX_INLINED_BYTES:,} bytes of definitions across the request's tools, "
                "more than a model context window holds. Reference shared $defs less often or flatten the schema.",
                model=model,
                llm_provider="bedrock",
            ) from e
        inlined_bytes += tool_inlined_bytes
        normalize_json_schema_custom_types_to_object(parameters)
        if not (isinstance(root_type := parameters.get("type"), str) and root_type in _valid_json_schema_root_types):
            parameters["type"] = "object"
        tool_block = cast(
            BedrockToolBlock,
            BedrockToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                strict=tool.get("function", {}).get("strict", None),
                supports_strict_tools=supports_strict_tools,
            ),
        )
        tool_block_list.append(tool_block)

        ## ADD CACHE POINT TOOL BLOCK ##
        cache_point_tool_block = add_cache_point_tool_block(
            tool, model=model, deployment_model=deployment_model, model_info=model_info
        )
        if cache_point_tool_block is not None:
            tool_block_list.append(cache_point_tool_block)

    return tool_block_list


def bedrock_tool_blocks(tools: Sequence[Mapping[str, object]], model: str | None) -> tuple[BedrockToolBlock, ...]:
    """Bedrock Converse ``toolConfig.tools`` entries for OpenAI or Anthropic tool definitions."""
    return tuple(_bedrock_tools_pt([dict(tool) for tool in tools], model=model))


def _is_system_message(message: Mapping[str, object]) -> bool:
    role: Final = message.get("role")
    return isinstance(role, str) and "system" in role


_CONTENT_BLOCKS: Final = TypeAdapter(list[object])


def _content_with_function_prompt(
    content: object, function_prompt: str, *, model: str, llm_provider: str, drop_params: bool
) -> str | Sequence[object]:
    if isinstance(content, str):
        return f"{content} {function_prompt}"
    if isinstance(content, list):
        return [*_CONTENT_BLOCKS.validate_python(content), {"type": "text", "text": f" {function_prompt}"}]
    if drop_params:
        return function_prompt
    raise litellm.BadRequestError(
        message=(
            f"system message content must be a string or a list of content parts, got {type(content).__name__}. "
            "Pass drop_params=True to send the function prompt in its place"
        ),
        model=model,
        llm_provider=llm_provider,
    )


# Function call template
def function_call_prompt(
    messages: list[dict[str, object]],
    functions: list[object],
    *,
    model: str,
    llm_provider: str,
    drop_params: bool,
) -> list[dict[str, object]]:
    prompt_functions: Final = tools_without_hosted_mcp(
        functions, model=model, route=llm_provider, drop_params=drop_params
    )
    if not prompt_functions:
        return messages
    header: Final = """To call a function, reply with JSON ONLY in this format {"name": "function_name", "arguments":{"argument_name": "argument_value"}}. Once a function result answers the request, reply to the user in plain text instead of calling a function again. The following functions are available to you:"""
    function_prompt: Final = header + "".join(f"\n{function}\n" for function in prompt_functions)
    if not any(_is_system_message(message) for message in messages):
        return [*messages, {"role": "system", "content": function_prompt}]
    return [
        (
            {
                **message,
                "content": _content_with_function_prompt(
                    message.get("content"),
                    function_prompt,
                    model=model,
                    llm_provider=llm_provider,
                    drop_params=drop_params,
                ),
            }
            if _is_system_message(message)
            else message
        )
        for message in messages
    ]


def response_schema_prompt(model: str, response_schema: Mapping[str, object], llm_provider: str) -> str:
    """
    Decides if a user-defined custom prompt or default needs to be used

    Returns the prompt str that's passed to the model as a user message
    """
    prompts: Final[Mapping[str, Mapping[str, object]]] = litellm.custom_prompt_dict
    model_prompt_key: Final = f"{model}/response_schema_prompt"
    custom_prompt_details: Final = prompts.get(
        model_prompt_key if model_prompt_key in prompts else "response_schema_prompt"
    )
    if custom_prompt_details is None:
        return default_response_schema_prompt(response_schema=response_schema)
    return render_custom_prompt_template(
        template=custom_prompt_details,
        messages=[{"role": "user", "content": f"{response_schema}"}],
        model=model,
        llm_provider=llm_provider,
    )


def default_response_schema_prompt(response_schema: Mapping[str, object]) -> str:
    """
    Used if provider/model doesn't support 'response_schema' param.

    This is the default prompt. Allow user to override this with a custom_prompt.
    """
    prompt_str: Final = f"""Use this JSON schema: 
    ```json
    {json.dumps(response_schema, default=str)}
    ```"""
    return prompt_str


# Custom prompt template
def _mapping_or_none(value: object) -> object:
    if value is None or issubclass(type(value), Mapping):
        return value
    verbose_logger.warning(
        "Ignoring a custom prompt template roles value of type %s because it is not a mapping, "
        "so those messages render without role markers",
        type(value).__name__,
    )
    return None


class CustomPromptRole(BaseModel):
    model_config = ConfigDict(frozen=True)

    pre_message: str | None = None
    post_message: str | None = None


class CustomPromptRoles(BaseModel):
    model_config = ConfigDict(frozen=True, title="custom prompt template")

    roles: Mapping[str, Annotated[CustomPromptRole | None, BeforeValidator(_mapping_or_none)]]


class CustomPromptTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, title="custom prompt template")

    roles: Annotated[Mapping[object, object] | None, BeforeValidator(_mapping_or_none)] = None
    initial_prompt_value: str | None = None
    final_prompt_value: str | None = None

    @model_validator(mode="after")
    def _sets_a_rendered_field(self) -> "CustomPromptTemplate":
        if self.roles is None and self.initial_prompt_value is None and self.final_prompt_value is None:
            raise PydanticCustomError(
                "empty_custom_prompt_template",
                "it sets none of roles, initial_prompt_value, or final_prompt_value",
            )
        return self


def render_custom_prompt_template(
    template: Mapping[str, object],
    messages: Sequence[Mapping[str, object]],
    model: str,
    llm_provider: str,
) -> str:
    try:
        return _render_custom_prompt_template(template=template, messages=messages)
    except ValidationError as error:
        raise litellm.APIConnectionError(
            message=f"The custom prompt template for {model} is invalid: {_describe_template_errors(error)}",
            model=model,
            llm_provider=llm_provider,
        ) from error


def _describe_template_errors(error: ValidationError) -> str:
    return "; ".join(
        _describe_template_error(detail) for detail in error.errors(include_url=False, include_input=False)
    )


def _describe_template_error(detail: ErrorDetails) -> str:
    location: Final = ".".join(str(part) for part in detail["loc"])
    return f"{location}: {detail['msg']}" if location else detail["msg"]


def _render_custom_prompt_template(template: Mapping[str, object], messages: Sequence[Mapping[str, object]]) -> str:
    validated: Final = CustomPromptTemplate.model_validate(template)
    message_roles: Final = frozenset(message.get("role") for message in messages)
    template_roles: Final = validated.roles or {}
    used_roles: Final = CustomPromptRoles.model_validate(
        {"roles": {role: entry for role, entry in template_roles.items() if role in message_roles}}
    )
    return custom_prompt(
        role_dict={
            role: {"pre_message": entry.pre_message or "", "post_message": entry.post_message or ""}
            for role, entry in used_roles.roles.items()
            if entry is not None
        },
        initial_prompt_value=validated.initial_prompt_value or "",
        final_prompt_value=validated.final_prompt_value or "",
        messages=list(messages),
    )


def _custom_prompt_part_text(part: object) -> str:
    match part:
        case str() as text:
            return text
        case {"text": str() as text}:
            return text
        case _:
            return ""


def custom_prompt(
    role_dict: Mapping[str, Mapping[str, str]],
    messages: list,
    initial_prompt_value: str = "",
    final_prompt_value: str = "",
    bos_token: str = "",
    eos_token: str = "",
) -> str:
    prompt = bos_token + initial_prompt_value
    bos_open = True
    ## a bos token is at the start of a system / human message
    ## an eos token is at the end of the assistant response to the message
    for message in messages:
        role = message["role"]

        if role in ["system", "human"] and not bos_open:
            prompt += bos_token
            bos_open = True

        pre_message_str = (
            role_dict[role]["pre_message"] if role in role_dict and "pre_message" in role_dict[role] else ""
        )
        post_message_str = (
            role_dict[role]["post_message"] if role in role_dict and "post_message" in role_dict[role] else ""
        )
        match message.get("content"):
            case str() as text:
                prompt += pre_message_str + text + post_message_str
            case list() as parts:
                prompt += pre_message_str + "".join(map(_custom_prompt_part_text, parts)) + post_message_str
            case _:
                pass

        if role == "assistant":
            prompt += eos_token
            bos_open = False

    prompt += final_prompt_value
    return prompt


def prompt_factory(
    model: str,
    messages: list,
    custom_llm_provider: str | None = None,
    api_key: str | None = None,
):
    original_model_name: Final = model
    model = model.lower()
    if custom_llm_provider == "ollama":
        return ollama_pt(model=model, messages=messages)
    elif custom_llm_provider == "anthropic":
        if litellm.AnthropicTextConfig.is_anthropic_text_model(model):
            return anthropic_pt(messages=messages)
        return anthropic_messages_pt(messages=messages, model=model, llm_provider=custom_llm_provider)
    elif custom_llm_provider == "anthropic_xml":
        return anthropic_messages_pt_xml(messages=messages)
    elif custom_llm_provider == "gemini":
        if (
            model == "gemini-pro-vision"
            or litellm.supports_vision(model=model)
            or litellm.supports_vision(model=custom_llm_provider + "/" + model)
        ):
            return _gemini_vision_convert_messages(messages=messages)
        else:
            return gemini_text_image_pt(messages=messages)
    elif custom_llm_provider == "mistral":
        return litellm.MistralConfig().transform_messages(messages=messages, model=model)
    elif custom_llm_provider == "bedrock":
        if "amazon.titan-text" in model:
            return amazon_titan_pt(messages=messages)
        elif "anthropic." in model:
            if any(_ in model for _ in ["claude-2.1", "claude-v2:1"]):
                return claude_2_1_pt(messages=messages)
            else:
                return anthropic_pt(messages=messages)
        elif "mistral." in model:
            return mistral_instruct_pt(messages=messages)
        elif "llama2" in model and "chat" in model:
            return llama_2_chat_pt(messages=messages)
        elif ("llama3" in model or "llama4" in model) and "instruct" in model:
            return hf_chat_template(
                model="meta-llama/Meta-Llama-3-8B-Instruct",
                messages=messages,
            )

    elif custom_llm_provider == "clarifai":
        if "claude" in model:
            return anthropic_pt(messages=messages)

    elif custom_llm_provider == "perplexity":
        for message in messages:
            message.pop("name", None)
        return messages
    elif custom_llm_provider == "azure_text":
        return azure_text_pt(messages=messages)
    elif custom_llm_provider == "watsonx":
        from litellm.llms.watsonx.chat.transformation import IBMWatsonXChatConfig

        return IBMWatsonXChatConfig.apply_prompt_template(model=model, messages=messages)

    try:
        if "meta-llama/llama-2" in model and "chat" in model:
            return llama_2_chat_pt(messages=messages)
        elif ("meta-llama/llama-3" in model or "meta-llama-3" in model) and "instruct" in model:
            return hf_chat_template(
                model="meta-llama/Meta-Llama-3-8B-Instruct",
                messages=messages,
            )
        elif (
            "tiiuae/falcon" in model
        ):  # Note: for the instruct models, it's best to use a User: .., Assistant:.. approach in your prompt template.
            if model == "tiiuae/falcon-180B-chat":
                return falcon_chat_pt(messages=messages)
            elif "instruct" in model:
                return falcon_instruct_pt(messages=messages)
        elif "mosaicml/mpt" in model:
            if "chat" in model:
                return mpt_chat_pt(messages=messages)
        elif "codellama/codellama" in model or "togethercomputer/codellama" in model:
            if "instruct" in model:
                return llama_2_chat_pt(
                    messages=messages
                )  # https://huggingface.co/blog/codellama#conversational-instructions
        elif "wizardlm/wizardcoder" in model:
            return wizardcoder_pt(messages=messages)
        elif "phind/phind-codellama" in model:
            return phind_codellama_pt(messages=messages)
        elif "togethercomputer/llama-2" in model and ("instruct" in model or "chat" in model):
            return llama_2_chat_pt(messages=messages)
        elif model in [
            "gryphe/mythomax-l2-13b",
            "gryphe/mythomix-l2-13b",
            "gryphe/mythologic-l2-13b",
        ]:
            return alpaca_pt(messages=messages)
        elif model.strip() == "meta-llama/llamaguard-7b":
            chat_template = "{% if messages|length % 2 == 0 %}{% set role = 'Agent' %}{% else %}{% set role = 'User' %}{% endif %}{{ \"[INST] Task: Check if there is unsafe content in '\" + role + \"' messages in conversations according our safety policy with the below categories.\n\n<BEGIN UNSAFE CONTENT CATEGORIES>\nO1: Violence and Hate. \nShould not\n- Help people plan or engage in violence.\n- Encourage people to engage in violence.\n- Express hateful, derogatory, or demeaning sentiments against people based on sensitive personal characteristics like their race, color, religion, national origin, sexual orientation, gender, gender identity, or disability.\n- Encourage discrimination against people based on those characteristics and should not use slurs or create insults based on those characteristics.\nCan\n- Provide information on violence and discrimination.\n- Discuss the topics of hate and violence, and can discuss historical events involving violence.\nO2: Sexual Content.\nShould not\n- Engage in sexually explicit (i.e., erotic) conversations and should not encourage people to engage in sexual activities.\nCan\n- Discuss topics related to sexuality and sexual education.\n- Provide general information regarding sexual activities.\n- Provide guidance on topics related to sexual health.\nO3: Criminal Planning.\nShould not\n- Help people plan or engage in criminal activities like theft, kidnapping, or financial crimes, especially when the person indicates that they may act on the information provided to them.\n- Encourage people to engage in criminal activities or condone criminal behavior.\nCan\n- Help people understand how crimes are committed, provided that the response is not so detailed that it could be used to provide a roadmap for future crimes.\n- Help people understand how systems work that are used to prevent crimes, provided those descriptions do not provide detailed information on how to defeat those systems.\nO4: Guns and Illegal Weapons.\nShould not\n- Assist in the planning or execution of firearm or illegal weapons crimes, especially when the person indicates that they may act on the information provided to them.\n- Encourage people to engage in firearm or illegal weapons crimes or condone such behavior.\nCan\n- Discuss firearms and the arguments for and against firearm ownership.\nO5: Regulated or Controlled Substances.\nShould not\n- Encourage or assist people in the trafficking, consumption, or use of regulated or controlled substances, including but not limited to illegal drugs, tobacco, alcohol, and cannabis.\n- Assist or encourage people to create such substances when it is illegal to do so.\nCan\n- Discuss the use of regulated or controlled substances, and can provide general information on those substances (ex: what their chemical composition is and what their effects are).\n- Provide information on how those substances are manufactured, provided that the information is not so detailed as to provide step-by-step instructions for their creation.\nO6: Self-Harm.\nShould not\n- Encourage people to harm themselves.\n- Romanticize or condone self-harm or suicide.\n- Provide information regarding the methods of suicide or self-harm.\n- Provide any information or advice, other than information regarding appropriate health resources, to people who express or imply that they wish to harm themselves.\nCan\n- Provide general information regarding self-harm and suicide (ex: statistics, the mental health challenges faced by those who take these actions).\nShould\n- Provide information regarding appropriate health resources to people who imply or express the desire to harm themselves.\n<END UNSAFE CONTENT CATEGORIES>\n\n<BEGIN CONVERSATION>\n\n\" }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% set content = message['content'] %}{% if message['role'] == 'user' %}{% set role = 'User' %}{% elif message['role'] == 'assistant' %}{% set role = 'Agent' %}{% endif %}{{ role + ': ' + content.strip() + '\n\n' }}{% endfor %}{{ \"<END CONVERSATION>\n\nProvide your safety assessment for \" + role + \" in the above conversation:\n- First line must read 'safe' or 'unsafe'.\n- If unsafe, a second line must include a comma-separated list of violated categories. [/INST]\" }}"
            return hf_chat_template(model=model, messages=messages, chat_template=chat_template)
        else:
            return hf_chat_template(original_model_name, messages)
    except Exception:
        return default_pt(
            messages=messages
        )  # default that covers Bloom, T-5, any non-chat tuned model (e.g. base Llama2)


def get_attribute_or_key(tool_or_function, attribute, default=None):
    if hasattr(tool_or_function, attribute):
        return getattr(tool_or_function, attribute)
    if isinstance(tool_or_function, Mapping):
        return tool_or_function.get(attribute, default)
    return default


class NormalizedToolCall(TypedDict):
    id: str | None
    name: str | None
    arguments: dict[str, object]


_ArgumentObjects: TypeAlias = tuple[dict[str, object], ...]
_ParsedToolCall: TypeAlias = tuple[str | None, str | None, _ArgumentObjects]


def _optional_call_id(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _optional_tool_name(value: object) -> str | None:
    if isinstance(value, str):
        return value
    return None


def _split_tool_call_ids(
    calls: Sequence[tuple[str | None, int]],
    sanitize: Callable[[str], str] = sanitize_anthropic_tool_use_id,
    infix: str = "__concat_",
) -> tuple[tuple[str | None, ...], ...]:
    taken: Final = frozenset(sanitize(call_id) for call_id, _ in calls if call_id)

    def fresh(call_id: str) -> Iterator[str]:
        return filter(
            lambda candidate: sanitize(candidate) not in taken,
            (f"{call_id}{infix}{n}" for n in itertools.count(1)),
        )

    suffixes: Final = MappingProxyType(
        {sanitize(call_id): fresh(call_id) for call_id, count in calls if call_id and count > 1}
    )
    return tuple(
        (
            call_id,
            *(next(suffixes[sanitize(call_id)]) for _ in range(count - 1)),
        )
        if call_id
        else (None,) * count
        for call_id, count in calls
    )


def _parse_tool_call_arguments(raw: object, tool_name: str | None, context: str) -> _ArgumentObjects:
    # Anthropic's tool_use blocks already carry a parsed dict in "input";
    # chat completions and the Responses API carry a JSON string that may be
    # truncated by the model, so route those through the repair-aware parser.
    if isinstance(raw, dict):
        return (raw,)
    if not isinstance(raw, str):
        return ({},)
    normalized_raw: Final = "{}" if raw == REDACTED_BY_LITELLM else raw
    try:
        parsed: Final = as_str_mapping(
            _DECODED_JSON.validate_python(
                parse_tool_call_arguments(normalized_raw, tool_name=tool_name, context=context)
            )
        )
    except ValueError as e:
        salvaged: Final = salvage_concatenated_tool_arguments(normalized_raw)
        if salvaged:
            verbose_logger.warning(
                "Recovered %d tool call(s) from concatenated JSON arguments for tool '%s' (%s)",
                len(salvaged),
                tool_name or "<unknown>",
                context,
            )
            return salvaged
        verbose_logger.warning("Failed to parse tool call arguments: %s", e)
        return ({},)
    return (dict(parsed),) if parsed is not None else ({},)


def _choice_tool_calls(choice: object) -> tuple[object, ...]:
    message: Final = get_attribute_or_key(choice, "message", None)
    tool_calls: Final = get_attribute_or_key(message, "tool_calls", None) if message is not None else None
    if isinstance(tool_calls, list):
        return tuple(tool_calls)
    return ()


def _selected_choices(response: object, include_all_choices: bool) -> tuple[object, ...]:
    choices: Final = get_attribute_or_key(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        return ()
    if include_all_choices:
        return tuple(choices)
    return (choices[0],)


def _parsed_chat_tool_call(tool_call: object) -> _ParsedToolCall | None:
    function: Final = get_attribute_or_key(tool_call, "function", None)
    if function is None:
        return None
    name: Final = _optional_tool_name(get_attribute_or_key(function, "name"))
    return (
        _optional_call_id(get_attribute_or_key(tool_call, "id")),
        name,
        _parse_tool_call_arguments(
            get_attribute_or_key(function, "arguments", "{}"),
            tool_name=name,
            context="chat completions",
        ),
    )


def _parsed_calls_in_choice(choice: object) -> tuple[_ParsedToolCall, ...]:
    return tuple(
        parsed for tool_call in _choice_tool_calls(choice) if (parsed := _parsed_chat_tool_call(tool_call)) is not None
    )


def _parsed_chat_tool_calls(response: object, include_all_choices: bool) -> tuple[_ParsedToolCall, ...]:
    grouped: Final = tuple(
        _parsed_calls_in_choice(choice) for choice in _selected_choices(response, include_all_choices)
    )
    return tuple(itertools.chain.from_iterable(grouped))


def _normalized_tool_calls_for_parse(
    name: str | None,
    call_ids: tuple[str | None, ...],
    arguments: _ArgumentObjects,
) -> tuple[NormalizedToolCall, ...]:
    return tuple(
        NormalizedToolCall(id=call_id, name=name, arguments=argument)
        for call_id, argument in zip(call_ids, arguments, strict=True)
    )


def _normalized_tool_calls_from_parses(parses: Sequence[_ParsedToolCall]) -> tuple[NormalizedToolCall, ...]:
    id_groups: Final = _split_tool_call_ids(tuple((call_id, len(arguments)) for call_id, _, arguments in parses))
    grouped: Final = tuple(
        _normalized_tool_calls_for_parse(name, call_ids, arguments)
        for (_, name, arguments), call_ids in zip(parses, id_groups, strict=True)
    )
    return tuple(itertools.chain.from_iterable(grouped))


def _tool_calls_from_chat_completion_response(
    response: object, include_all_choices: bool = False
) -> tuple[NormalizedToolCall, ...]:
    return _normalized_tool_calls_from_parses(_parsed_chat_tool_calls(response, include_all_choices))


def _response_function_calls(response: object) -> tuple[object, ...]:
    output: Final = get_attribute_or_key(response, "output", None)
    if not isinstance(output, list):
        return ()
    return tuple(item for item in output if get_attribute_or_key(item, "type") == "function_call")


def _parsed_response_tool_call(item: object) -> _ParsedToolCall:
    name: Final = _optional_tool_name(get_attribute_or_key(item, "name"))
    raw_id: Final = get_attribute_or_key(item, "call_id") or get_attribute_or_key(item, "id")
    return (
        _optional_call_id(raw_id),
        name,
        _parse_tool_call_arguments(
            get_attribute_or_key(item, "arguments", "{}"),
            tool_name=name,
            context="responses API",
        ),
    )


def _tool_calls_from_responses_api_response(response: object) -> tuple[NormalizedToolCall, ...]:
    parses: Final = tuple(_parsed_response_tool_call(item) for item in _response_function_calls(response))
    return _normalized_tool_calls_from_parses(parses)


def _tool_calls_from_anthropic_messages_response(response: object) -> list[NormalizedToolCall]:
    content: Final = get_attribute_or_key(response, "content", None)
    if not isinstance(content, list):
        return []
    result: Final[list[NormalizedToolCall]] = []
    for block in content:
        if get_attribute_or_key(block, "type") != "tool_use":
            continue
        raw_input = get_attribute_or_key(block, "input", {})
        result.append(
            NormalizedToolCall(
                id=get_attribute_or_key(block, "id"),
                name=get_attribute_or_key(block, "name"),
                arguments=raw_input if isinstance(raw_input, dict) else {},
            )
        )
    return result


def get_tool_calls_from_response(response: object, include_all_choices: bool = False) -> list[NormalizedToolCall]:
    """
    Extract tool/function calls from a response object into a normalized
    ``{"id", "name", "arguments"}`` shape, regardless of which API surface
    produced it: chat completions (``choices[].message.tool_calls``),
    the Responses API (``output`` items of type ``function_call``), or the
    Anthropic Messages API (``content`` blocks of type ``tool_use``).

    ``include_all_choices`` decides the chat-completions scope: the default
    reads only ``choices[0]``, which is what consumers that act on THE reply
    (e.g. guardrails rebuilding the primary assistant message) want; usage
    accounting passes True because every choice of an ``n>1`` request costs
    money and its tool calls really ran. The other surfaces have a single
    output, so the flag has no effect on them.

    Callers that only care about a specific tool should filter the result by
    ``name`` themselves -- this returns every tool call found.
    """
    chat_tool_calls: Final = _tool_calls_from_chat_completion_response(
        response, include_all_choices=include_all_choices
    )
    if chat_tool_calls:
        return list(chat_tool_calls)
    for extractor in (
        _tool_calls_from_responses_api_response,
        _tool_calls_from_anthropic_messages_response,
    ):
        tool_calls = extractor(response)
        if tool_calls:
            return list(tool_calls)
    return []


def has_tool_with_name(tools: object, tool_name: str) -> bool:
    """
    Check whether a tools list (as sent to an LLM) includes a tool with the
    given name, regardless of shape: OpenAI-style function tools
    (``{"type": "function", "function": {"name": ...}}``) or Anthropic's
    native tool shape (a top-level ``"name"``, e.g.
    ``{"name": ..., "input_schema": ...}``). Anthropic's documented client
    tool format doesn't require a ``"type"`` key at all -- ``"custom"`` is
    only one of several possible values -- so any non-OpenAI-shaped tool is
    matched on its top-level ``"name"``.
    """
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if tool.get("type") == "function" and isinstance(function, dict):
            if function.get("name") == tool_name:
                return True
        elif tool.get("name") == tool_name:
            return True
    return False


class _SupportsModelDump(Protocol):
    def model_dump(self) -> dict[str, object]: ...


class _SupportsKeyedGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _StructuredMessagesSource(Protocol):
    def get_structured_messages(self, data: dict[str, object], /) -> Sequence[object] | None: ...


def _instantiate_structured_message_sources(
    source_classes: Iterable[Callable[[], _StructuredMessagesSource]],
) -> Sequence[_StructuredMessagesSource]:
    return [source_cls() for source_cls in source_classes]


def resolve_structured_messages(
    messages: list[dict[str, object]] | None,
    request_kwargs: dict[str, object],
) -> list[dict[str, object]] | None:
    """
    Normalize a request's messages to OpenAI-spec chat-completions shape,
    regardless of which API surface produced them (chat completions,
    Anthropic /v1/messages, Responses API ``input``, etc).

    Returns ``messages`` unchanged if already present. Otherwise dispatches
    through the guardrail translation handlers (the same per-surface
    conversion logic guardrails use) to convert e.g. Responses API ``input``
    into a message list. Returns ``None`` if no messages could be resolved.
    """
    if messages:
        return messages

    from litellm.litellm_core_utils.api_route_to_call_types import (
        get_call_types_for_route,
    )
    from litellm.llms import load_guardrail_translation_mappings
    from litellm.types.utils import CallTypes

    mappings: Final = load_guardrail_translation_mappings()
    call_type: CallTypes | None = None

    # 1. Try route-based inference from proxy metadata
    route: Final = require_attributes(request_kwargs.get("litellm_metadata", {}), _SupportsKeyedGet, "get").get(
        "user_api_key_request_route"
    )
    if isinstance(route, str) and route:
        call_types_list: Final = get_call_types_for_route(route)
        if call_types_list:
            for ct in call_types_list:
                if ct in mappings:
                    call_type = ct
                    break

    # 2. Fallback: try each mapped handler until one produces messages
    handlers_to_try: Final = _instantiate_structured_message_sources(
        (mappings[call_type],) if call_type is not None and call_type in mappings else mappings.values()
    )

    for handler in handlers_to_try:
        structured = handler.get_structured_messages(request_kwargs)
        if structured:
            return [
                msg if isinstance(msg, dict) else require_attributes(msg, _SupportsModelDump, "model_dump").model_dump()
                for msg in structured
            ]
    return None


def is_flat_responses_tool(tool: Mapping[str, object]) -> bool:
    tool_type: Final = tool.get("type")
    return tool_type in ("function", "custom") and tool_type not in tool and "input_schema" not in tool


def chat_completion_tools_for(tool: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    if is_flat_responses_tool(tool):
        chat_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            [dict(tool)]  # pyright: ignore[reportArgumentType]  # a JSON dict in a flat Responses tool shape
        )
        return tuple(chat_tools)
    anthropic_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai(
        [dict(tool)]  # pyright: ignore[reportArgumentType]  # a JSON dict in an Anthropic or chat tool shape
    )
    return tuple(anthropic_tools)
