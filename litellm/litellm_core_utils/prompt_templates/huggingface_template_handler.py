import json
import math
import time
from datetime import datetime
from typing import Final, Literal

from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.constants import HF_CHAT_TEMPLATE_MISS_TTL_SECONDS
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.network_fetch_guard import refuse_network_fetch
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.types.llms.custom_http import httpxSpecialProvider

_DECODED_TOKENIZER_CONFIG: Final = TypeAdapter(object)


class _TokenizerConfigResult(TypedDict):
    """Outcome of a tokenizer_config.json fetch, carrying the parsed document when the fetch succeeded."""

    status: ReadOnly[Literal["success", "failure"]]
    tokenizer: NotRequired[ReadOnly[object]]


class _ChatTemplateFileResult(TypedDict):
    """Outcome of a chat template file fetch, carrying the template body when the fetch succeeded."""

    status: ReadOnly[Literal["success", "failure"]]
    chat_template: NotRequired[ReadOnly[str]]


_template_files: Final[dict[str, tuple[_ChatTemplateFileResult, float]]] = {}  # mutable-ok: fetched templates
_tokenizer_config_misses: Final[dict[str, float]] = {}  # mutable-ok: when a failed tokenizer config lookup is retried


def _expiry(succeeded: bool) -> float:
    return math.inf if succeeded else time.monotonic() + HF_CHAT_TEMPLATE_MISS_TTL_SECONDS


def _remembered_template_file(hf_model_name: str) -> _ChatTemplateFileResult | None:
    remembered: Final = _template_files.get(hf_model_name)
    if remembered is None or remembered[1] < time.monotonic():
        return None
    return remembered[0]


def _remember_template_file(hf_model_name: str, result: _ChatTemplateFileResult) -> _ChatTemplateFileResult:
    _template_files[hf_model_name] = (result, _expiry(result["status"] == "success"))
    return result


def tokenizer_config_lookup_due(hf_model_name: str, cached: object) -> bool:
    """A failed tokenizer config lookup is retried once its miss expires, so a template published later is found."""
    retry_at: Final = _tokenizer_config_misses.get(hf_model_name)
    failed: Final = (as_str_mapping(cached) or {}).get("status") == "failure"
    return failed and retry_at is not None and retry_at < time.monotonic()


def forget_fetched_chat_templates() -> None:
    _template_files.clear()
    _tokenizer_config_misses.clear()


def _remember_tokenizer_config(hf_model_name: str, config: _TokenizerConfigResult) -> _TokenizerConfigResult:
    if config["status"] == "success":
        _tokenizer_config_misses.pop(hf_model_name, None)
    else:
        _tokenizer_config_misses[hf_model_name] = _expiry(succeeded=False)
    return config


class _AddedToken(TypedDict, total=False, extra_items=object):
    content: ReadOnly[str]


def strftime_now(fmt: str) -> str:
    """
    Custom function for templates that need current date/time formatting (e.g., gpt-oss)

    Args:
        fmt: Format string for datetime.now().strftime()

    Returns:
        Formatted string
    """
    return datetime.now().strftime(fmt)


def get_tokenizer_config(hf_model_name: str) -> _TokenizerConfigResult:
    """
    Fetch tokenizer_config.json from HuggingFace (sync)

    Args:
        hf_model_name: HuggingFace model name (e.g., 'openai/gpt-oss-120b')

    Returns:
        Dict with 'status' and optionally 'tokenizer' keys
    """
    try:
        url: Final = f"https://huggingface.co/{hf_model_name}/raw/main/tokenizer_config.json"
        refuse_network_fetch(url)
        client: Final = get_httpx_client()
        response: Final = client.get(url=url)
    except Exception as e:
        raise e
    if response.status_code == 200:
        tokenizer_config: Final = _DECODED_TOKENIZER_CONFIG.validate_python(json.loads(response.content))
        return _remember_tokenizer_config(hf_model_name, {"status": "success", "tokenizer": tokenizer_config})
    else:
        return _remember_tokenizer_config(hf_model_name, {"status": "failure"})


_get_tokenizer_config = get_tokenizer_config


async def aget_tokenizer_config(hf_model_name: str) -> _TokenizerConfigResult:
    """
    Fetch tokenizer_config.json from HuggingFace (async)

    Args:
        hf_model_name: HuggingFace model name (e.g., 'openai/gpt-oss-120b')

    Returns:
        Dict with 'status' and optionally 'tokenizer' keys
    """
    try:
        url: Final = f"https://huggingface.co/{hf_model_name}/raw/main/tokenizer_config.json"
        refuse_network_fetch(url)
        client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.PromptFactory,
        )
        response: Final = await client.get(url=url)
    except Exception as e:
        raise e
    if response.status_code == 200:
        tokenizer_config: Final = _DECODED_TOKENIZER_CONFIG.validate_python(json.loads(response.content))
        return _remember_tokenizer_config(hf_model_name, {"status": "success", "tokenizer": tokenizer_config})
    else:
        return _remember_tokenizer_config(hf_model_name, {"status": "failure"})


_aget_tokenizer_config = aget_tokenizer_config


def get_chat_template_file(hf_model_name: str) -> _ChatTemplateFileResult:
    """
    Fetch chat template from separate .jinja file (sync)

    Args:
        hf_model_name: HuggingFace model name (e.g., 'openai/gpt-oss-120b')

    Returns:
        Dict with 'status' and optionally 'chat_template' keys
    """
    remembered: Final = _remembered_template_file(hf_model_name)
    if remembered is not None:
        return remembered
    template_filenames: Final = ["chat_template.jinja", "chat_template.jinja2"]
    refuse_network_fetch(f"https://huggingface.co/{hf_model_name}/raw/main/{template_filenames[0]}")
    client: Final = get_httpx_client()

    for filename in template_filenames:
        try:
            url = f"https://huggingface.co/{hf_model_name}/raw/main/{filename}"
            response = client.get(url=url)
            if response.status_code == 200:
                return _remember_template_file(
                    hf_model_name, {"status": "success", "chat_template": response.content.decode("utf-8")}
                )
        except Exception:
            continue

    return _remember_template_file(hf_model_name, {"status": "failure"})


_get_chat_template_file = get_chat_template_file


async def aget_chat_template_file(hf_model_name: str) -> _ChatTemplateFileResult:
    """
    Fetch chat template from separate .jinja file (async)

    Args:
        hf_model_name: HuggingFace model name (e.g., 'openai/gpt-oss-120b')

    Returns:
        Dict with 'status' and optionally 'chat_template' keys
    """
    remembered: Final = _remembered_template_file(hf_model_name)
    if remembered is not None:
        return remembered
    template_filenames: Final = ["chat_template.jinja", "chat_template.jinja2"]
    refuse_network_fetch(f"https://huggingface.co/{hf_model_name}/raw/main/{template_filenames[0]}")
    client: Final = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PromptFactory,
    )

    for filename in template_filenames:
        try:
            url = f"https://huggingface.co/{hf_model_name}/raw/main/{filename}"
            response = await client.get(url=url)
            if response.status_code == 200:
                return _remember_template_file(
                    hf_model_name, {"status": "success", "chat_template": response.content.decode("utf-8")}
                )
        except Exception:
            continue

    return _remember_template_file(hf_model_name, {"status": "failure"})


_aget_chat_template_file = aget_chat_template_file


def extract_token_value(token_value: None | str | _AddedToken) -> str:
    """
    Extract token string from various formats (string, dict, etc.)

    Args:
        token_value: Token value in various formats (None, str, or dict with 'content' key)

    Returns:
        Extracted token string
    """
    if token_value is None or isinstance(token_value, str):
        return token_value or ""
    if isinstance(token_value, dict):
        return token_value.get("content", "")
    return ""


_extract_token_value = extract_token_value
