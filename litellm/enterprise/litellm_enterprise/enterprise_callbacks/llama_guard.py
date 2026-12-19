# +-------------------------------------------------------------+
#
#                   Llama Guard
#   https://huggingface.co/meta-llama/LlamaGuard-7b/tree/main
#
#           LLM for Content Moderation
# +-------------------------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import asyncio
import os
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import chain, islice

sys.path.insert(0, os.path.abspath("../.."))  # Adds the parent directory to the system path
from typing import Final, Literal, Optional

from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral, Choices, ModelResponse

_MAX_CONCURRENT_GUARD_CALLS: Final = 4
_MAX_MODERATION_WINDOWS_PER_REQUEST: Final = 256
_MAX_GUARD_CHARS: Final = 1000  # dense scripts cost up to 3 tokens per char, so a window plus the template fits 4k
_MESSAGES: Final = TypeAdapter(list[object])
_EARLIER_MESSAGES: Final = TypeAdapter(list[Mapping[str, object]])
_ContentValue = str | list[Mapping[str, object] | str] | None
_CONTENT: Final[TypeAdapter[_ContentValue]] = TypeAdapter(_ContentValue)


def _extract_part_text(part: Mapping[str, object] | str) -> tuple[str, ...]:
    if isinstance(part, str):
        return (part,)
    text: Final = part.get("text")
    raw_nested: Final = part.get("content")
    nested: Final = (
        _extract_content_text(_CONTENT.validate_python(raw_nested)) if isinstance(raw_nested, (str, list)) else ""
    )
    return (
        *((text,) if isinstance(text, str) else ()),
        *((nested,) if nested else ()),
    )


def _extract_content_text(content: _ContentValue) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(piece for part in content for piece in _extract_part_text(part))
    return ""


def _message_text(message: Mapping[str, object]) -> str:
    return _extract_content_text(_CONTENT.validate_python(message.get("content")))


def _earlier_message_windows(message: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    text: Final = _message_text(message)
    return tuple(
        {"role": "user", "content": text[start : start + _MAX_GUARD_CHARS]}
        for start in range(0, len(text), _MAX_GUARD_CHARS)
    )


class _ENTERPRISE_LlamaGuard(CustomLogger):
    # Class variables or attributes
    def __init__(self, model_name: Optional[str] = None):
        _model = model_name or litellm.llamaguard_model_name
        if _model is None:
            raise ValueError("model_name not set for LlamaGuard")
        self.model = _model
        file_path = litellm.llamaguard_unsafe_content_categories
        data = None

        if file_path is not None:
            try:
                with open(file_path, "r") as file:
                    data = file.read()
            except FileNotFoundError:
                raise Exception(f"File not found. file_path={file_path}")
            except Exception as e:
                raise Exception(f"An error occurred: {str(e)}, file_path={file_path}")

        self.unsafe_content_categories = data

        verbose_proxy_logger.debug(f"self.unsafe_content_categories: {self.unsafe_content_categories}")

    def print_verbose(self, print_statement: object):
        try:
            verbose_proxy_logger.debug(print_statement)
            if litellm.set_verbose:
                print(print_statement)  # noqa
        except Exception:
            pass

    def set_custom_prompt_template(self, messages: Sequence[object]):
        if self.unsafe_content_categories is not None and self.model is not None:
            role = "Agent" if len(messages) % 2 == 0 else "User"
            litellm.register_prompt_template(
                model=self.model,
                initial_prompt_value=f"""[INST] Task: Check if there is unsafe content in '{role}' messages in conversations according our safety policy with the below categories.

                <BEGIN UNSAFE CONTENT CATEGORIES>
                {self.unsafe_content_categories}
                <END UNSAFE CONTENT CATEGORIES>

                <BEGIN CONVERSATION>

                """,
                roles={
                    "system": {
                        "pre_message": "User: ",  # [OPTIONAL]
                        "post_message": "\n\n",  # [OPTIONAL]
                    },
                    "user": {
                        "pre_message": "User: ",  # [OPTIONAL]
                        "post_message": "\n\n",  # [OPTIONAL]
                    },
                    "assistant": {
                        "pre_message": "Agent: ",  # [OPTIONAL]
                        "post_message": "\n\n",  # [OPTIONAL]
                    },
                },
                final_prompt_value="""<END CONVERSATION>

        Provide your safety assessment for {role} in the above conversation:
        - First line must read 'safe' or 'unsafe'.
        - If unsafe, a second line must include a comma-separated list of violated categories. [/INST]""",
            )

    async def _moderate_message(self, message: object) -> None:
        response: Final = await litellm.acompletion(
            model=self.model,
            messages=[message],
            hf_model_name="meta-llama/LlamaGuard-7b",
        )

        if (
            isinstance(response, ModelResponse)
            and isinstance(response.choices[0], Choices)
            and response.choices[0].message.content is not None
            and isinstance(response.choices[0].message.content, Iterable)
            and "unsafe" in response.choices[0].message.content
        ):
            raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

    async def _moderate_pending(self, pending: Iterator[object]) -> None:
        for message in pending:
            await self._moderate_message(message)

    async def async_moderation_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ):
        """
        - Calls the Llama Guard Endpoint
        - Rejects request if it fails safety check

        The llama guard prompt template is applied automatically in factory.py
        """
        if "messages" in data:
            messages: Final = _MESSAGES.validate_python(data["messages"])
            earlier: Final = (
                _EARLIER_MESSAGES.validate_python(messages[:-1])
                if litellm.llamaguard_check_every_message is not False
                else []
            )
            pending: Final = chain(chain.from_iterable(_earlier_message_windows(m) for m in earlier), (messages[-1],))
            windows: Final = tuple(islice(pending, _MAX_MODERATION_WINDOWS_PER_REQUEST + 1))
            if len(windows) > _MAX_MODERATION_WINDOWS_PER_REQUEST:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": (
                            "Request exceeds maximum LlamaGuard moderation window limit "
                            f"({_MAX_MODERATION_WINDOWS_PER_REQUEST})."
                        )
                    },
                )
            work: Final = iter(windows)
            checks: Final = tuple(
                asyncio.create_task(self._moderate_pending(work)) for _ in range(_MAX_CONCURRENT_GUARD_CALLS)
            )
            try:
                await asyncio.gather(*checks)
            except BaseException:
                for check in checks:
                    check.cancel()
                while not all(check.done() for check in checks):
                    try:
                        await asyncio.gather(*checks, return_exceptions=True)
                    except asyncio.CancelledError:
                        continue
                raise

        return data
