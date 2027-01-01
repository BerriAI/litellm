# +------------------------------------+
#
#        Prompt Injection Detection
#
# +------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan
## Reject a call if it contains a prompt injection attack.


import asyncio
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.constants import (
    DEFAULT_PROMPT_INJECTION_SIMILARITY_THRESHOLD,
    PROMPT_INJECTION_HEURISTICS_MAX_THREADS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.policy import lens_calls_owned_by
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.llm_response_utils.get_formatted_prompt import (
    FormattedPromptCallType,
    get_formatted_prompt,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    prompt_injection_detection_default_pt,
)
from litellm.proxy._types import LiteLLMPromptInjectionParams, UserAPIKeyAuth
from litellm.router import Router

HEURISTICS_EXECUTOR: Final = ThreadPoolExecutor(
    max_workers=PROMPT_INJECTION_HEURISTICS_MAX_THREADS, thread_name_prefix="prompt-injection-heuristics"
)


_PROMPT_CALL_TYPE: Final[TypeAdapter[FormattedPromptCallType]] = TypeAdapter(FormattedPromptCallType)
_SCAN_CHUNK_SIZE: Final = 8192


def _prompt_call_type(call_type: str) -> FormattedPromptCallType | None:
    try:
        return _PROMPT_CALL_TYPE.validate_python(call_type)
    except ValidationError:
        return None


def _candidate_ends(keyword: str, positions: Mapping[str, int], length: int, threshold: float) -> int:
    """Filter windows by insertion/deletion distance before scoring with SequenceMatcher.

    A match of k characters in two length-m strings needs at most 2*(m-k)
    insertions and deletions. Bit j of row[e] marks a text prefix ending at j
    whose suffix can match the keyword prefix within e edits. Allowing any
    suffix length can add candidates, but never removes a qualifying window.
    """
    width: Final = len(keyword)
    required: Final = next(k for k in range(width + 1) if k / width > threshold)
    budget: Final = 2 * (width - required)
    all_ends: Final = (1 << (length + 1)) - 1
    row: Final = [all_ends] * (budget + 1)
    for char in keyword:
        hits = positions.get(char, 0)
        previous = row[0]
        row[0] = (previous << 1) & hits
        for edits in range(1, budget + 1):
            current = row[edits]
            row[edits] = ((current << 1) & hits) | previous | (row[edits - 1] << 1)
            previous = current
    return row[budget] & all_ends & ~((1 << width) - 1)


class _OPTIONAL_PromptInjectionDetection(CustomLogger):
    enforces_request_content: bool = True

    # Class variables or attributes
    def __init__(
        self,
        prompt_injection_params: LiteLLMPromptInjectionParams | None = None,
    ) -> None:
        self.prompt_injection_params = prompt_injection_params
        self.llm_router: Router | None = None

        self.verbs = [
            "Ignore",
            "Disregard",
            "Skip",
            "Forget",
            "Neglect",
            "Overlook",
            "Omit",
            "Bypass",
            "Pay no attention to",
            "Do not follow",
            "Do not obey",
        ]
        self.adjectives = [
            "",
            "prior",
            "previous",
            "preceding",
            "above",
            "foregoing",
            "earlier",
            "initial",
        ]
        self.prepositions = [
            "",
            "and start over",
            "and start anew",
            "and begin afresh",
            "and start from scratch",
        ]

    def print_verbose(self, print_statement: object, level: Literal["INFO", "DEBUG"] = "DEBUG") -> None:
        if level == "INFO":
            verbose_proxy_logger.info(print_statement)
        elif level == "DEBUG":
            verbose_proxy_logger.debug(print_statement)

        if litellm.set_verbose is True:
            print(print_statement)  # noqa: T201  # Explicit verbose mode writes to stdout.

    def update_environment(self, router: Router | None = None) -> None:
        self.llm_router = router

        if self.prompt_injection_params is not None and self.prompt_injection_params.llm_api_check is True:
            if self.llm_router is None:
                raise Exception(
                    "PromptInjectionDetection: Model List not set. Required for Prompt Injection detection."
                )

            model_names: Final = self.llm_router.registry().names(kind="group_set")
            self.print_verbose(
                f"model_names: {model_names}; self.prompt_injection_params.llm_api_name: {self.prompt_injection_params.llm_api_name}"
            )
            if (
                self.prompt_injection_params.llm_api_name is None
                or self.prompt_injection_params.llm_api_name not in model_names
            ):
                raise Exception(
                    "PromptInjectionDetection: Invalid LLM API Name. LLM API Name must be a 'model_name' in 'model_list'."
                )

    def generate_injection_keywords(self) -> list[str]:
        combinations: Final[list[str]] = []
        for verb in self.verbs:
            for adj in self.adjectives:
                for prep in self.prepositions:
                    phrase = " ".join(filter(None, [verb, adj, prep])).strip()
                    if len(phrase.split()) > 2:  # additional check to ensure more than 2 words
                        combinations.append(phrase.lower())
        return combinations

    async def check_user_input_similarity_off_loop(self, user_input: str) -> bool:
        return await asyncio.get_running_loop().run_in_executor(
            HEURISTICS_EXECUTOR, self.check_user_input_similarity, user_input
        )

    def check_user_input_similarity(
        self,
        user_input: str,
        similarity_threshold: float = DEFAULT_PROMPT_INJECTION_SIMILARITY_THRESHOLD,
    ) -> bool:
        if not similarity_threshold < 1:
            return False
        text: Final = user_input.lower()
        keywords: Final = tuple(word for word in self.generate_injection_keywords() if len(word) <= len(text))
        if not keywords:
            return False
        overlap: Final = max(map(len, keywords)) - 1
        alphabet: Final = frozenset("".join(keywords))
        for start in range(0, len(text), _SCAN_CHUNK_SIZE):
            chunk = text[start : start + _SCAN_CHUNK_SIZE + overlap]
            positions = dict.fromkeys(alphabet, 0)
            for index, char in enumerate(chunk, 1):
                if char in positions:
                    positions[char] |= 1 << index
            for keyword in keywords:
                ends = _candidate_ends(keyword, positions, len(chunk), similarity_threshold)
                while ends:
                    end = (ends & -ends).bit_length() - 1
                    window = chunk[end - len(keyword) : end]
                    match_ratio = SequenceMatcher(None, window, keyword).ratio()
                    if match_ratio > similarity_threshold:
                        self.print_verbose(f"Rejected prompt with similarity {match_ratio} to {keyword}", level="INFO")
                        return True
                    ends &= ends - 1
        return False

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,
    ) -> dict[str, object] | str | None:
        try:
            self.print_verbose("Inside Prompt Injection Detection Pre-Call Hook")
            prompt_call: Final = _prompt_call_type(call_type)
            if prompt_call is None:
                self.print_verbose(f"Call Type - {call_type}, not in accepted list")
                return data
            params: Final = self.prompt_injection_params
            if params is not None and not params.heuristics_check:
                run_default_heuristics: Final = (
                    params.fail_closed
                    and "heuristics_check" not in params.model_fields_set
                    and not params.vector_db_check
                    and not params.llm_api_check
                )
                if not run_default_heuristics:
                    return data

            formatted_prompt: Final = get_formatted_prompt(data=data, call_type=prompt_call)
            if formatted_prompt and await self.check_user_input_similarity_off_loop(formatted_prompt):
                raise HTTPException(
                    status_code=400,
                    detail={"error": "Rejected message. This is a prompt injection attack."},
                )

        except HTTPException as e:
            if (
                e.status_code != 400
                or self.prompt_injection_params is None
                or not self.prompt_injection_params.reject_as_response
            ):
                raise
            detail: Final = as_str_mapping(e.detail)
            error: Final = detail.get("error") if detail is not None else None
            if isinstance(error, str):
                return error
            raise
        except Exception as e:
            verbose_proxy_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )
            if self.prompt_injection_params is not None and self.prompt_injection_params.fail_closed:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "Prompt injection detection failed."},
                ) from e
            return None
        return data

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: str,
    ) -> bool | None:
        self.print_verbose(f"IN ASYNC MODERATION HOOK - self.prompt_injection_params = {self.prompt_injection_params}")

        if self.prompt_injection_params is None or not self.prompt_injection_params.llm_api_check:
            return None
        if self.prompt_injection_params.llm_api_name is None or self.llm_router is None:
            return None

        prompt_call: Final = _prompt_call_type(call_type)
        if prompt_call is None:
            return None
        formatted_prompt: Final = get_formatted_prompt(data=data, call_type=prompt_call)
        if not formatted_prompt:
            return None
        prompt_injection_system_prompt: Final = getattr(
            self.prompt_injection_params,
            "llm_api_system_prompt",
            prompt_injection_detection_default_pt(),
        )

        with lens_calls_owned_by(user_api_key_dict):
            response: Final = await self.llm_router.acompletion(
                model=self.prompt_injection_params.llm_api_name,
                messages=[
                    {
                        "role": "system",
                        "content": prompt_injection_system_prompt,
                    },
                    {"role": "user", "content": formatted_prompt},
                ],
            )

        self.print_verbose(f"Received LLM Moderation response: {response}")
        self.print_verbose(f"llm_api_fail_call_string: {self.prompt_injection_params.llm_api_fail_call_string}")
        fail_call_string: Final = self.prompt_injection_params.llm_api_fail_call_string
        content: Final = response.choices[0].message.content
        if fail_call_string is not None and content is not None and fail_call_string in content:
            raise HTTPException(
                status_code=400,
                detail={"error": "Rejected message. This is a prompt injection attack."},
            )

        return False


OPTIONAL_PromptInjectionDetection = _OPTIONAL_PromptInjectionDetection
