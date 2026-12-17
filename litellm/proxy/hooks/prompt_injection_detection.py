# +------------------------------------+
#
#        Prompt Injection Detection
#
# +------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan
## Reject a call if it contains a prompt injection attack.


import asyncio
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Final, Literal

from fastapi import HTTPException

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.constants import (
    DEFAULT_PROMPT_INJECTION_SIMILARITY_THRESHOLD,
    PROMPT_INJECTION_HEURISTICS_MAX_THREADS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.policy import lens_calls_owned_by
from litellm.litellm_core_utils.prompt_templates.factory import (
    prompt_injection_detection_default_pt,
)
from litellm.proxy._types import LiteLLMPromptInjectionParams, UserAPIKeyAuth
from litellm.router import Router
from litellm.types.utils import CallTypesLiteral
from litellm.utils import get_formatted_prompt

HEURISTICS_EXECUTOR: Final = ThreadPoolExecutor(
    max_workers=PROMPT_INJECTION_HEURISTICS_MAX_THREADS, thread_name_prefix="prompt-injection-heuristics"
)


class _OPTIONAL_PromptInjectionDetection(CustomLogger):
    enforces_request_content: bool = True

    # Class variables or attributes
    def __init__(
        self,
        prompt_injection_params: LiteLLMPromptInjectionParams | None = None,
    ):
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
            print(print_statement)  # noqa: T201

    def update_environment(self, router: Router | None = None) -> None:
        self.llm_router = router

        if self.prompt_injection_params is not None and self.prompt_injection_params.llm_api_check is True:
            if self.llm_router is None:
                raise Exception(
                    "PromptInjectionDetection: Model List not set. Required for Prompt Injection detection."
                )

            model_names = self.llm_router.registry().names(kind="group_set")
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
        user_input_lower: Final = user_input.lower()
        keywords: Final = self.generate_injection_keywords()

        for keyword in keywords:
            # Calculate the length of the keyword to extract substrings of the same length from user input
            keyword_length = len(keyword)

            for i in range(len(user_input_lower) - keyword_length + 1):
                # Extract a substring of the same length as the keyword
                substring = user_input_lower[i : i + keyword_length]

                # Calculate similarity
                match_ratio = SequenceMatcher(None, substring, keyword).ratio()
                if match_ratio > similarity_threshold:
                    self.print_verbose(
                        print_statement=f"Rejected user input - {user_input}. {match_ratio} similar to {keyword}",
                        level="INFO",
                    )
                    return True  # Found a highly similar substring
        return False  # No substring crossed the threshold

    def _formatted_prompt(
        self,
        data: dict[str, object],  # mutable-ok: forwarded as-is to get_formatted_prompt, which takes the request dict
        call_type: CallTypesLiteral,
    ) -> str | None:
        if call_type in ("completion", "acompletion"):
            return get_formatted_prompt(data=data, call_type="completion")
        if call_type in ("text_completion", "atext_completion"):
            return get_formatted_prompt(data=data, call_type="text_completion")
        if call_type in ("embedding", "aembedding"):
            return get_formatted_prompt(data=data, call_type="embedding")
        if call_type in ("moderation", "amoderation"):
            return get_formatted_prompt(data=data, call_type="moderation")
        if call_type in ("image_generation", "aimage_generation"):
            return get_formatted_prompt(data=data, call_type="image_generation")
        if call_type in ("transcription", "atranscription"):
            return get_formatted_prompt(data=data, call_type="audio_transcription")
        return None

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object] | str | None:
        try:
            """
            - check if user id part of call
            - check if user id part of blocked list
            """
            self.print_verbose("Inside Prompt Injection Detection Pre-Call Hook")
            formatted_prompt: Final = self._formatted_prompt(data=data, call_type=call_type)
            if formatted_prompt is None:
                self.print_verbose(f"Call Type - {call_type}, carries no prompt text to scan")
                return data

            is_prompt_attack = False

            if self.prompt_injection_params is not None:
                run_default_heuristics: Final = (
                    self.prompt_injection_params.fail_closed
                    and "heuristics_check" not in self.prompt_injection_params.model_fields_set
                    and not self.prompt_injection_params.vector_db_check
                    and not self.prompt_injection_params.llm_api_check
                )
                # 1. check if heuristics check turned on
                if self.prompt_injection_params.heuristics_check is True or run_default_heuristics:
                    is_prompt_attack = await self.check_user_input_similarity_off_loop(formatted_prompt)
                    if is_prompt_attack is True:
                        raise HTTPException(
                            status_code=400,
                            detail={"error": "Rejected message. This is a prompt injection attack."},
                        )
                # 2. check if vector db similarity check turned on [TODO] Not Implemented yet
                if self.prompt_injection_params.vector_db_check is True:
                    pass
            else:
                is_prompt_attack = await self.check_user_input_similarity_off_loop(formatted_prompt)

            if is_prompt_attack is True:
                raise HTTPException(
                    status_code=400,
                    detail={"error": "Rejected message. This is a prompt injection attack."},
                )

            return data

        except HTTPException as e:
            if (
                e.status_code == 400
                and isinstance(e.detail, dict)
                and "error" in e.detail
                and self.prompt_injection_params is not None
                and self.prompt_injection_params.reject_as_response
            ):
                return e.detail.get("error")
            raise e
        except Exception as e:
            verbose_proxy_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )
            if self.prompt_injection_params is not None and self.prompt_injection_params.fail_closed:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "Prompt injection detection failed."},
                ) from e

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ) -> bool | None:
        self.print_verbose(f"IN ASYNC MODERATION HOOK - self.prompt_injection_params = {self.prompt_injection_params}")

        if self.prompt_injection_params is None:
            return None

        formatted_prompt: Final = self._formatted_prompt(data=data, call_type=call_type)
        if not formatted_prompt:
            return None
        is_prompt_attack = False

        prompt_injection_system_prompt: Final = getattr(
            self.prompt_injection_params,
            "llm_api_system_prompt",
            prompt_injection_detection_default_pt(),
        )

        # 3. check if llm api check turned on
        if (
            self.prompt_injection_params.llm_api_check is True
            and self.prompt_injection_params.llm_api_name is not None
            and self.llm_router is not None
        ):
            # make a call to the llm api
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
            if isinstance(response, litellm.ModelResponse) and isinstance(response.choices[0], litellm.Choices):
                fail_call_string: Final = self.prompt_injection_params.llm_api_fail_call_string
                content: Final = response.choices[0].message.content
                if fail_call_string is not None and content is not None and fail_call_string in content:
                    is_prompt_attack = True

        if is_prompt_attack is True:
            raise HTTPException(
                status_code=400,
                detail={"error": "Rejected message. This is a prompt injection attack."},
            )

        return is_prompt_attack


OPTIONAL_PromptInjectionDetection = _OPTIONAL_PromptInjectionDetection
