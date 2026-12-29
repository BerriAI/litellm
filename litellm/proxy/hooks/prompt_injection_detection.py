# +------------------------------------+
#
#        Prompt Injection Detection
#
# +------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan
## Reject a call if it contains a prompt injection attack.


import asyncio
import math
from collections import Counter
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
        self._keyword_cache_key: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None
        self._keyword_metadata: tuple[tuple[str, int, tuple[tuple[str, int], ...]], ...] = ()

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

    def _get_keyword_metadata(self) -> tuple[tuple[str, int, tuple[tuple[str, int], ...]], ...]:
        cache_key = (tuple(self.verbs), tuple(self.adjectives), tuple(self.prepositions))
        if self._keyword_cache_key != cache_key:
            keywords = self.generate_injection_keywords()
            self._keyword_metadata = tuple(
                (keyword, len(keyword), tuple(Counter(keyword).items())) for keyword in keywords
            )
            self._keyword_cache_key = cache_key
        return self._keyword_metadata

    def check_user_input_similarity(
        self,
        user_input: str,
        similarity_threshold: float = DEFAULT_PROMPT_INJECTION_SIMILARITY_THRESHOLD,
    ) -> bool:
        if similarity_threshold >= 1.0:
            return False

        user_input_lower: Final = user_input.lower()
        input_length: Final = len(user_input_lower)
        keyword_metadata: Final = self._get_keyword_metadata()

        for keyword, keyword_length, keyword_char_counts in keyword_metadata:
            if keyword_length > input_length:
                continue

            # Fast exact substring path: ratio is 1.0 > similarity_threshold.
            if keyword in user_input_lower:
                self.print_verbose(
                    print_statement=f"Rejected user input - {user_input}. 1.0 similar to {keyword}",
                    level="INFO",
                )
                return True

            if similarity_threshold < 0.0:
                return True

            # For equal-length strings a and b of length L, SequenceMatcher.ratio() == M / L.
            # Strict ratio() > threshold requires integer M >= min_matches.
            min_matches = math.floor(similarity_threshold * keyword_length) + 1
            while min_matches > 0 and (min_matches - 1) / keyword_length > similarity_threshold:
                min_matches -= 1

            matcher = SequenceMatcher(None, "", keyword)
            i = 0
            limit = input_length - keyword_length
            while i <= limit:
                substring = user_input_lower[i : i + keyword_length]
                sub_count = substring.count
                # Character-multiset intersection is an exact upper bound on SequenceMatcher's M.
                # Shifting the window by 1 character can increase this bound by at most 1.
                common = sum(c_sub if (c_sub := sub_count(ch)) < c_kw else c_kw for ch, c_kw in keyword_char_counts)
                if common < min_matches:
                    i += min_matches - common
                    continue

                matcher.set_seq1(substring)
                match_ratio = matcher.ratio()
                if match_ratio > similarity_threshold:
                    self.print_verbose(
                        print_statement=f"Rejected user input - {user_input}. {match_ratio} similar to {keyword}",
                        level="INFO",
                    )
                    return True  # Found a highly similar substring

                # Exact triangle inequality: shifting the window by 1 char changes M by at most 1.
                matched_chars = round(match_ratio * keyword_length)
                step = min_matches - matched_chars
                i += max(1, step)

        return False  # No substring crossed the threshold

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,  # "completion", "embeddings", "image_generation", "moderation"
    ) -> dict[str, object] | str | None:
        try:
            """
            - check if user id part of call
            - check if user id part of blocked list
            """
            self.print_verbose("Inside Prompt Injection Detection Pre-Call Hook")
            if call_type not in [
                "acompletion",
                "completion",
                "text_completion",
                "embeddings",
                "image_generation",
                "moderation",
                "audio_transcription",
            ]:
                self.print_verbose(
                    f"Call Type - {call_type}, not in accepted list - ['completion','embeddings','image_generation','moderation','audio_transcription']"
                )
                return data
            formatted_prompt: Final = get_formatted_prompt(data=data, call_type=call_type)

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
        call_type: Literal[
            "acompletion",
            "completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
        ],
    ) -> bool | None:
        self.print_verbose(f"IN ASYNC MODERATION HOOK - self.prompt_injection_params = {self.prompt_injection_params}")

        if self.prompt_injection_params is None:
            return None

        formatted_prompt: Final = get_formatted_prompt(data=data, call_type=call_type)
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
