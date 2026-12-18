# +------------------------------+
#
#        Banned Keywords
#
# +------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan
## Reject a call / response if it contains certain keywords


import locale
from itertools import chain
from typing import Final, Literal
import litellm
from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import LLMResponseTypes
from litellm.proxy.guardrails._content_utils import (
    is_text_content_call_type,
    iter_message_text,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm._logging import verbose_proxy_logger
from fastapi import HTTPException


def _read_as(path: str, encoding: str) -> str | None:
    try:
        with open(path, encoding=encoding) as file:
            return file.read()
    except UnicodeDecodeError:
        return None


def _read_keyword_file(path: str) -> list[str]:
    """
    The file has no declared encoding, and some byte sequences are valid in both UTF-8 and a legacy
    code page, so every reading that decodes is enforced rather than guessing one and dropping the other.
    """
    locale_encoding: Final = locale.getpreferredencoding(False)
    readings: Final = [
        text for encoding in ("utf-8-sig", locale_encoding) if (text := _read_as(path, encoding)) is not None
    ]
    if not readings:
        raise ValueError(f"the file is not valid UTF-8 or {locale_encoding}")
    return list(dict.fromkeys(chain.from_iterable(text.split("\n") for text in readings)))


class ENTERPRISE_BannedKeywords(CustomLogger):
    enforces_request_content: bool = True
    # Class variables or attributes
    def __init__(self):
        banned_keywords_list = litellm.banned_keywords_list

        if banned_keywords_list is None:
            raise Exception(
                "`banned_keywords_list` can either be a list or filepath. None set."
            )

        if isinstance(banned_keywords_list, list):
            self.banned_keywords_list = banned_keywords_list

        if isinstance(banned_keywords_list, str):  # assume it's a filepath
            try:
                self.banned_keywords_list = _read_keyword_file(banned_keywords_list)
            except FileNotFoundError:
                raise Exception(
                    f"File not found. banned_keywords_list={banned_keywords_list}"
                )
            except Exception as e:
                raise Exception(
                    f"An error occurred: {str(e)}, banned_keywords_list={banned_keywords_list}"
                )

    def print_verbose(self, print_statement: object, level: Literal["INFO", "DEBUG"] = "DEBUG"):
        if level == "INFO":
            verbose_proxy_logger.info(print_statement)
        elif level == "DEBUG":
            verbose_proxy_logger.debug(print_statement)

        if litellm.set_verbose is True:
            print(print_statement)  # noqa

    def test_violation(self, test_str: str):
        for word in self.banned_keywords_list:
            if word in ("", None):
                continue
            if word in test_str.lower():
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"Keyword banned. Keyword={word}"},
                )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,  # "completion", "embeddings", "image_generation", "moderation"
    ):
        try:
            """
            - check if user id part of call
            - check if user id part of blocked list
            """
            self.print_verbose("Inside Banned Keyword List Pre-Call Hook")
            if is_text_content_call_type(call_type):
                for text in iter_message_text(data):
                    self.test_violation(test_str=text)

        except HTTPException as e:
            raise e
        except Exception as e:
            verbose_proxy_logger.exception(
                "litellm.enterprise.enterprise_hooks.banned_keywords::async_pre_call_hook - Exception occurred - {}".format(
                    str(e)
                )
            )

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ):
        if not isinstance(response, litellm.ModelResponse):
            return

        for choice in response.choices:
            if not isinstance(choice, litellm.utils.Choices):
                continue
            message = getattr(choice, "message", None)
            for text in (getattr(message, "content", None), getattr(message, "refusal", None)):
                if isinstance(text, str):
                    self.test_violation(test_str=text)

    async def async_post_call_streaming_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: str,
    ):
        self.test_violation(test_str=response)
_ENTERPRISE_BannedKeywords = ENTERPRISE_BannedKeywords
