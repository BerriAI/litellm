# +-----------------------------------------------+
#
#            Google Text Moderation
#   https://cloud.google.com/natural-language/docs/moderating-text
#
# +-----------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

from typing import Final

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import sanitize_verbose_output, verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails._content_utils import (
    is_non_conversational_request,
    iter_message_text,
)
from litellm.types.utils import CallTypesLiteral

_THRESHOLD_VALUE: Final = TypeAdapter[float | None](float | None)


def _configured_threshold(setting: str) -> float | None:
    try:
        return _THRESHOLD_VALUE.validate_python(getattr(litellm, setting, None))
    except ValidationError:
        verbose_proxy_logger.warning("Google Text Moderation: ignoring %s, it is not a number", setting)
        return None


def _confidence_threshold(category_setting: str) -> float:
    category_threshold: Final = _configured_threshold(category_setting)
    if category_threshold is not None:
        return category_threshold
    return _configured_threshold("google_moderation_confidence_threshold") or 0.8


class ENTERPRISE_GoogleTextModeration(CustomLogger):
    user_api_key_cache = None

    # Class variables or attributes
    def __init__(self):
        try:
            from google.cloud import language_v1  # type: ignore
        except Exception:
            raise Exception(
                "Missing google.cloud package. Run `pip install --upgrade google-cloud-language`"
            )

        # Instantiates a client
        self.client = language_v1.LanguageServiceClient()
        self.moderate_text_request = language_v1.ModerateTextRequest
        self.language_document = language_v1.types.Document  # type: ignore
        self.document_type = language_v1.types.Document.Type.PLAIN_TEXT  # type: ignore

    def print_verbose(self, print_statement: object):
        try:
            verbose_proxy_logger.debug(print_statement)
            if litellm.set_verbose:
                print(sanitize_verbose_output(print_statement))  # noqa
        except Exception:
            pass

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ):
        """
        - Calls Google's Text Moderation API
        - Rejects request if it fails safety check
        """
        if is_non_conversational_request(call_type, data):
            verbose_proxy_logger.debug("Google text moderation: skipping non-conversational call type %s", call_type)
            return
        # Covers multimodal list content + Responses-API input.
        text = "".join(iter_message_text(data))
        if text:
            document = self.language_document(content=text, type_=self.document_type)

            request = self.moderate_text_request(
                document=document,
            )

            # Make the request
            response = self.client.moderate_text(request=request)
            for category in response.moderation_categories:
                category_name = category.name
                category_name = category_name.lower()
                category_name = category_name.replace("&", "and")
                category_name = category_name.replace(",", "")
                category_name = category_name.replace(
                    " ", "_"
                )  # e.g. go from 'Firearms & Weapons' to 'firearms_and_weapons'
                if category.confidence > _confidence_threshold(f"{category_name}_confidence_threshold"):
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"Violated content safety policy. Category={category}"
                        },
                    )
            # Handle the response
            return data
_ENTERPRISE_GoogleTextModeration = ENTERPRISE_GoogleTextModeration


# google_text_moderation_obj = ENTERPRISE_GoogleTextModeration()
# asyncio.run(
#     google_text_moderation_obj.async_moderation_hook(
#         data={"messages": [{"role": "user", "content": "Hey, how's it going?"}]}
#     )
# )
