from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import chain, count
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, image_media_type, input_images
from litellm.types.decisions import (
    DecisionsBase64Image,
    DecisionsImage,
    DecisionsIRMessages,
    DecisionsIRRequest,
    DecisionsIRState,
    DecisionsJSON,
    OpenAIDecisionContentPart,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    UnsupportedDecisionsRequest,
)

_TEXT_ONLY_MODEL: Final = "kettei-core"
_MAX_IMAGES: Final = 8
_MAX_IMAGE_BYTES: Final = 20 * 1024 * 1024
# Sqwish takes up to 48 MiB of JSON, and base64 makes 32 MiB of images about 43 MiB. Remote images are fetched
# against this budget, so a caller's URLs cannot make the proxy buffer more.
_MAX_TOTAL_IMAGE_BYTES: Final = 32 * 1024 * 1024
_IMAGE_MEDIA_TYPES: Final = frozenset({"image/png", "image/jpeg", "image/jpg", "image/webp"})
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")


def _padded_standard_base64(data: str) -> str:
    standard: Final = data.rstrip("=").translate(_URL_SAFE_TO_STANDARD_BASE64)
    return standard + "=" * (-len(standard) % 4)


def _image_node(image: DecisionsImage) -> Mapping[str, object]:
    data: Final = image.base64 if isinstance(image, DecisionsBase64Image) else image.partition(",")[2]
    return {"type": "image", "data": _padded_standard_base64(data), "mime": image_media_type(image)}


def _text_part(text: str) -> Mapping[str, object]:
    return {"type": "text", "text": text}


def _content_part(part: OpenAIDecisionContentPart) -> tuple[Mapping[str, object], ...]:
    if isinstance(part, OpenAIDecisionInputText):
        return (_text_part(part.text),)
    if isinstance(part, OpenAIDecisionInputImage):
        return (_image_node(part.image_url),)
    return ()


def _message_parts(message: OpenAIDecisionInputMessage) -> tuple[Mapping[str, object], ...]:
    if isinstance(message.content, str):
        return (_text_part(message.content),)
    return tuple(chain.from_iterable(map(_content_part, message.content)))


def _free_key(state: Mapping[str, object]) -> str:
    candidates: Final = chain(("images",), (f"images_{index}" for index in count(1)))
    return next(key for key in candidates if key not in state)


def _state_with_images(state: DecisionsJSON, images: Sequence[DecisionsImage]) -> DecisionsJSON:
    nodes: Final = tuple(map(_image_node, images))
    if isinstance(state, str):
        return (_text_part(state), *nodes)
    if isinstance(state, Mapping):
        return {**state, _free_key(state): nodes}
    return (*state, *nodes)


def _with_images_in_state(request: DecisionsIRRequest) -> DecisionsIRRequest:
    images: Final = input_images(request.input)
    if not images:
        return request
    match request.input:
        case DecisionsIRMessages(messages=messages):
            return replace(
                request, input=DecisionsIRState(state=tuple(chain.from_iterable(map(_message_parts, messages))))
            )
        case DecisionsIRState(state=state):
            return replace(request, input=DecisionsIRState(state=_state_with_images(state, images)))


class SqwishDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("SQWISH_API_KEY",)
    api_base_env = ("SQWISH_API_BASE", "SQWISH_BASE_URL")
    max_images = _MAX_IMAGES
    max_image_bytes = _MAX_IMAGE_BYTES
    max_total_image_bytes = _MAX_TOTAL_IMAGE_BYTES
    image_media_types = _IMAGE_MEDIA_TYPES
    inlines_remote_images = True

    def __init__(self, model: str = "") -> None:
        self.supports_images = model != _TEXT_ONLY_MODEL

    def get_default_api_base(self) -> str | None:
        return "https://api.sqwish.ai"

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return self.supports_images

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        match request.input:
            case DecisionsIRState(state=str(), images=images) if images and request.assets:
                return UnsupportedDecisionsRequest(
                    "Sqwish cannot read `images` next to `assets` named in a text state. Send every image in `assets`"
                )
            case _:
                pass
        return super().transform_decisions_request(model, _with_images_in_state(request), custom_llm_provider)
