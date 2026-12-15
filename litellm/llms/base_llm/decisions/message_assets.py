import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal

from litellm.llms.base_llm.decisions.transformation import image_media_type
from litellm.types.decisions import (
    DecisionsAsset,
    DecisionsBase64Image,
    DecisionsImage,
    DecisionsIRMessages,
    DecisionsIRRequest,
    DecisionsIRState,
    DecisionsJSON,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputJSON,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
)

IMAGE_ASSET_FORMATS: Final[Mapping[str, Literal["png", "jpg"]]] = MappingProxyType(
    {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg"}
)
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")


def _image_reference(image_url: str) -> str:
    return f"image-{hashlib.sha256(image_url.encode()).hexdigest()[:32]}"


def _image_asset(image_url: str) -> DecisionsAsset | None:
    asset_format: Final = IMAGE_ASSET_FORMATS.get(image_media_type(image_url) or "")
    if asset_format is None:
        return None
    return DecisionsAsset(
        type="image",
        format=asset_format,
        data_base64=image_url.partition(",")[2].translate(_URL_SAFE_TO_STANDARD_BASE64),
    )


def _part_text(part: OpenAIDecisionInputText | OpenAIDecisionInputImage) -> str:
    if isinstance(part, OpenAIDecisionInputText):
        return part.text
    return part.image_url if _image_asset(part.image_url) is None else _image_reference(part.image_url)


def _message_texts(message: OpenAIDecisionInputMessage) -> tuple[str, ...]:
    if isinstance(message.content, str):
        return (message.content,)
    return tuple(_part_text(part) for part in message.content if not isinstance(part, OpenAIDecisionInputJSON))


def _message_assets(message: OpenAIDecisionInputMessage) -> Mapping[str, DecisionsAsset]:
    if isinstance(message.content, str):
        return {}
    return {
        _image_reference(part.image_url): asset
        for part in message.content
        if isinstance(part, OpenAIDecisionInputImage) and (asset := _image_asset(part.image_url)) is not None
    }


def with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRMessages):
        return request
    messages: Final = request.input.messages
    return replace(
        request,
        input=DecisionsIRState(state="\n\n".join(chain.from_iterable(map(_message_texts, messages)))),
        assets=MappingProxyType(
            dict(chain(request.assets.items(), *(_message_assets(message).items() for message in messages)))
        ),
    )


def _image_data_url(image: DecisionsImage) -> str:
    if isinstance(image, DecisionsBase64Image):
        return f"data:{image.content_type};base64,{image.base64}"
    return image


def _free_key(state: Mapping[str, object]) -> str:
    return next(key for key in ("images", *(f"images_{n}" for n in range(1, len(state) + 2))) if key not in state)


def _state_naming(state: DecisionsJSON, references: Sequence[str]) -> DecisionsJSON:
    named: Final = "\n\n".join(references)
    if isinstance(state, str):
        return "\n\n".join((state, named))
    if isinstance(state, Mapping):
        return {**state, _free_key(state): named}
    return (*state, named)


def with_state_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRState):
        return request
    data_urls: Final = tuple(dict.fromkeys(map(_image_data_url, request.input.images)))
    assets: Final = {_image_reference(url): asset for url in data_urls if (asset := _image_asset(url)) is not None}
    if not assets:
        return request
    return replace(
        request,
        input=DecisionsIRState(
            state=_state_naming(request.input.state, tuple(assets)),
            images=tuple(image for image in request.input.images if _image_asset(_image_data_url(image)) is None),
        ),
        assets=MappingProxyType({**request.assets, **assets}),
    )
