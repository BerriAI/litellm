from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import chain, count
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


def _image_asset(image_url: str) -> DecisionsAsset | None:
    asset_format: Final = IMAGE_ASSET_FORMATS.get(image_media_type(image_url) or "")
    if asset_format is None:
        return None
    return DecisionsAsset(
        type="image",
        format=asset_format,
        data_base64=image_url.partition(",")[2].translate(_URL_SAFE_TO_STANDARD_BASE64),
    )


def _image_assets(image_urls: Iterable[str]) -> Mapping[str, DecisionsAsset]:
    return {url: asset for url in dict.fromkeys(image_urls) if (asset := _image_asset(url)) is not None}


def _image_names(image_assets: Mapping[str, DecisionsAsset], taken: Container[str]) -> Mapping[str, str]:
    free_names: Final = (name for name in map("image_{}".format, count(1)) if name not in taken)
    return dict(zip(image_assets, free_names))


def _named_assets(
    request: DecisionsIRRequest, image_assets: Mapping[str, DecisionsAsset], names: Mapping[str, str]
) -> Mapping[str, DecisionsAsset]:
    return MappingProxyType({**request.assets, **{names[url]: asset for url, asset in image_assets.items()}})


def _part_text(part: OpenAIDecisionInputText | OpenAIDecisionInputImage, names: Mapping[str, str]) -> str:
    if isinstance(part, OpenAIDecisionInputText):
        return part.text
    return names.get(part.image_url, part.image_url)


def _message_texts(message: OpenAIDecisionInputMessage, names: Mapping[str, str]) -> tuple[str, ...]:
    if isinstance(message.content, str):
        return (message.content,)
    return tuple(_part_text(part, names) for part in message.content if not isinstance(part, OpenAIDecisionInputJSON))


def _message_image_urls(message: OpenAIDecisionInputMessage) -> tuple[str, ...]:
    if isinstance(message.content, str):
        return ()
    return tuple(part.image_url for part in message.content if isinstance(part, OpenAIDecisionInputImage))


def with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRMessages):
        return request
    messages: Final = request.input.messages
    image_assets: Final = _image_assets(chain.from_iterable(map(_message_image_urls, messages)))
    names: Final = _image_names(image_assets, request.assets)
    return replace(
        request,
        input=DecisionsIRState(
            state="\n\n".join(chain.from_iterable(_message_texts(message, names) for message in messages))
        ),
        assets=_named_assets(request, image_assets, names),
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
    image_assets: Final = _image_assets(map(_image_data_url, request.input.images))
    if not image_assets:
        return request
    names: Final = _image_names(image_assets, request.assets)
    return replace(
        request,
        input=DecisionsIRState(
            state=_state_naming(request.input.state, tuple(names.values())),
            images=tuple(image for image in request.input.images if _image_data_url(image) not in image_assets),
        ),
        assets=_named_assets(request, image_assets, names),
    )
