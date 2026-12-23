import json
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, chain, count, islice, takewhile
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
    OpenAIDecisionInputFile,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputJSON,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
)

IMAGE_ASSET_FORMATS: Final[Mapping[str, Literal["png", "jpg"]]] = MappingProxyType(
    {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg"}
)
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")
_PADDING_NO_BASE64_NEEDS: Final = 3
_ASSET_BASE64: Final = re.compile(r"[A-Za-z0-9+/_-]+={0,2}")
IMAGE_NAME_PREFIX: Final = "litellm_image_"


def fits_an_asset(image: DecisionsImage) -> bool:
    return not isinstance(image, DecisionsBase64Image) or _ASSET_BASE64.fullmatch(image.base64) is not None


def _padded_standard_base64(data: str) -> str:
    standard: Final = data.rstrip("=").translate(_URL_SAFE_TO_STANDARD_BASE64)
    missing_padding: Final = -len(standard) % 4
    return standard if missing_padding == _PADDING_NO_BASE64_NEEDS else standard + "=" * missing_padding


def _image_asset(image_url: str) -> DecisionsAsset | None:
    asset_format: Final = IMAGE_ASSET_FORMATS.get(image_media_type(image_url) or "")
    if asset_format is None:
        return None
    return DecisionsAsset(
        type="image", format=asset_format, data_base64=_padded_standard_base64(image_url.partition(",")[2])
    )


@dataclass(frozen=True, slots=True)
class _NamedImage:
    name: str
    asset: DecisionsAsset


def _free_names(taken: Collection[str], caller_texts: Collection[str], width: int) -> Iterator[str]:
    indexes: Final = takewhile(lambda index: len(str(index)) <= width, count(1))
    candidates: Final = (f"{IMAGE_NAME_PREFIX}{index:0{width}d}" for index in indexes)
    return (
        name
        for name in candidates
        if not any(other.startswith(name) for other in taken) and not any(name in text for text in caller_texts)
    )


def _position_names(positions: int, taken: Collection[str], caller_texts: Collection[str]) -> tuple[str, ...]:
    batches: Final = (
        tuple(islice(_free_names(taken, caller_texts, width), positions)) for width in count(len(str(positions)))
    )
    return next(names for names in batches if len(names) == positions)


def _named_images(
    image_urls: Sequence[str], taken: Collection[str], caller_texts: Collection[str], dropped: frozenset[int]
) -> tuple[_NamedImage | None, ...]:
    assets: Final = tuple(map(_image_asset, image_urls))
    unconverted_urls: Final = tuple(url for url, asset in zip(image_urls, assets) if asset is None)
    names: Final = _position_names(len(assets) + len(dropped), taken, (*caller_texts, *unconverted_urls))
    kept_names: Final = (name for position, name in enumerate(names, start=1) if position not in dropped)
    named: Final = tuple((asset, name) for asset, name in zip(assets, kept_names) if asset is not None)
    first_name_of: Final = MappingProxyType(dict(reversed(named)))
    return tuple(None if asset is None else _NamedImage(first_name_of[asset], asset) for asset in assets)


def _named_assets(
    request: DecisionsIRRequest, named_images: Iterable[_NamedImage | None]
) -> Mapping[str, DecisionsAsset]:
    return MappingProxyType(
        {**request.assets, **{image.name: image.asset for image in named_images if image is not None}}
    )


def _message_parts(message: OpenAIDecisionInputMessage) -> tuple[str | OpenAIDecisionInputImage, ...]:
    if isinstance(message.content, str):
        return (message.content,)
    return tuple(
        part.text if isinstance(part, OpenAIDecisionInputText) else part
        for part in message.content
        if not isinstance(part, (OpenAIDecisionInputJSON, OpenAIDecisionInputFile))
    )


def _part_text(
    part: str | OpenAIDecisionInputImage, named_images: Sequence[_NamedImage | None], image_rank: int
) -> str:
    if isinstance(part, str):
        return part
    named: Final = named_images[image_rank - 1]
    return part.image_url if named is None else named.name


def with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRMessages):
        return request
    parts: Final = tuple(chain.from_iterable(map(_message_parts, request.input.messages)))
    named_images: Final = _named_images(
        tuple(part.image_url for part in parts if isinstance(part, OpenAIDecisionInputImage)),
        request.assets,
        tuple(part for part in parts if isinstance(part, str)),
        request.dropped_image_positions,
    )
    image_ranks: Final = accumulate(int(isinstance(part, OpenAIDecisionInputImage)) for part in parts)
    return replace(
        request,
        input=DecisionsIRState(
            state="\n\n".join(_part_text(part, named_images, rank) for part, rank in zip(parts, image_ranks))
        ),
        assets=_named_assets(request, named_images),
    )


def _image_data_url(image: DecisionsImage) -> str:
    if isinstance(image, DecisionsBase64Image):
        return f"data:{image_media_type(image)};base64,{image.base64}"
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
    named_images: Final = _named_images(
        tuple(map(_image_data_url, request.input.images)),
        request.assets,
        (json.dumps(request.input.state, default=str),),
        request.dropped_image_positions,
    )
    names: Final = tuple(image.name for image in named_images if image is not None)
    if not names:
        return request
    return replace(
        request,
        input=DecisionsIRState(
            state=_state_naming(request.input.state, names),
            images=tuple(image for image, named in zip(request.input.images, named_images) if named is None),
        ),
        assets=_named_assets(request, named_images),
    )
