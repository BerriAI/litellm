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
    DecisionsIRQuestion,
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
    position_name: str
    name: str
    asset: DecisionsAsset

    @property
    def reference(self) -> str:
        return self.name if self.name == self.position_name else f"{self.position_name}: {self.name}"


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
    request: DecisionsIRRequest, image_urls: Sequence[str], caller_texts: Collection[str]
) -> tuple[_NamedImage | None, ...]:
    assets: Final = tuple(map(_image_asset, image_urls))
    unconverted_urls: Final = tuple(url for url, asset in zip(image_urls, assets) if asset is None)
    texts: Final = (*caller_texts, *unconverted_urls)
    positions: Final = len(assets) + len(request.dropped_image_positions)
    position_names: Final = _position_names(positions, request.assets, ())
    kept: Final = tuple(index for index in range(positions) if index + 1 not in request.dropped_image_positions)
    asset_names: Final = tuple(position_names[index] for index, asset in zip(kept, assets) if asset is not None)
    names: Final = (
        _position_names(positions, request.assets, (*texts, *position_names, str(request.questions)))
        if any(any(name in text for text in texts) for name in asset_names)
        else position_names
    )
    named: Final = tuple(
        _NamedImage(position_names[index], names[index], asset)
        for index, asset in zip(kept, assets)
        if asset is not None
    )
    first_of: Final = MappingProxyType({image.asset: image for image in reversed(named)})
    return tuple(None if asset is None else first_of[asset] for asset in assets)


def _named_assets(
    request: DecisionsIRRequest, named_images: Iterable[_NamedImage | None]
) -> Mapping[str, DecisionsAsset]:
    return MappingProxyType(
        {**request.assets, **{image.name: image.asset for image in named_images if image is not None}}
    )


_SCRIPTS_WRITTEN_WITHOUT_SPACES: Final = (
    r"\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff\u2e80-\u9fff"
    r"\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\uff66-\uffdc\U00020000-\U0003ffff"
)
_NAME_CHARACTER: Final = rf"(?:\d|[^\W{_SCRIPTS_WRITTEN_WITHOUT_SPACES}])"
_NOT_INSIDE_A_LONGER_NAME: Final = (
    rf"(?<!(?<!\\)(?:{_NAME_CHARACTER}|[./-])){{name}}(?!{_NAME_CHARACTER}|[.-]{_NAME_CHARACTER})"
)


def _json_text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)[1:-1]


def _named_questions(
    request: DecisionsIRRequest, named_images: Iterable[_NamedImage | None]
) -> tuple[DecisionsIRQuestion, ...]:
    new_name_of: Final = MappingProxyType(
        {
            image.position_name: image.name
            for image in named_images
            if image is not None and image.name != image.position_name
        }
    )
    if not new_name_of:
        return request.questions
    caller_names: Final = sorted(map(_json_text, request.assets), key=len, reverse=True)
    names: Final = re.compile(
        "|".join(
            (
                *map(re.escape, caller_names),
                *(_NOT_INSIDE_A_LONGER_NAME.format(name=re.escape(name)) for name in new_name_of),
            )
        )
    )
    return tuple(
        replace(
            question,
            instructions=json.loads(
                names.sub(
                    lambda match: new_name_of.get(match[0], match[0]),
                    json.dumps(question.instructions, default=str, ensure_ascii=False),
                )
            ),
        )
        for question in request.questions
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
    return part.image_url if named is None else named.reference


def with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRMessages):
        return request
    parts: Final = tuple(chain.from_iterable(map(_message_parts, request.input.messages)))
    named_images: Final = _named_images(
        request,
        tuple(part.image_url for part in parts if isinstance(part, OpenAIDecisionInputImage)),
        tuple(part for part in parts if isinstance(part, str)),
    )
    image_ranks: Final = accumulate(int(isinstance(part, OpenAIDecisionInputImage)) for part in parts)
    return replace(
        request,
        input=DecisionsIRState(
            state="\n\n".join(_part_text(part, named_images, rank) for part, rank in zip(parts, image_ranks))
        ),
        assets=_named_assets(request, named_images),
        questions=_named_questions(request, named_images),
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
        request,
        tuple(map(_image_data_url, request.input.images)),
        (json.dumps(request.input.state, default=str),),
    )
    references: Final = tuple(image.reference for image in named_images if image is not None)
    if not references:
        return request
    return replace(
        request,
        input=DecisionsIRState(
            state=_state_naming(request.input.state, references),
            images=tuple(image for image, named in zip(request.input.images, named_images) if named is None),
        ),
        assets=_named_assets(request, named_images),
        questions=_named_questions(request, named_images),
    )
