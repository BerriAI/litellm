import base64
import itertools
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import (
    Final,
    cast,  # noqa: TID251  # moved here unchanged from factory.py with the Gemini helpers that use it
)

from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.constants import MAX_IMAGE_URL_DOWNLOAD_SIZE_MB
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    convert_generic_image_chunk_to_openai_image_obj,
    convert_to_anthropic_image_obj,
)
from litellm.types.llms.anthropic import *
from litellm.types.llms.openai import (
    ChatCompletionAssistantMessage,
    ChatCompletionFunctionMessage,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolMessage,
)
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES, FunctionResponsePartType
from litellm.types.llms.vertex_ai import FunctionCall as VertexFunctionCall
from litellm.types.llms.vertex_ai import FunctionResponse as VertexFunctionResponse
from litellm.types.llms.vertex_ai import PartType as VertexPartType
from litellm.types.utils import GenericImageParsingChunk

from .common_utils import (
    as_openai_image_part,
    parse_tool_call_arguments,
)

_DECODED_JSON: Final = TypeAdapter(object)


def _parsed_gemini_function_call(name: str, arguments: object) -> VertexFunctionCall:
    text: Final = arguments.decode() if isinstance(arguments, (bytes, bytearray)) else arguments
    if text == "":  # pass empty dict, if arguments is empty string - prevents call from failing
        return VertexFunctionCall(name=name, args={"type": "object"})
    if text is not None and not isinstance(text, str):
        raise ValueError(f"Tool call arguments for tool '{name}' must be a JSON string, got {type(text).__name__}")
    args: Final = _DECODED_JSON.validate_python(
        parse_tool_call_arguments(text, tool_name=name, context="Gemini tool invoke")
    )
    mapping: Final = as_str_mapping(args)
    if args is not None and mapping is None:
        raise ValueError(f"Tool call arguments for tool '{name}' must be a JSON object, got {type(args).__name__}")
    return VertexFunctionCall(name=name, args=None if mapping is None else dict(mapping))


def _gemini_function_call(name: str, arguments: object, *, drop_params: bool) -> VertexFunctionCall:
    try:
        return _parsed_gemini_function_call(name, arguments)
    except ValueError:
        if not drop_params:
            raise
        return VertexFunctionCall(name=name, args={})


def _gemini_tool_call_invoke_helper(
    function_call_params: ChatCompletionToolCallFunctionChunk,
    tool_call_id: str | None = None,
    *,
    drop_params: bool = False,
) -> VertexFunctionCall | None:
    function_call: Final = _gemini_function_call(
        function_call_params.get("name", "") or "",
        function_call_params.get("arguments", ""),
        drop_params=drop_params,
    )
    if tool_call_id:
        clean_id: Final = tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
        if clean_id:
            function_call["id"] = clean_id
    return function_call


def encode_tool_call_id_with_signature(tool_call_id: str, thought_signature: str | None) -> str:
    """
    Embed thought signature into tool call ID for OpenAI client compatibility.

    Args:
        tool_call_id: The tool call ID (e.g., "call_abc123...")
        thought_signature: Base64-encoded signature from Gemini response

    Returns:
        Tool call ID with embedded signature if present, otherwise original ID
        Format: call_<uuid>__thought__<base64_signature>

    See: https://ai.google.dev/gemini-api/docs/thought-signatures
    """
    if thought_signature:
        return f"{tool_call_id}{THOUGHT_SIGNATURE_SEPARATOR}{thought_signature}"
    return tool_call_id


_encode_tool_call_id_with_signature = encode_tool_call_id_with_signature


def _tool_call_id_prefix(tool_call_id: object) -> str | None:
    return tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] if isinstance(tool_call_id, str) else None


def _called_tool_name(tool_call_id: str, tool_calls: Sequence[Mapping[str, object]]) -> str | None:
    exact_matches: Final = tuple(call for call in tool_calls if call.get("id") == tool_call_id)
    prefix: Final = _tool_call_id_prefix(tool_call_id)
    prefix_matches: Final = tuple(
        call for call in tool_calls if prefix and _tool_call_id_prefix(call.get("id")) == prefix
    )
    matches: Final = exact_matches or (prefix_matches if len(prefix_matches) == 1 else ())
    function: Final = matches[0].get("function") if matches else None
    name: Final = function.get("name") if isinstance(function, Mapping) else None
    return name if isinstance(name, str) else None


def _is_strict_base64(value: str) -> bool:
    try:
        base64.b64decode(value, validate=True)
    except ValueError:
        return False
    return True


def get_thought_signature_from_tool(tool: Mapping[str, object]) -> str | None:
    """Extract thought signature from tool call's provider_specific_fields.

    If not provided try to extract thought signature from tool call id

    Checks both tool.provider_specific_fields and tool.function.provider_specific_fields.
    Returns None when the tool call carries no signature or its id-embedded signature is not
    valid base64; callers decide whether a placeholder signature is needed.
    """
    # First check tool's provider_specific_fields
    provider_fields: Final = tool.get("provider_specific_fields") or {}
    if isinstance(provider_fields, dict):
        typed_provider_fields: Final = cast(  # cast-ok: preserve dynamic provider response fields
            dict[str, object], provider_fields
        )
        signature_from_tool_fields: Final = typed_provider_fields.get("thought_signature")
        if signature_from_tool_fields:
            return cast(str, signature_from_tool_fields)  # cast-ok: untyped provider response field

    # Then check function's provider_specific_fields
    function: Final = tool.get("function")
    if function:
        if isinstance(function, dict):
            function_dict: Final = cast(  # cast-ok: preserve dynamic provider response fields
                dict[str, object], function
            )
            func_provider_fields: Final = function_dict.get("provider_specific_fields") or {}
            if isinstance(func_provider_fields, dict):
                typed_func_provider_fields: Final = cast(  # cast-ok: preserve dynamic provider response fields
                    dict[str, object], func_provider_fields
                )
                signature_from_function_fields: Final = typed_func_provider_fields.get("thought_signature")
                if signature_from_function_fields:
                    return cast(str, signature_from_function_fields)  # cast-ok: untyped provider response field
        elif hasattr(function, "provider_specific_fields") and getattr(function, "provider_specific_fields"):
            function_provider_fields: Final[object] = getattr(function, "provider_specific_fields", None)
            if isinstance(function_provider_fields, dict):
                typed_function_provider_fields: Final = cast(  # cast-ok: provider fields are dynamic
                    dict[str, object], function_provider_fields
                )
                signature_from_model_fields: Final = typed_function_provider_fields.get("thought_signature")
                if signature_from_model_fields:
                    return cast(str, signature_from_model_fields)  # cast-ok: untyped provider response field
    # Check if thought signature is embedded in tool call ID
    tool_call_id: Final = cast(  # cast-ok: tool IDs come from model responses
        str, tool.get("id")
    )
    if tool_call_id and THOUGHT_SIGNATURE_SEPARATOR in tool_call_id:
        parts: Final = tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)
        if len(parts) == 2:
            _, signature = parts
            return signature if _is_strict_base64(signature) else None
    return None


_get_thought_signature_from_tool = get_thought_signature_from_tool


def get_dummy_thought_signature() -> str:
    """Generate a dummy thought signature for models that require it.

    This is used when transferring conversation history from older models
    (like gemini-2.5-flash) to gemini-3, which requires thought_signature
    for strict validation. Google documents it as a last resort that "will
    negatively impact model performance", so callers must only fall back to it
    when no real signature is available.

    See:
    https://ai.google.dev/gemini-api/docs/thought-signatures#faqs
    https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/thought-signatures
    """
    dummy_data: Final = b"skip_thought_signature_validator"
    return base64.b64encode(dummy_data).decode("utf-8")


def convert_to_gemini_tool_call_invoke(
    message: ChatCompletionAssistantMessage,
    model: str | None = None,
    forward_function_call_id: bool = False,
    custom_llm_provider: str | None = None,
    drop_params: bool = False,
) -> list[VertexPartType]:
    """
    OpenAI tool invokes:
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_abc123",
          "type": "function",
          "function": {
            "name": "get_current_weather",
            "arguments": "{\n\"location\": \"Boston, MA\"\n}"
          }
        }
      ]
    },
    """
    """
    Gemini tool call invokes:
    {
      "role": "model",
      "parts": [
        {
          "functionCall": {
            "name": "get_current_weather",
            "args": {
              "unit": "fahrenheit",
              "predicted_temperature": 45,
              "location": "Boston, MA",
            }
          }
        }
      ]
    }
    """

    """
    - json.load the arguments
    """
    try:
        _parts_list: Final[list[VertexPartType]] = []
        tool_calls: Final = message.get("tool_calls", None)
        function_call: Final = message.get("function_call", None)

        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            VertexGeminiConfig,
        )

        needs_dummy_signature: Final = model is not None and VertexGeminiConfig.is_gemini_3_or_newer(model)

        if tool_calls is not None:
            for tool in tool_calls:
                if "function" in tool:
                    gemini_function_call: VertexFunctionCall | None = _gemini_tool_call_invoke_helper(
                        function_call_params=tool["function"],
                        tool_call_id=(tool.get("id") if forward_function_call_id else None),
                        drop_params=drop_params,
                    )
                    if gemini_function_call is not None:
                        part_dict: VertexPartType = {"function_call": gemini_function_call}
                        thought_signature = get_thought_signature_from_tool(dict(tool))
                        # Gemini signs only the first functionCall part of a parallel batch, so scope the
                        # placeholder fallback to that part instead of fabricating one per sibling call:
                        # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/thought-signatures#parallel_function_calling_example
                        is_first_function_call = len(_parts_list) == 0
                        if not thought_signature and is_first_function_call and needs_dummy_signature:
                            thought_signature = get_dummy_thought_signature()
                        if thought_signature:
                            part_dict["thoughtSignature"] = thought_signature

                        _parts_list.append(part_dict)
                    else:  # don't silently drop params. Make it clear to user what's happening.
                        raise Exception(
                            f"function_call missing. Received tool call with 'type': 'function'. No function call in argument - {tool}"
                        )
        elif function_call is not None:
            gemini_function_call = _gemini_tool_call_invoke_helper(
                function_call_params=function_call, drop_params=drop_params
            )
            if gemini_function_call is not None:
                part_dict_function: Final[VertexPartType] = {"function_call": gemini_function_call}

                # Extract thought signature from function_call's provider_specific_fields
                thought_signature = None
                provider_fields: Final = (
                    function_call.get("provider_specific_fields") if isinstance(function_call, dict) else {}
                )
                if isinstance(provider_fields, dict):
                    thought_signature = provider_fields.get("thought_signature")

                # If no signature found and model is gemini-3, use dummy signature
                if not thought_signature and needs_dummy_signature:
                    thought_signature = get_dummy_thought_signature()

                if thought_signature:
                    part_dict_function["thoughtSignature"] = thought_signature

                _parts_list.append(part_dict_function)
            else:  # don't silently drop params. Make it clear to user what's happening.
                raise Exception(
                    f"function_call missing. Received tool call with 'type': 'function'. No function call in argument - {message}"
                )
        return _parts_list
    except Exception as e:
        raise litellm.BadRequestError(
            message=f"Unable to convert openai tool calls={message} to gemini tool calls. Received error={e}",
            model=model or "",
            llm_provider=custom_llm_provider or "vertex_ai",
        ) from e


def _json_children(node: object) -> Iterable[object]:
    mapping: Final = as_str_mapping(node)
    if mapping is not None:
        return mapping.values()
    items: Final = as_object_list(node)
    if items is not None:
        return (child for child in items if not isinstance(child, list))
    return ()


def _next_json_level(level: tuple[object, ...], _: None) -> tuple[object, ...]:
    return tuple(itertools.chain.from_iterable(_json_children(node) for node in level))


def _is_part_reference(node: object) -> bool:
    mapping: Final = as_str_mapping(node)
    if mapping is None:
        return False
    ref: Final = mapping.get("$ref")
    return isinstance(ref, str) and ref != ""


_REF_CHAR_ESCAPE: Final = re.compile(r"\\u00(?:24|72|65|66)")


def _may_spell_ref_key(raw_json: str) -> bool:
    """JSON text can only spell the key $ref literally or by \\u-escaping one of its four characters"""
    return '"$ref"' in raw_json or _REF_CHAR_ESCAPE.search(raw_json) is not None


def _contains_part_reference(payload: object) -> bool:
    """Gemini reads a {"$ref": "<non-empty string>"} object in a function_response as a pointer to one of its parts,
    unless it sits under a list nested directly in a list

    Google does not document this. It was observed on the Gemini API and Vertex AI on 2026-10-15, see issue #38223
    """
    levels: Final = itertools.takewhile(
        bool, itertools.accumulate(itertools.repeat(None), _next_json_level, initial=(payload,))
    )
    return any(_is_part_reference(node) for node in itertools.chain.from_iterable(levels))


@dataclass(frozen=True, slots=True)
class GeminiMediaSource:
    url: str
    format: str | None = None
    detail: str | None = None
    video_metadata: Mapping[str, object] | None = None
    inline_in_tool_result: bool = False
    document_metadata: Mapping[str, object] | None = None
    spreadsheet_metadata: Mapping[str, object] | None = None
    audio_metadata: Mapping[str, object] | None = None
    max_download_bytes: int | None = None
    malformed_slices: tuple[str, ...] = ()


def _malformed_slices(fields: Mapping[str, object], keys: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(key for key in keys if fields.get(key) is not None and as_str_mapping(fields.get(key)) is None)


def require_well_formed_slices(
    source: GeminiMediaSource, *, model: str | None, custom_llm_provider: str, drop_params: bool
) -> GeminiMediaSource:
    if not source.malformed_slices or drop_params:
        return source
    raise litellm.BadRequestError(
        message=(
            f"{', '.join(source.malformed_slices)} on media must be an object. "
            "Fix them, remove them, or set drop_params=True."
        ),
        model=model or "",
        llm_provider=custom_llm_provider,
    )


def gemini_tool_media_needs_download(source: GeminiMediaSource) -> bool:
    from litellm.llms.vertex_ai.common_utils import gemini_fetches_url_itself

    return (
        source.inline_in_tool_result
        and source.url.startswith(("http://", "https://"))
        and not gemini_fetches_url_itself(source.url)
    )


def checked_gemini_video_part(
    content: Mapping[str, object],
    part: VertexPartType,
    *,
    model: str | None,
    custom_llm_provider: str,
    drop_params: bool,
) -> VertexPartType | None:
    if content.get("type") != "video_url":
        return part
    media: Final = part.get("inline_data") or part.get("file_data")
    mime_type: Final = media.get("mime_type") if media is not None else None
    if not mime_type or mime_type.startswith("video/"):
        return part
    if drop_params:
        return None
    raise litellm.BadRequestError(
        message=(
            f"Invalid message content: video_url must link a video file or a YouTube video, but it holds {mime_type}. "
            "Link the video itself or set drop_params=True."
        ),
        model=model or "",
        llm_provider=custom_llm_provider,
    )


def _gemini_media_format(fields: Mapping[str, object]) -> str | None:
    hint: Final = fields.get("format") or fields.get("mime_type") or fields.get("content_type")
    return hint if isinstance(hint, str) else None


def _gemini_inline_url(source: str, format: str | None) -> str:
    if not format or source.startswith(("data:", "http://", "https://", "gs://")):
        return source
    return convert_generic_image_chunk_to_openai_image_obj(
        GenericImageParsingChunk(type="base64", media_type=format, data=source)
    )


def _gemini_url_media_source(url: str, fields: Mapping[str, object]) -> GeminiMediaSource:
    detail: Final = fields.get("detail")
    media_format: Final = _gemini_media_format(fields)
    return GeminiMediaSource(
        url=_gemini_inline_url(url, media_format),
        format=media_format,
        detail=detail if isinstance(detail, str) else None,
        video_metadata=as_str_mapping(fields.get("video_metadata")),
        inline_in_tool_result=True,
        audio_metadata=as_str_mapping(fields.get("audio_metadata")),
        malformed_slices=_malformed_slices(fields, ("video_metadata", "audio_metadata")),
    )


_MAX_VIDEO_DOWNLOAD_BYTES: Final = int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)


def _gemini_video_url_source(content: Mapping[str, object]) -> GeminiMediaSource | None:
    video_url: Final = content.get("video_url")
    video_fields: Final = {**content, **(as_str_mapping(video_url) or {})}
    url: Final = video_url if isinstance(video_url, str) else video_fields.get("url")
    if not isinstance(url, str) or not url:
        return None
    return replace(_gemini_url_media_source(url, video_fields), max_download_bytes=_MAX_VIDEO_DOWNLOAD_BYTES)


def gemini_media_source(content: Mapping[str, object], *, prefer_file_id: bool = False) -> GeminiMediaSource | None:
    content_type: Final = content.get("type")
    if content_type in ("image", "input_image", "image_url"):
        image: Final = as_openai_image_part(content)
        if image is None:
            return None
        image_url: Final = image["image_url"]
        return _gemini_url_media_source(
            image_url if isinstance(image_url, str) else image_url["url"],
            {**content, **(as_str_mapping(content.get("image_url")) or {})},
        )
    if content_type == "video_url":
        return _gemini_video_url_source(content)
    if content_type == "input_audio":
        audio: Final = as_str_mapping(content.get("input_audio"))
        if audio is None:
            return None
        audio_data: Final = audio.get("data")
        audio_format: Final = audio.get("format")
        if not isinstance(audio_data, str) or not isinstance(audio_format, str):
            return None
        audio_mime: Final = audio_format if audio_format.startswith("audio/") else f"audio/{audio_format}"
        audio_fields: Final = {**content, **audio}
        return GeminiMediaSource(
            url=convert_generic_image_chunk_to_openai_image_obj(
                GenericImageParsingChunk(type="base64", media_type=audio_mime, data=audio_data)
            ),
            format=audio_mime,
            audio_metadata=as_str_mapping(audio_fields.get("audio_metadata")),
            malformed_slices=_malformed_slices(audio_fields, ("audio_metadata",)),
        )
    if content_type not in ("file", "input_file"):
        return None
    nested_file: Final = content.get("file")
    file: Final = {**content, **(as_str_mapping(nested_file) or {})}
    file_data: Final = (
        content.get("file_data") or file.get("file_data") or (nested_file if isinstance(nested_file, str) else None)
    )
    file_id: Final = file.get("file_id") or file.get("file_url")
    candidates: Final = (file_id, file_data) if prefer_file_id else (file_data, file_id)
    source: Final = next((value for value in candidates if isinstance(value, str) and value), None)
    if source is None:
        return None
    file_format: Final = _gemini_media_format(file)
    file_detail: Final = file.get("resolution") or file.get("detail")
    return GeminiMediaSource(
        url=_gemini_inline_url(source, file_format) if source == file_data else source,
        format=file_format,
        detail=file_detail if isinstance(file_detail, str) else None,
        video_metadata=as_str_mapping(file.get("video_metadata")),
        inline_in_tool_result=source == file_data,
        document_metadata=as_str_mapping(file.get("document_metadata")),
        spreadsheet_metadata=as_str_mapping(file.get("spreadsheet_metadata")),
        audio_metadata=as_str_mapping(file.get("audio_metadata")),
        malformed_slices=_malformed_slices(
            file, ("video_metadata", "document_metadata", "spreadsheet_metadata", "audio_metadata")
        ),
    )


def _gemini_tool_media_part(
    content: Mapping[str, object],
    custom_llm_provider: str | None,
    model: str | None,
    *,
    nested: bool,
    vertex_project: str | None,
    vertex_credentials: VERTEX_CREDENTIALS_TYPES | None,
    drop_params: bool = False,
) -> VertexPartType | None:
    from litellm.llms.vertex_ai.common_utils import GEMINI_FILES_API_URI_PREFIXES, gemini_fetches_url_itself
    from litellm.llms.vertex_ai.gemini.transformation import (
        encode_gemini_media_source,
        vertex_supported_media_source,
    )

    source: Final = gemini_media_source(content)
    if source is None:
        if content.get("type") == "video_url" and not drop_params:
            raise litellm.BadRequestError(
                message="Invalid message content: element type is 'video_url' but it has no 'url'",
                model=model or "",
                llm_provider=custom_llm_provider or "gemini",
            )
        return None
    checked_source: Final = require_well_formed_slices(
        source, model=model, custom_llm_provider=custom_llm_provider or "gemini", drop_params=drop_params
    )
    vertex: Final = custom_llm_provider in ("vertex_ai", "vertex_ai_beta")
    vertex_nested: Final = nested and vertex
    kept_source: Final = (
        vertex_supported_media_source(
            checked_source,
            in_tool_result=nested,
            is_video_url=content.get("type") == "video_url",
            model=model,
            custom_llm_provider=custom_llm_provider or "vertex_ai",
            drop_params=drop_params,
        )
        if vertex
        else checked_source
    )
    inline_only: Final = nested and not vertex_nested and not source.url.startswith(GEMINI_FILES_API_URI_PREFIXES)
    if inline_only and (source.url.startswith("gs://") or gemini_fetches_url_itself(source.url)):
        if drop_params:
            verbose_logger.warning("Dropped a media link from a Gemini tool result, which takes inline data only")
            return None
        raise litellm.BadRequestError(
            message=(
                "Gemini tool results require inline media data. "
                "Use a data URL, move the link to a user message, or set drop_params=True."
            ),
            model=model or "",
            llm_provider=custom_llm_provider or "gemini",
        )
    try:
        encoded_source: Final = (
            replace(
                kept_source,
                url=convert_generic_image_chunk_to_openai_image_obj(
                    convert_to_anthropic_image_obj(
                        kept_source.url, format=kept_source.format, max_bytes=kept_source.max_download_bytes
                    )
                ),
            )
            if gemini_tool_media_needs_download(kept_source)
            or (inline_only and kept_source.url.startswith(("http://", "https://")))
            else kept_source
        )
        part: Final = encode_gemini_media_source(
            encoded_source, model, vertex_project, vertex_credentials, custom_llm_provider=custom_llm_provider
        )
        if vertex_nested and "file_data" in part and not part["file_data"].get("mime_type"):
            raise litellm.BadRequestError(
                message="Vertex tool result file references require an explicit MIME type in format.",
                model=model or "",
                llm_provider=custom_llm_provider or "vertex_ai",
            )
        return checked_gemini_video_part(
            content,
            part,
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
    except litellm.ImageFetchError:
        skip_unfetched_media(
            content,
            location="a tool result",
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
        return None
    except litellm.BadRequestError:
        raise
    except Exception:
        skip_unfetched_media(
            content,
            location="a tool result",
            model=model,
            custom_llm_provider=custom_llm_provider or "gemini",
            drop_params=drop_params,
        )
        return None


def skip_unfetched_media(
    content: Mapping[str, object], *, location: str, model: str | None, custom_llm_provider: str, drop_params: bool
) -> None:
    if content.get("type") == "video_url" and not drop_params:
        raise litellm.BadRequestError(
            message=f"Could not download the video in {location}. Fix the link or set drop_params=True.",
            model=model or "",
            llm_provider=custom_llm_provider,
        ) from None
    verbose_logger.warning("Dropped media from %s because it could not be downloaded", location)


def _function_response_part(part: VertexPartType, *, include_file_inspection: bool) -> FunctionResponsePartType:
    from litellm.llms.vertex_ai.gemini.transformation import gemini_file_inspection_metadata

    inline: Final = (
        FunctionResponsePartType(inline_data=part["inline_data"])
        if "inline_data" in part
        else FunctionResponsePartType()
    )
    file: Final = (
        FunctionResponsePartType(file_data=part["file_data"]) if "file_data" in part else FunctionResponsePartType()
    )
    resolution: Final = (
        FunctionResponsePartType(media_resolution=part["media_resolution"])
        if "media_resolution" in part
        else FunctionResponsePartType()
    )
    clip: Final = (
        FunctionResponsePartType(video_metadata=part["video_metadata"])
        if "video_metadata" in part
        else FunctionResponsePartType()
    )
    selection: Final = (
        FunctionResponsePartType(
            **gemini_file_inspection_metadata(
                document_metadata=part.get("document_metadata"),
                spreadsheet_metadata=part.get("spreadsheet_metadata"),
                audio_metadata=part.get("audio_metadata"),
            )
        )
        if include_file_inspection
        else FunctionResponsePartType()
    )
    return inline | file | resolution | clip | selection


def convert_to_gemini_tool_call_result(
    message: ChatCompletionToolMessage | ChatCompletionFunctionMessage,
    last_message_with_tool_calls: dict[str, object] | None,
    forward_function_call_id: bool = False,
    supports_multimodal_function_responses: bool = True,
    *,
    custom_llm_provider: str | None = None,
    model: str | None = None,
    vertex_project: str | None = None,
    vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None,
    drop_params: bool = False,
) -> VertexPartType | list[VertexPartType]:
    """
    OpenAI message with a tool result looks like:
    {
        "tool_call_id": "tool_1",
        "role": "tool",
        "content": "function result goes here",
    },

    # NOTE: Function messages have been deprecated
    OpenAI message with a function call result looks like:
    {
        "role": "function",
        "name": "get_current_weather",
        "content": "function result goes here",
    }

    Supports content with images for Computer Use:
    {
        "role": "tool",
        "tool_call_id": "call_abc123",
        "content": [
            {"type": "text",       "text": "I found the requested image:"},
            {"type": "input_image", "image_url": "https://example.com/image.jpg" }
        ]
    }
    """
    from litellm.types.llms.vertex_ai import BlobType

    content_str: str = ""
    media_parts: Final[list[VertexPartType]] = []

    if "content" in message:
        if isinstance(message["content"], str):
            content_str = message["content"]
            # Detect data-URL images (e.g. from Anthropic tool_result with a single image block
            # that was serialised as a plain string by translate_anthropic_messages_to_openai)
            # and promote them to inline_data so Gemini receives actual image bytes.
            if content_str[:5].lower() == "data:" and ";base64," in content_str:
                try:
                    mime_rest: Final = content_str[5:].split(";base64,", 1)
                    if len(mime_rest) == 2 and mime_rest[0].startswith("image/"):
                        # Strip any extra parameters (e.g. ";charset=UTF-8") from the MIME segment
                        clean_mime: Final = mime_rest[0].split(";")[0].strip()
                        media_parts.append({"inline_data": BlobType(data=mime_rest[1], mime_type=clean_mime)})
                        content_str = ""
                except Exception as e:
                    verbose_logger.warning("Failed to parse data URL in tool response: %s", e)
        elif isinstance(message["content"], list):
            content_list: Final = message["content"]
            for content in content_list:
                content_type = content.get("type", "")
                if content_type == "text":
                    content_str += content.get("text", "")
                elif (
                    media_part := _gemini_tool_media_part(
                        content,
                        custom_llm_provider,
                        model,
                        nested=supports_multimodal_function_responses,
                        vertex_project=vertex_project,
                        vertex_credentials=vertex_credentials,
                        drop_params=drop_params,
                    )
                ) is not None:
                    media_parts.append(media_part)
    # Recover name from last message with tool calls
    msg_tool_call_id: Final = message.get("tool_call_id", None)
    prior_tool_calls: Final = cast(  # cast-ok: an assistant message's tool_calls is a list of tool call dicts
        "Sequence[Mapping[str, object]]", (last_message_with_tool_calls or {}).get("tool_calls") or ()
    )
    called_tool_name: Final = (
        _called_tool_name(msg_tool_call_id, prior_tool_calls)
        if last_message_with_tool_calls and isinstance(msg_tool_call_id, str) and msg_tool_call_id
        else None
    )
    name: Final[str | None] = called_tool_name if called_tool_name is not None else message.get("name", "")

    # Echo the OpenAI tool_call_id on functionResponse (strip thought-signature suffix).
    gemini_call_id: str | None = None
    if forward_function_call_id:
        raw_tool_call_id: Final = message.get("tool_call_id")
        if raw_tool_call_id and isinstance(raw_tool_call_id, str):
            stripped_id: Final = raw_tool_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
            if stripped_id:
                gemini_call_id = stripped_id

    if not name:
        raise Exception(
            f"Missing corresponding tool call for tool response message. Received - message={message}, last_message_with_tool_calls={last_message_with_tool_calls}"
        )

    # Parse response data - support both JSON string and plain string
    # For Computer Use, the response should contain structured data like {"url": "..."}
    response_data: dict
    try:
        if content_str.strip().startswith("{") or content_str.strip().startswith("["):
            # Try to parse as JSON (for Computer Use structured responses)
            parsed: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(content_str)))
            if isinstance(parsed, dict) and not (_may_spell_ref_key(content_str) and _contains_part_reference(parsed)):
                response_data = parsed  # Use the parsed JSON directly
            else:
                response_data = {"content": content_str}
        else:
            response_data = {"content": content_str}
    except (json.JSONDecodeError, ValueError):
        # Not valid JSON, wrap in content field
        response_data = {"content": content_str}

    # We can't determine from openai message format whether it's a successful or
    # error call result so default to the successful result template
    _function_response: Final = VertexFunctionResponse(
        name=name,
        response=response_data,
    )
    if gemini_call_id:
        _function_response["id"] = gemini_call_id

    _part: Final[VertexPartType] = {"function_response": _function_response}

    if media_parts:
        if not supports_multimodal_function_responses:
            return [_part, *media_parts]
        _function_response["parts"] = [
            _function_response_part(part, include_file_inspection=custom_llm_provider == "gemini")
            for part in media_parts
            if "inline_data" in part or "file_data" in part
        ]
        return [_part]

    return _part


__all__ = [
    "VERTEX_CREDENTIALS_TYPES",
    "_MAX_VIDEO_DOWNLOAD_BYTES",
    "_REF_CHAR_ESCAPE",
    "FunctionResponsePartType",
    "GeminiMediaSource",
    "VertexFunctionCall",
    "VertexFunctionResponse",
    "VertexPartType",
    "_called_tool_name",
    "_contains_part_reference",
    "_encode_tool_call_id_with_signature",
    "_function_response_part",
    "_gemini_function_call",
    "_gemini_inline_url",
    "_gemini_media_format",
    "_gemini_tool_call_invoke_helper",
    "_gemini_tool_media_part",
    "_gemini_url_media_source",
    "_gemini_video_url_source",
    "_get_thought_signature_from_tool",
    "_is_part_reference",
    "_is_strict_base64",
    "_json_children",
    "_malformed_slices",
    "_may_spell_ref_key",
    "_next_json_level",
    "_parsed_gemini_function_call",
    "_tool_call_id_prefix",
    "checked_gemini_video_part",
    "convert_to_gemini_tool_call_invoke",
    "convert_to_gemini_tool_call_result",
    "encode_tool_call_id_with_signature",
    "gemini_media_source",
    "gemini_tool_media_needs_download",
    "get_dummy_thought_signature",
    "get_thought_signature_from_tool",
    "require_well_formed_slices",
    "skip_unfetched_media",
]
