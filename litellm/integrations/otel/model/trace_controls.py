"""The caller's Langfuse trace controls, parsed from the live callback kwargs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from pydantic import TypeAdapter, ValidationError

from litellm.integrations.langfuse.langfuse_otel_attributes import default_langfuse_tags
from litellm.integrations.otel.model.utils import as_str, as_str_mapping

LANGFUSE_HEADER_PREFIX: Final = "langfuse_"
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_NO_MAPPING: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class TraceControls:
    """The caller's trace-level Langfuse controls: ``metadata.trace_name`` / ``trace_user_id`` / ``session_id`` /
    ``tags`` / ``trace_release`` / ``trace_version`` (else ``version``) / ``mask_input`` / ``mask_output`` on the
    request (SDK or proxy body), with the proxy's ``langfuse_<control>`` headers winning over the body for all but
    ``tags`` and the masks, which are on when any of them turns them on. ``existing_trace_id`` and
    ``update_trace_keys`` are deliberately not carried, and ``trace_id`` is not an attribute: it picks the trace a
    Langfuse exporter exports the call in (``plumbing.named_trace``)."""

    name: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    tags: tuple[str, ...] = ()
    release: str | None = None
    version: str | None = None
    mask_input: bool = False
    mask_output: bool = False


def caller_trace_controls(
    kwargs: Mapping[str, object],
    *,
    langfuse_defaults: Literal["request", "completed"] | None = None,
    carried_tags: object = None,
) -> TraceControls:
    """``carried_tags`` are the tags already on the span being stamped. A call with no caller tags of its own, such as
    a sub-call litellm makes while serving the request, adds its default tags to them instead of replacing them."""
    request: Final = as_str_mapping(kwargs.get("litellm_params"))
    if request is None:
        return TraceControls()
    proxy_request: Final = as_str_mapping(request.get("proxy_server_request"))
    user_metadata: Final = as_str_mapping(request.get("metadata")) or _NO_MAPPING
    model_metadata: Final = as_str_mapping(request.get("litellm_metadata")) or _NO_MAPPING
    bodies: Final = (user_metadata, model_metadata)
    sources: Final = (*((proxy_request,) if proxy_request is not None else ()), *bodies)
    header_maps: Final = tuple(
        headers for source in sources if (headers := as_str_mapping(source.get("headers"))) is not None
    )

    def scalar(control: str) -> str | None:
        from_header: Final = next(
            (
                value
                for headers in header_maps
                if (value := as_str(headers.get(f"{LANGFUSE_HEADER_PREFIX}{control}"))) is not None
            ),
            None,
        )
        if from_header:
            return from_header
        return next((value for body in bodies if (value := as_str(body.get(control)))), None)

    def flag(control: str) -> bool:
        from_header: Final = next(
            (value for headers in header_maps if (value := headers.get(f"{LANGFUSE_HEADER_PREFIX}{control}")) is not None),
            None,
        )
        return any(_is_set(value) for value in (from_header, *(body.get(control) for body in bodies)))

    caller_tags: Final = next((tags for body in bodies if (tags := _str_items(body.get("tags")))), ())
    default_tags: Final = (
        default_langfuse_tags(
            kwargs,
            {**user_metadata, **model_metadata},
            completed=langfuse_defaults == "completed",
        )
        if langfuse_defaults is not None
        else ()
    )
    return TraceControls(
        name=scalar("trace_name"),
        user_id=scalar("trace_user_id"),
        session_id=scalar("session_id"),
        tags=tuple(dict.fromkeys((*(caller_tags or _str_items(carried_tags)), *default_tags)))
        if default_tags
        else caller_tags,
        release=scalar("trace_release"),
        version=scalar("trace_version") or scalar("version"),
        mask_input=flag("mask_input"),
        mask_output=flag("mask_output"),
    )


def _is_set(value: object) -> bool:
    if isinstance(value, str):
        return bool(value) and value.strip().lower() != "false"
    return bool(value)


def _str_items(value: object) -> tuple[str, ...]:
    try:
        items: Final = _ITEMS.validate_python(value)
    except ValidationError:
        return ()
    return tuple(item for item in items if isinstance(item, str) and item)
