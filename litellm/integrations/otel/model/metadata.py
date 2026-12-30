"""The single translation layer between a request's metadata and the spans.

Every relevant field litellm exposes about a request — the user-facing model,
the model actually dispatched to the provider, the deployment, and the caller's
identity (team, key, end-user) — is parsed **once**, here, out of the
``StandardLoggingPayload`` (or a ``UserAPIKeyAuth`` at the auth boundary). Span
data, baggage promotion, and the mappers then read these typed fields instead of
each digging into the raw ``metadata`` / ``hidden_params`` dicts.

Two models live here because a request's identity is known *before* its model
resolution is:

* :class:`RequestIdentity` — team / key / end-user, seeded into Baggage at the
  auth boundary (``from_user_api_key_auth``), before routing has picked a
  deployment. ``provider_model`` is therefore absent from that early seed and is
  only filled in from the payload once the call closes.
* :class:`RequestContext` — the full picture available at close: the resolved
  request vs. provider model split, plus the response model, model group, model
  id, and api base, wrapping the :class:`RequestIdentity`.

The request-vs-provider model split is the subtle part. On the proxy a caller
asks for a *model group* (e.g. ``gpt-4o``) that routes to a concrete deployment
(e.g. ``azure/my-deployment``); the two are distinct and both worth recording.
``StandardLoggingPayload`` exposes them as:

* ``model_group`` — the user-facing name the caller requested.
* ``model`` — already reconstructed (see ``reconstruct_model_name``) to the name
  litellm dispatched to the provider (the deployment, provider-prefixed).
* ``hidden_params.litellm_model_name`` — a secondary source for the dispatched
  model (populated only on some call paths, e.g. files).

So ``gen_ai.request.model`` is the *group* (the group an auto router picked, when
one routed the call; the call model on the SDK path, which has no group), and
``litellm.provider.model`` is the *dispatched* model. They coincide on the SDK
path, which is correct.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast, get_args

from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.integrations.otel.model.semconv import PASSTHROUGH_OPERATION_KEY, GenAIOperation, resolve_operation
from litellm.integrations.otel.model.trace_controls import TraceControls, caller_trace_controls
from litellm.integrations.otel.model.utils import as_str, as_str_mapping, to_seconds
from litellm.integrations.otel.routing import routed_model_name
from litellm.litellm_core_utils import core_helpers
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.types.utils import InternalCallOrigin

if TYPE_CHECKING:
    from litellm.types.utils import StandardLoggingPayload

_INTERNAL_CALL_ORIGINS: Final[frozenset[str]] = frozenset(get_args(InternalCallOrigin))
_AUTH_ATTRIBUTE: Final = TypeAdapter(object)
IDENTITY_METADATA_FIELDS: Final = (
    "user_api_key_alias",
    "user_api_key_user_id",
    "user_api_key_end_user_id",
    "user_api_key_team_id",
    "user_api_key_team_alias",
    "user_api_key_org_id",
)

_KEY_IDENTITY_PREFIX: Final = "user_api_key"
_LEGACY_TEAM_METADATA_KEYS: Final = frozenset({"team_id", "team_alias"})

REQUESTER_METADATA_KEY: Final = "requester_metadata"
REQUESTER_METADATA_PATH: Final = f"{REQUESTER_METADATA_KEY}."
_USER_ID_METADATA_FIELDS: Final[tuple[str, ...]] = ("user.id", "user_id", "trace_user_id")
_MAX_USER_ID_LENGTH: Final = 1024
_NO_METADATA: Final[Mapping[str, object]] = MappingProxyType({})


def allowlisted_metadata(metadata: Mapping[str, str], metadata_keys: tuple[str, ...]) -> Mapping[str, str]:
    return MappingProxyType(
        {
            meta_key.removeprefix(REQUESTER_METADATA_PATH): value
            for meta_key in metadata_keys
            if (value := metadata.get(meta_key))
        }
    )


@dataclass(frozen=True)
class RequestIdentity:
    call_id: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    # The team's free-form metadata, carried raw (empty/missing -> None) and
    # filtered to an operator allowlist only at Baggage-promotion time, so an
    # unconfigured deployment never promotes any of it.
    team_metadata: Mapping[str, object] | None = None
    key_hash: str | None = None
    end_user: str | None = None
    # The model litellm dispatched to the provider. Only known once the call
    # completes (routing has picked a deployment), so it's absent from the
    # auth-time seed and filled only from the payload.
    provider_model: str | None = None
    request_route: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict[str, str])
    user_id: str | None = None

    @classmethod
    def from_payload(
        cls,
        payload: StandardLoggingPayload,
        named_user_id: str | None = None,
    ) -> RequestIdentity:
        """Parse caller identity out of a closed request's payload metadata.

        ``provider_model`` is resolved here too (see :func:`resolve_provider_model`)
        so the identity carried into Baggage labels every span with the dispatched
        model, not just the user-facing one.
        """
        raw_meta: Final = cast(Mapping[str, object], payload.get("metadata") or {})
        metadata: Final = MappingProxyType(dict(flatten_metadata(raw_meta)))
        end_user: Final = as_str(payload.get("end_user")) or as_str(raw_meta.get("user_api_key_end_user_id"))
        params: Final = _as_mapping(cast(Mapping[str, object], payload).get("model_parameters"))  # cast-ok: TypedDict
        identity: Final = cls(
            call_id=as_str(payload.get("litellm_call_id")) or as_str(payload.get("id")),
            # StandardLoggingMetadata's canonical key is ``user_api_key_team_id``;
            # the bare ``team_id`` is a legacy alias and is often empty, so prefer
            # the canonical key and fall back to the alias.
            team_id=as_str(raw_meta.get("user_api_key_team_id")) or as_str(raw_meta.get("team_id")),
            team_alias=as_str(raw_meta.get("user_api_key_team_alias")) or as_str(raw_meta.get("team_alias")),
            team_metadata=_team_metadata_dict(raw_meta.get("user_api_key_team_metadata")),
            key_hash=as_str(raw_meta.get("user_api_key_hash")),
            end_user=end_user,
            provider_model=resolve_provider_model(payload),
            request_route=as_str(raw_meta.get("user_api_key_request_route")),
            metadata=metadata,
            user_id=(
                named_user_id
                or caller_user_id(raw_meta)
                or usable_user_id(end_user)
                or usable_user_id(params.get("user"))
            ),
        )
        return _exported_identity(identity)

    @classmethod
    def from_user_api_key_auth(
        cls, auth: object, request_metadata: Mapping[str, object] | None = None
    ) -> RequestIdentity:
        """Identity from a ``UserAPIKeyAuth`` (duck-typed to keep this module
        free of a proxy import).

        Used in the pre-call hook to seed Baggage early — before any LLM,
        guardrail, or service span is created — so the whole request's spans
        inherit identity, not just the LLM-call span. Metadata sub-keys use the
        ``user_api_key_*`` names that ``baggage.DEFAULT_BAGGAGE_METADATA_KEYS``
        promotes; ``request_metadata`` (the caller's ``requester_metadata``
        snapshot) is flattened to dotted keys so ``requester_metadata.<key>``
        resolves too.
        """
        get: Final[Callable[[str], object]] = lambda name: _AUTH_ATTRIBUTE.validate_python(getattr(auth, name, None))  # noqa: E731
        auth_meta: Final = tuple(
            (meta_key, str(value))
            for meta_key, attr in (
                ("user_api_key_user_id", "user_id"),
                ("user_api_key_org_id", "org_id"),
                ("user_api_key_alias", "key_alias"),
                ("user_api_key_end_user_id", "end_user_id"),
            )
            if (value := get(attr))
        )
        request_meta: Final = flatten_metadata(request_metadata) if request_metadata is not None else ()
        metadata: Final = MappingProxyType(dict((*request_meta, *auth_meta)))
        identity: Final = cls(
            team_id=as_str(get("team_id")),
            team_alias=as_str(get("team_alias")),
            team_metadata=_team_metadata_dict(get("team_metadata")),
            key_hash=as_str(get("api_key")),
            end_user=as_str(get("end_user_id")),
            # ``provider_model`` is unknown at the auth boundary — routing hasn't
            # picked a deployment yet — so it's only populated from the payload.
            metadata=metadata,
        )
        return _exported_identity(identity)


def _exported_identity(identity: RequestIdentity) -> RequestIdentity:
    if litellm.redact_user_api_key_info is not True:
        return identity
    return replace(
        identity,
        team_id=None,
        team_alias=None,
        team_metadata=None,
        key_hash=None,
        end_user=None,
        metadata=MappingProxyType(
            {key: value for key, value in identity.metadata.items() if not _is_key_identity_metadata(key)}
        ),
    )


def _is_key_identity_metadata(key: str) -> bool:
    return key.startswith(_KEY_IDENTITY_PREFIX) or key in _LEGACY_TEAM_METADATA_KEYS


@dataclass(frozen=True)
class RequestContext:
    """The fully-resolved view of a closed request, parsed once from the payload.

    ``request_model`` is the user-facing requested model (or the group an auto
    router picked for it) and ``provider_model``
    (on :attr:`identity`) is the model litellm dispatched to the provider; the two
    differ on the proxy (group vs. deployment) and coincide on the SDK path.
    """

    request_model: str
    response_model: str | None
    model_group: str | None
    model_id: str | None
    api_base: str | None
    identity: RequestIdentity

    @property
    def provider_model(self) -> str | None:
        """The dispatched-model name, carried on the identity for Baggage."""
        return self.identity.provider_model

    @classmethod
    def from_standard_logging_payload(
        cls,
        payload: StandardLoggingPayload,
        named_user_id: str | None = None,
    ) -> RequestContext:
        raw_meta: Final = cast(Mapping[str, object], payload.get("metadata") or {})
        hidden: Final = cast(Mapping[str, object], payload.get("hidden_params") or {})
        raw_response: Final = payload.get("response")
        response: Final = cast(Mapping[str, object], raw_response if isinstance(raw_response, dict) else {})
        model_group: Final = as_str(payload.get("model_group")) or as_str(raw_meta.get("model_group"))
        decision: Final = raw_meta.get("routing_decision")
        return cls(
            # The user asked for the group, or an auto router picked one for it (the
            # proxy restamps the response model to the requested name, so that gets
            # the pick too); fall back to the call model on the SDK path, which has no
            # group. Empty string (never None) so the span name builder and the mapper
            # see a plain string.
            request_model=routed_model_name(model_group, model_group, decision) or as_str(payload.get("model")) or "",
            response_model=routed_model_name(as_str(response.get("model")), model_group, decision),
            model_group=model_group,
            model_id=as_str(payload.get("model_id")) or _model_info_id(raw_meta.get("model_info")),
            api_base=as_str(payload.get("api_base")) or as_str(hidden.get("api_base")),
            identity=RequestIdentity.from_payload(payload, named_user_id=named_user_id),
        )


# --- live-callback kwargs parsing ------------------------------------------- #
#
# The model and helpers below parse the *live* callback ``kwargs`` god object (and
# the raw pre/post-call ``data`` dicts) — the untyped request state that reaches a
# ``CustomLogger`` before, or instead of, a ``StandardLoggingPayload``. They live
# here, with the payload/auth parsers, so every read out of a request's raw dicts
# is in one place rather than scattered across the ``CustomLogger``.


@dataclass(frozen=True)
class LLMCallEvent:
    """The typed view of the live callback ``kwargs`` (``model_call_details``).

    litellm hands every callback an untyped ``kwargs`` god object. The fields the
    OTel logger needs out of it are parsed **once**, here, so the ``CustomLogger``
    reads typed attributes instead of digging into the dict at each boundary.
    """

    # The ``litellm_call_id`` correlating ``pre_call`` with the close callback.
    # Present in ``model_call_details`` at ``pre_call`` and in both the kwargs and
    # the ``standard_logging_object`` at success/failure, so it's a stable key for
    # the open-call carrier — no back-reference to the logging object required (the
    # object isn't reachable from the callback kwargs at ``pre_call`` time).
    call_id: str | None
    # The ``StandardLoggingPayload`` carried on a success/failure callback; ``None``
    # at ``pre_call``, or when the call closed before any payload materialized (so
    # there is nothing to stamp on the span).
    payload: StandardLoggingPayload | None
    # The ``standard_callback_dynamic_params`` routing the call to a per-tenant
    # tracer (its own exporter/endpoint), or ``None`` when the call isn't scoped.
    dynamic_params: Mapping[str, object] | None
    # The key/team config the proxy resolved at auth (``user_api_key_auth_metadata``),
    # routing the call to that tenant's telemetry project. Server-set and so
    # trusted, unlike ``dynamic_params``, which carries client-supplied metadata.
    auth_metadata: Mapping[str, str] | None
    # True for synthetic proxy-gate logs (auth / rate-limit rejections): they fire
    # the ``pre_call`` hook but never made an upstream call, so they get no span.
    is_no_upstream_call: bool
    # True once the request handed off to a provider (``pre_call`` stamped
    # ``api_call_start_time``). The affirmative signal that an LLM call was
    # actually attempted — router pre-call rejections, SDK failures before the
    # provider handoff, and standalone guardrail runs all lack it.
    upstream_started: bool
    # When the request handed off to the provider, in epoch seconds. A close with no
    # carrier (a destination logger never sees ``pre_call``) starts its span here,
    # not at the logging object's creation, which predates routing and the cache.
    upstream_start_seconds: float | None
    # The litellm feature that made this call on the caller's behalf (an
    # ``InternalCallOrigin`` such as ``autorouter_classifier``), ``None`` for the
    # caller's own provider attempt.
    purpose: str | None
    # True for a response served from the litellm response cache. A cache hit
    # never hands off to a provider, so ``upstream_started`` stays False even
    # though the call completed and is worth a span.
    cache_hit: bool
    operation: GenAIOperation
    # A best-effort ``"{operation} {model}"`` name known at ``pre_call`` time. The
    # span is renamed from the typed payload at close (``finish_span``); this only
    # needs to be reasonable for a span that never gets closed (a leak).
    provisional_span_name: str
    time_to_first_chunk_seconds: float | None
    completion_start_seconds: float | None
    trace: TraceControls
    session_id: str | None
    caller_user_id: str | None = None

    @property
    def reached_a_provider(self) -> bool:
        """Whether the call was handed to a provider or answered from the response cache."""
        return not self.is_no_upstream_call and self.payload is not None and (self.upstream_started or self.cache_hit)

    @classmethod
    def from_dict(cls, kwargs: Mapping[str, object], *, langfuse_defaults: bool = False) -> LLMCallEvent:
        raw_payload: Final = kwargs.get("standard_logging_object")
        payload: Final = cast("StandardLoggingPayload", raw_payload) if raw_payload else None
        operation: Final = resolve_operation(as_str(kwargs.get("call_type")), kwargs.get(PASSTHROUGH_OPERATION_KEY))
        model: Final = as_str(kwargs.get("model")) or ""
        trace: Final = caller_trace_controls(kwargs, langfuse_defaults="completed" if langfuse_defaults else None)
        return cls(
            call_id=_call_id(payload, kwargs),
            payload=payload,
            dynamic_params=core_helpers.as_str_mapping(kwargs.get("standard_callback_dynamic_params")),
            auth_metadata=auth_metadata(payload, kwargs),
            is_no_upstream_call=bool(kwargs.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL)),
            upstream_started=kwargs.get("api_call_start_time") is not None,
            upstream_start_seconds=_epoch_seconds(kwargs.get("api_call_start_time")),
            purpose=internal_call_origin(payload, kwargs),
            cache_hit=bool(payload.get("cache_hit")) if payload else False,  # pyright: ignore[reportUnknownMemberType]  # TypedDict .get on a str key is partially unknown
            operation=operation,
            provisional_span_name=f"{operation.value} {model}".strip(),
            time_to_first_chunk_seconds=time_to_first_chunk_seconds(kwargs),
            completion_start_seconds=_completion_start_seconds(kwargs),
            trace=trace,
            session_id=caller_session_id(kwargs, trace),
            caller_user_id=caller_user_id_in_call(kwargs),
        )


def _as_mapping(value: object) -> Mapping[str, object]:
    return (
        cast(Mapping[str, object], value)  # cast-ok: isinstance cannot type the mapping's items
        if isinstance(value, Mapping)
        else _NO_METADATA
    )


def caller_user_id_in_call(kwargs: Mapping[str, object]) -> str | None:
    params: Final = _as_mapping(kwargs.get("litellm_params"))
    return caller_user_id(params.get("metadata"), params.get("litellm_metadata"))


def usable_user_id(value: object) -> str | None:
    """``value`` as a ``user.id``, or ``None`` when it could not name a user."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text: Final = str(value).strip()
    return text if 0 < len(text) <= _MAX_USER_ID_LENGTH and text.isprintable() else None


def _user_id_field(metadata: Mapping[str, object], field_name: str) -> str | None:
    named: Final = usable_user_id(metadata.get(field_name))
    if named is not None or field_name != "user.id":
        return named
    return usable_user_id(_as_mapping(metadata.get("user")).get("id"))


def _named_user_ids(scopes: tuple[Mapping[str, object], ...]) -> Iterator[str]:
    for field_name in _USER_ID_METADATA_FIELDS:
        for scope in scopes:
            named = _user_id_field(scope, field_name)
            if named is not None:
                yield named


def _caller_scopes(metadata: Mapping[str, object]) -> tuple[Mapping[str, object], Mapping[str, object]]:
    return (_as_mapping(metadata.get(REQUESTER_METADATA_KEY)), metadata)


def caller_user_id(*sources: object) -> str | None:
    """The id a caller named in its metadata, by key lookup so the cost never grows with the metadata's size."""
    scopes: Final = tuple(chain.from_iterable(_caller_scopes(_as_mapping(source)) for source in sources))
    return next(_named_user_ids(scopes), None)


def request_user_id(end_user_id: object, body: Mapping[str, object], inbound_user_id: str | None = None) -> str | None:
    """A request's ``user.id`` at the auth boundary, which reads the metadata as the caller sent it, JSON-encoded on a
    multipart or ``extra_body`` request. ``inbound_user_id`` is the id in the request's W3C Baggage."""
    metadata_sources: Final = tuple(
        safe_json_loads(value) if isinstance(value, str) else value
        for value in (body.get("metadata"), body.get("litellm_metadata"))
    )
    return caller_user_id(*metadata_sources) or inbound_user_id or usable_user_id(end_user_id)


def _epoch_seconds(value: object) -> float | None:
    return to_seconds(value) if isinstance(value, (datetime, float, int, str)) and not isinstance(value, bool) else None


def internal_call_origin(payload: StandardLoggingPayload | None, kwargs: Mapping[str, object]) -> str | None:
    """The ``InternalCallOrigin`` a litellm-made sub-call carries in its request metadata, else ``None``."""
    return next(
        (
            origin
            for metadata in _metadata_dicts(payload, kwargs)
            if (origin := as_str(metadata.get(INTERNAL_CALL_ORIGIN_METADATA_KEY))) in _INTERNAL_CALL_ORIGINS
        ),
        None,
    )


def caller_session_id(kwargs: Mapping[str, object], trace: TraceControls) -> str | None:
    """The conversation id the caller sent (``litellm_session_id``, else the
    ``session_id`` trace control); ``None`` when the request carried none.

    ``get_litellm_params`` back-fills ``litellm_session_id`` from ``metadata.trace_id``
    (which the proxy stamps with the OTel trace id) and ``missing_session_id: generate``
    mints one into the body; neither is a caller conversation, so both are ignored,
    while a ``langfuse_session_id`` header still counts under the generate policy.
    ``StandardLoggingPayload.session_id`` is never read: the payload drops the
    generated marker, so a replayed minted id would pass for a caller's."""
    params: Final[Mapping[str, object]] = as_str_mapping(kwargs.get("litellm_params")) or MappingProxyType({})
    bodies: Final = tuple(
        metadata
        for key in ("metadata", "litellm_metadata")
        if (metadata := as_str_mapping(params.get(key))) is not None
    )
    from_body: Final = tuple(session for body in bodies if (session := as_str(body.get("session_id"))))
    marked: Final = tuple(body for body in bodies if body.get(SESSION_ID_GENERATED_METADATA_KEY))
    minted: Final = frozenset(session for body in marked if (session := as_str(body.get("session_id"))))
    if marked:
        return next((session for session in (trace.session_id, *from_body) if session and session not in minted), None)
    explicit: Final = as_str(params.get("litellm_session_id"))
    echoes_trace_id: Final = explicit is not None and any(as_str(body.get("trace_id")) == explicit for body in bodies)
    return (None if echoes_trace_id else explicit) or trace.session_id or None


def _completion_start_seconds(kwargs: Mapping[str, object]) -> float | None:
    """The request's first chunk, or the first one a provider streamed when a cached round answered before the
    provider call the span starts at."""
    first_chunk: Final = _epoch_seconds(kwargs.get("completion_start_time"))
    provider_call_start: Final = _epoch_seconds(kwargs.get("api_call_start_time"))
    if first_chunk is None or provider_call_start is None:
        return first_chunk
    first_chunk_came_from_cache: Final = kwargs.get("first_token_api_call_start_time", ...) is None
    if first_chunk_came_from_cache and first_chunk < provider_call_start:
        return _epoch_seconds(core_helpers.completion_start_time_of_last_provider_call(kwargs))
    return first_chunk


def time_to_first_chunk_seconds(kwargs: Mapping[str, object]) -> float | None:
    """Seconds from the upstream request being issued (``api_call_start_time``)
    to the first streamed chunk (``completion_start_time``); ``None`` for
    non-streaming calls, where ``completion_start_time`` is backfilled with the
    end time and would not measure first-chunk latency."""
    optional_params: Final = cast(Mapping[str, object], kwargs.get("optional_params") or {})
    if not optional_params.get("stream"):
        return None
    api_call_start: Final = _epoch_seconds(core_helpers.api_call_start_time_of_first_token(kwargs))
    completion_start: Final = _epoch_seconds(kwargs.get("completion_start_time"))
    if api_call_start is None or completion_start is None:
        return None
    return completion_start - api_call_start


def auth_metadata(payload: StandardLoggingPayload | None, kwargs: Mapping[str, object]) -> Mapping[str, str] | None:
    """The key/team config the proxy resolved at auth, or ``None`` off the proxy.

    Read from the payload once the call closes and from ``litellm_params`` at
    ``pre_call``, where no payload exists yet — the LLM-call span is *created* at
    ``pre_call``, so the tracer (and therefore the destination) must be
    resolvable there. Values arrive untyped, so non-string entries are dropped
    rather than passed on to header builders.
    """
    return next(
        (
            typed
            for metadata in _metadata_dicts(payload, kwargs)
            if (typed := _string_entries(metadata.get("user_api_key_auth_metadata")))
        ),
        None,
    )


def _string_entries(value: object) -> Mapping[str, str] | None:
    entries: Final = as_str_mapping(value)
    if entries is None:
        return None
    typed: Final = MappingProxyType({key: item for key, item in entries.items() if isinstance(item, str)})
    return typed or None


def _metadata_dicts(
    payload: StandardLoggingPayload | None, kwargs: Mapping[str, object]
) -> Iterator[Mapping[str, object]]:
    """Request metadata dicts, closed-call payload first then the live kwargs.

    ``litellm_metadata`` is the metadata field on the Anthropic-shaped routes;
    litellm copies it onto ``metadata``, but both are yielded so a route that
    populates only one is still covered.
    """
    payload_view: Final = as_str_mapping(payload)
    if payload_view is not None:
        payload_metadata: Final = as_str_mapping(payload_view.get("metadata"))
        if payload_metadata is not None:
            yield payload_metadata
    params: Final = as_str_mapping(kwargs.get("litellm_params"))
    if params is None:
        return
    yield from (
        metadata
        for key in ("metadata", "litellm_metadata")
        if (metadata := as_str_mapping(params.get(key))) is not None
    )


def _call_id(payload: StandardLoggingPayload | None, kwargs: Mapping[str, object]) -> str | None:
    """The call id from the payload (when closed) or the bare kwargs (at pre_call)."""
    if payload is not None:
        call_id: Final = as_str(payload.get("litellm_call_id")) or as_str(payload.get("id"))
        if call_id:
            return call_id
    return as_str(kwargs.get("litellm_call_id"))


def model_from_request_data(data: object) -> str | None:
    """The user-facing ``model`` from a pre-call ``data`` dict (``None`` if absent).

    Read at the auth boundary to label early Baggage before routing has resolved
    a deployment; ``data`` is duck-typed since it arrives untyped from the proxy.
    """
    if isinstance(data, Mapping):
        return as_str(data.get("model"))
    return None


def metadata_from_request_data(data: object) -> Mapping[str, object] | None:
    """The caller's ``requester_metadata`` snapshot from a pre-call ``data`` dict, keyed under its wrapper.

    The proxy stores it under ``metadata`` or ``litellm_metadata`` depending on the route;
    the proxy-owned siblings (``user_api_key_*``, ``requester_ip_address``) are not read.
    """
    top: Final = as_str_mapping(data)
    if top is None:
        return None
    snapshots: Final = tuple(
        snapshot
        for name in ("metadata", "litellm_metadata")
        if (nested := as_str_mapping(top.get(name))) is not None
        and (snapshot := as_str_mapping(nested.get(REQUESTER_METADATA_KEY))) is not None
    )
    return MappingProxyType({REQUESTER_METADATA_KEY: snapshots[0]}) if snapshots else None


def flatten_metadata(raw: Mapping[str, object]) -> Iterator[tuple[str, str]]:
    """Scalar leaves of a nested metadata mapping, keyed by their dotted path."""
    stack: Final = list(tuple(raw.items())[::-1])
    while stack:
        key, value = stack.pop()
        if (nested := as_str_mapping(value)) is not None:
            stack.extend(tuple((f"{key}.{sub_key}", sub_value) for sub_key, sub_value in nested.items())[::-1])
        elif isinstance(value, (str, bool, int, float)):
            yield key, str(value)


def resolve_provider_model(payload: StandardLoggingPayload) -> str | None:
    """The model litellm dispatched to the provider, from the payload.

    Prefers the explicit ``hidden_params.litellm_model_name`` (set on call paths
    that know it, e.g. files), then the top-level ``model`` — which
    ``reconstruct_model_name`` has already resolved to the deployment's
    provider-prefixed name. Returns ``None`` only when neither is present.
    """
    raw_meta: Final = cast(Mapping[str, object], payload.get("metadata") or {})
    hidden: Final = cast(Mapping[str, object], payload.get("hidden_params") or {})
    return (
        # ``deployment`` survives only on paths that don't strip it from metadata;
        # harmless (and most precise) to prefer it when present.
        as_str(raw_meta.get("deployment")) or as_str(hidden.get("litellm_model_name")) or as_str(payload.get("model"))
    )


def _model_info_id(model_info: object) -> str | None:
    """The deployment id from a ``metadata.model_info`` sub-dict, if present."""
    if isinstance(model_info, Mapping):
        return as_str(model_info.get("id"))
    return None


def exported_request_metadata(metadata: Mapping[str, object]) -> Mapping[str, str]:
    """The non-empty string ``IDENTITY_METADATA_FIELDS`` of ``metadata``."""
    return MappingProxyType(
        {field: value for field in IDENTITY_METADATA_FIELDS if isinstance(value := metadata.get(field), str) and value}
    )


def _team_metadata_dict(value: object) -> Mapping[str, object] | None:
    """The team's free-form metadata as a raw mapping, or ``None`` when missing
    or empty.

    Carried raw on the identity and filtered to an operator allowlist only at
    Baggage-promotion time (see ``baggage.promoted_baggage``), so an empty case
    is dropped rather than carrying a useless ``{}``.
    """
    if isinstance(value, Mapping) and value:
        return dict(value)
    return None
