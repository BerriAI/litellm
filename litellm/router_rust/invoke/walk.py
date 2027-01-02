"""
The request metadata the Python router stamps as it walks retries and fallbacks, kept for a
``RustCore`` call. router-core decides the walk and reports it (each attempt's ``scope``,
``max_retries`` and ``model_group_size``, and the ``fallback`` and ``retry_logged`` events); this
module only holds what each level's metadata dict holds in the Python router and lays it over the
attempt's kwargs.

In the Python router one metadata dict serves a level's retries, and every fallback hop copies
its parent's (``run_async_fallback``'s ``_hop_metadata``), so a hop's breadcrumbs never reach
its parent. Each scope here is one such dict. The root level's dict is the caller's own (a proxy
reads a failed request's walk off it), so a fresh call's root writes reach that dict as well.
"""

import contextlib
import weakref
from collections.abc import Callable, Coroutine, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Final, NamedTuple, TypeAlias

import httpx

from litellm.exceptions import Timeout, is_stream_ttft_expiry, logged_class_name
from litellm.litellm_core_utils.core_helpers import as_str_mapping, exception_chain
from litellm.router_rust.invoke.streaming import StreamAttempt, provider_error

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from litellm.router_api import RoutingContext
    from litellm.router_utils.fallback_event_handlers import AttemptedFallbackTargets
    from litellm.rust_bridge._rust import AttemptShape

# `RETRY_BREADCRUMB_LIMIT`: how many failures `previous_models` keeps.
RETRY_BREADCRUMB_LIMIT: Final = 4

# The keys the walk stamps on each attempt's metadata.
_WALK_KEYS: Final = (
    "original_model_group",
    "attempted_fallbacks",
    "attempted_retries",
    "max_retries",
    "model_group_size",
    "previous_models",
    "request_retry_count",
)
# What a breadcrumb reads from the last attempt a scope made.
_SERVED_KEYS: Final = ("model_info", "deployment")
# The walk state `run_async_fallback` hands every hop as kwargs.
_HOP_KWARGS: Final = ("fallback_depth", "max_fallbacks", "attempted_targets", "include_fallback_errors")
_RETRY_RECORD_KEYS: Final = (
    "previous_models",
    "request_retry_count",
    "failed_fallback_attempts",
    "client_seen_attempt",
)


def _reentrant_hop_stamps(request: Mapping[str, object], field: str) -> Mapping[str, object]:
    """A hop ``run_async_fallback`` re-entered with its own ``attempted_targets`` keeps the fallback
    stamps it carries in place of the root level's (``async_function_with_fallbacks`` skips them)."""
    from litellm.router_utils.fallback_event_handlers import AttemptedFallbackTargets

    if not isinstance(request.get("attempted_targets"), AttemptedFallbackTargets):
        return {}
    bucket: Final = as_str_mapping(request.get(field)) or {}
    return {key: bucket[key] for key in ("attempted_fallbacks", "original_model_group") if key in bucket}


class _Scope:
    __slots__ = ("kwargs", "metadata")

    def __init__(
        self,
        metadata: dict[str, object],  # mutable-ok: the level's metadata, stamped as the walk runs
        kwargs: Mapping[str, object],
    ) -> None:
        self.metadata: Final = metadata
        self.kwargs: Final = kwargs


class _Crumb(NamedTuple):
    error: weakref.ref[BaseException]
    record: Mapping[str, object]


def _timeout_cause_type(error: BaseException) -> str | None:
    chain: Final = exception_chain(error)
    if any(isinstance(cause, httpx.ReadTimeout) for cause in chain):
        return httpx.ReadTimeout.__name__
    timeout_cause: Final = next((cause for cause in chain if isinstance(cause, httpx.TimeoutException)), None)
    return type(timeout_cause).__name__ if timeout_cause is not None else None


def _breadcrumb(
    metadata: Mapping[str, object], model: str, error: BaseException, params_base_model: Callable[[str], str | None]
) -> dict[str, object]:  # mutable-ok: a fresh RetryAttemptRecord
    """``_core_log_retry``'s record of the failure."""
    from litellm.litellm_core_utils.get_litellm_params import get_base_model_from_litellm_call_metadata

    model_info: Final = as_str_mapping(metadata.get("model_info")) or {}
    deployment_id: Final = model_info.get("id")
    known_id: Final = deployment_id if isinstance(deployment_id, str) else None
    base_model: Final = get_base_model_from_litellm_call_metadata(metadata=metadata) or (
        params_base_model(known_id) if known_id is not None else None
    )
    deployment: Final = metadata.get("deployment")
    attempted: Final = metadata.get("attempted_retries")
    provider_failure: Final = provider_error(error)
    return {
        "model_group": model,
        "deployment_id": known_id,
        "model": deployment if isinstance(deployment, str) else None,
        "base_model": base_model,
        "exception_type": logged_class_name(provider_failure),
        **(
            {
                "exception_cause_type": _timeout_cause_type(provider_failure),
                "stream_ttft_expired": is_stream_ttft_expiry(provider_failure),
                "llm_provider": provider_failure.llm_provider or None,
                "openai_compatible_backend": _sent_to_an_openai_compatible_backend(provider_failure),
            }
            if isinstance(provider_failure, Timeout)
            else {}
        ),
        "exception_string": str(error),
        "attempted_retries": attempted if type(attempted) is int else None,
    }


def _sent_to_an_openai_compatible_backend(timeout: Timeout) -> bool | None:
    marked: Final[object] = getattr(timeout, "openai_compatible_backend", None)
    return marked if isinstance(marked, bool) else None


def _kept_breadcrumbs(earlier: object) -> tuple[object, ...]:
    """The breadcrumbs a new one joins: the latest ``RETRY_BREADCRUMB_LIMIT - 1``."""
    if not isinstance(earlier, list | tuple):
        return ()
    stamped: Final[tuple[object, ...]] = tuple(earlier)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # the breadcrumbs as stamped
    return stamped[-(RETRY_BREADCRUMB_LIMIT - 1) :]


def log_retry_into(
    kwargs: dict[str, object],  # mutable-ok: the request kwargs whose metadata the record joins
    error: Exception,
    params_base_model: Callable[[str], str | None],
) -> dict[str, object]:  # mutable-ok: the same kwargs, as ``_core_log_retry`` returns them
    """
    ``_core_log_retry`` (``RoutingContext.log_retry``): the failure joins the request metadata's
    ``previous_models`` and counts toward ``request_retry_count``, with a ``litellm.routing.retry``
    phase event when a pre-routing strategy picked the group.
    """
    from litellm.integrations.otel.runtime import phase_event

    field: Final = "litellm_metadata" if "litellm_metadata" in kwargs else "metadata"
    metadata: Final = kwargs[field]
    view: Final = as_str_mapping(metadata)
    if view is None:
        # Python reads it with ``.get``.
        raise AttributeError(f"{type(metadata).__name__!r} object has no attribute 'get'")
    model_group: Final = kwargs.get("model")
    record: Final = _breadcrumb(view, "", error, params_base_model)
    record["model_group"] = model_group if isinstance(model_group, str) else None
    deployment_id: Final = record["deployment_id"]
    breadcrumbs: Final = (*_kept_breadcrumbs(view.get("previous_models")), record)
    earlier: Final = view.get("request_retry_count")
    request_retry_count: Final = (earlier if type(earlier) is int and 0 <= earlier else 0) + 1
    decision: Final = view.get("routing_decision")
    router_name: Final = (as_str_mapping(decision) or {}).get("router_model_name")
    if isinstance(router_name, str):
        phase_event(
            "litellm.routing.retry",
            {
                "litellm.routing.router_model_name": router_name,
                "litellm.retry.count": request_retry_count,
                "error.type": logged_class_name(error),
                **({"litellm.deployment.model_group": model_group} if isinstance(model_group, str) else {}),
                **({"litellm.deployment.id": deployment_id} if isinstance(deployment_id, str) else {}),
            },
        )
    metadata["previous_models"] = breadcrumbs  # pyright: ignore[reportIndexIssue]  # the logging object already holds this dict
    metadata["request_retry_count"] = request_retry_count  # pyright: ignore[reportIndexIssue]  # same dict, read by the cap
    return kwargs


class WalkMetadata:
    """The metadata each level of one call's walk holds, by scope."""

    __slots__ = (
        "_attempted",
        "_crumbs",
        "_failed_hops",
        "_field",
        "_live",
        "_params_base_model",
        "_request",
        "_scopes",
    )

    def __init__(
        self,
        request: Mapping[str, object],
        field: str,
        params_base_model: Callable[[str], str | None],
        *,
        live: bool = False,
    ) -> None:
        model: Final = request.get("model")
        root: Final[dict[str, object]] = {"attempted_fallbacks": 0}  # mutable-ok: the root level's metadata
        if model is not None:
            root["original_model_group"] = model
        root.update(_reentrant_hop_stamps(request, field))
        self._request: Final = request
        self._field: Final = field
        self._params_base_model: Final = params_base_model
        self._scopes: Final[dict[int, _Scope]] = {0: _Scope(root, {})}  # mutable-ok: filled as the walk hops
        self._attempted: AttemptedFallbackTargets | None = None
        self._crumbs: Final[dict[int, _Crumb]] = {}  # mutable-ok: filled as attempts fail
        self._failed_hops: tuple[Mapping[str, object], ...] = ()
        # A call whose retry and fallback wrappers stamp the request itself; a stream's recovery
        # re-enters below them.
        self._live: Final = live
        if live:
            self._stamp_fallback_entry()

    def _stamp_fallback_entry(self) -> None:
        """The head of ``async_function_with_fallbacks``, in the request's own buckets. ``run_async_fallback``'s
        hops carry their ``attempted_targets`` and never reach it."""
        from litellm.router_utils.fallback_event_handlers import AttemptedFallbackTargets

        request: Final = self._request
        if isinstance(request.get("attempted_targets"), AttemptedFallbackTargets):
            return
        sibling: Final = request.get("metadata" if self._field == "litellm_metadata" else "litellm_metadata")
        if isinstance(sibling, dict):
            for key in ("attempted_fallbacks", "original_model_group", *_RETRY_RECORD_KEYS):
                sibling.pop(key, None)  # pyright: ignore[reportUnknownMemberType]  # the caller's metadata dict
        bucket: Final = request.get(self._field)
        if not isinstance(bucket, dict):
            return
        for key in _RETRY_RECORD_KEYS:
            bucket.pop(key, None)  # pyright: ignore[reportUnknownMemberType]  # see above
        bucket["attempted_fallbacks"] = 0
        model: Final = request.get("model")
        if model is not None:
            bucket["original_model_group"] = model

    def _retry_bucket(self, scope: _Scope) -> dict[str, object] | None:  # mutable-ok: the request's own dict
        """``_metadata`` of ``async_function_with_retries`` when it is a dict of the request's: the
        root level's, or a hop's when the bucket is not the one ``run_async_fallback`` copies."""
        if not self._live:
            return None
        name: Final = "litellm_metadata" if "litellm_metadata" in self._request else "metadata"
        if scope is not self._scopes[0] and name == self._field:
            return None
        bucket: Final = self._request.get(name)
        # `... or {}`: an empty bucket leaves the stamps on a dict of their own.
        return bucket if isinstance(bucket, dict) and bucket else None  # pyright: ignore[reportUnknownVariableType]  # the request's untyped metadata dict

    def _write_through(self, scope: _Scope, values: Mapping[str, object]) -> None:
        bucket: Final = self._retry_bucket(scope)
        if bucket is not None:
            bucket.update(values)

    def retries_opened(self, event: Mapping[str, object]) -> None:
        """The head of ``async_function_with_retries``: the group's size and the retry tracking, before any pick."""
        scope: Final = self._scope(event.get("scope"))
        stamped: Final = {"attempted_retries": 0, "max_retries": event.get("max_retries")}
        scope.metadata.update(stamped)
        self._write_through(scope, stamped)
        bucket: Final = self._retry_bucket(scope)
        if bucket is not None and isinstance(bucket.get("model_group"), str):
            bucket["model_group_size"] = event.get("model_group_size")

    def retry_budget(self, event: Mapping[str, object]) -> None:
        """``_metadata["max_retries"] = num_retries``, once a level's first failure settled its overrides."""
        scope: Final = self._scope(event.get("scope"))
        stamped: Final = {"max_retries": event.get("max_retries")}
        scope.metadata.update(stamped)
        self._write_through(scope, stamped)

    def _scope(self, value: object) -> _Scope:
        found: Final = self._scopes.get(value) if isinstance(value, int) else None
        return found if found is not None else self._scopes[0]

    def targets(self) -> "AttemptedFallbackTargets":
        """The walk's ``attempted_targets``: the targets tried and the ones skipped, and why."""
        from litellm.router_utils.fallback_event_handlers import AttemptedFallbackTargets

        if self._attempted is None:
            self._attempted = AttemptedFallbackTargets()
        return self._attempted

    def hop(self, event: Mapping[str, object]) -> None:
        """A ``fallback`` event: the new level copies its parent's metadata and kwargs."""
        parent: Final = self._scope(event.get("parent"))
        attempted: Final = self.targets()
        for key in (event.get("from"), event.get("to")):
            if isinstance(key, str):
                attempted.record(key)
        metadata: Final = dict(parent.metadata)
        original: Final = metadata.pop("original_model_group", self._request.get("model"))
        metadata.pop("model_group", None)
        metadata.pop("attempted_fallbacks", None)
        metadata["original_model_group"] = original
        # A dict target's non-string `model` is what `kwargs["model"]` holds on the hop.
        metadata["model_group"] = event["unroutable"] if "unroutable" in event else event.get("to")
        metadata["attempted_fallbacks"] = event.get("depth")
        kwargs: Final = {
            **parent.kwargs,
            "fallback_depth": event.get("depth"),
            "max_fallbacks": event.get("max_fallbacks"),
            "attempted_targets": attempted,
        }
        if self._request.get("include_fallback_errors") is True:
            kwargs["include_fallback_errors"] = True
        scope: Final = event.get("scope")
        if isinstance(scope, int):
            self._scopes[scope] = _Scope(metadata, kwargs)

    def hop_kwargs(self, event: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: a fresh dict for the loggers
        """The kwargs the level held after a hop (``kwargs["model"] = target``), as the
        fallback loggers see them: the request's own metadata (the proxy's ``user_api_key_*``
        labels) with the level's walk stamps laid over it, as ``run_async_fallback``'s
        ``_hop_metadata`` copies it."""
        scope: Final = self._scope(event.get("scope"))
        model: Final = scope.metadata.get("model_group", event.get("to"))
        request_bucket: Final = as_str_mapping(self._request.get(self._field)) or {}
        return {
            **self._request,
            **scope.kwargs,
            "model": model,
            self._field: {**request_bucket, **scope.metadata},
        }

    def log_retry(self, event: Mapping[str, object], error: BaseException | None) -> None:
        """A ``retry_logged`` event: the failure joins the scope's ``previous_models``."""
        scope: Final = self._scope(event.get("scope"))
        metadata: Final = scope.metadata
        attempted: Final = event.get("attempted_retries")
        if isinstance(attempted, int):
            metadata["attempted_retries"] = attempted
            self._write_through(scope, {"attempted_retries": attempted})
        if error is None:
            return
        record: Final = _breadcrumb(metadata, str(event.get("model")), error, self._params_base_model)
        self._remember(error, record)
        earlier: Final = metadata.get("previous_models")
        kept: Final = _kept_breadcrumbs(earlier)
        count: Final = metadata.get("request_retry_count")
        metadata["previous_models"] = (*kept, record)
        metadata["request_retry_count"] = (count if type(count) is int and count >= 0 else 0) + 1
        self._write_through(
            scope,
            {"previous_models": metadata["previous_models"], "request_retry_count": metadata["request_retry_count"]},
        )

    def _remember(self, error: BaseException, record: Mapping[str, object]) -> None:
        """``record`` is ``error``'s breadcrumb. Held weakly, since an error holds its request through
        its traceback; a builtin error takes no weak reference and is not remembered."""
        with contextlib.suppress(TypeError):
            self._crumbs[id(error)] = _Crumb(weakref.ref(error), record)

    def _record_of(self, error: BaseException) -> Mapping[str, object] | None:
        """The breadcrumb recorded for ``error`` itself, not for a freed error whose id it reuses."""
        crumb: Final = self._crumbs.get(id(error))
        return crumb.record if crumb is not None and crumb.error() is error else None

    def _logged_bucket(self) -> dict[str, object] | None:  # mutable-ok: the logging object's own dict
        """The metadata the request's logging object holds, which each SDK call replaces."""
        litellm_params: Final = getattr(self._request.get("litellm_logging_obj"), "litellm_params", None)
        logged: Final = litellm_params.get(self._field) if isinstance(litellm_params, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Logging.litellm_params is untyped
        return logged if isinstance(logged, dict) else None  # pyright: ignore[reportUnknownVariableType]  # same untyped dict

    def log_failed_hop(self, event: Mapping[str, object], error: BaseException | None) -> None:
        """A ``fallback_done`` event for a hop that failed: the hop's last attempt joins the walk's
        failed hops. No SDK call follows that attempt, so the ``previous_models`` the logging object
        holds never has it, and it is kept apart so it takes none of the ``RETRY_BREADCRUMB_LIMIT`` slots."""
        if error is None:
            return
        metadata: Final = self._scope(event.get("scope")).metadata
        recorded: Final = self._record_of(error)
        record: Final = (
            _breadcrumb(metadata, str(metadata.get("model_group")), error, self._params_base_model)
            if recorded is None
            else recorded
        )
        if any(hop is record for hop in self._failed_hops):
            return
        self._remember(error, record)
        self._failed_hops = (*self._failed_hops, record)

    def log_client_seen(self, error: BaseException) -> None:
        """The request failed with ``error``: the logging object's metadata gets every failed hop's
        last attempt (``failed_fallback_attempts``) and, when ``error`` is one a recorded attempt
        raised, that attempt (``client_seen_attempt``). An error no attempt raised, like a deadline
        that cut a call short, names none."""
        logged: Final = self._logged_bucket()
        if logged is None:
            return
        seen: Final = self._record_of(error)
        logged["failed_fallback_attempts"] = self._failed_hops
        if seen is None:
            _ = logged.pop("client_seen_attempt", None)
        else:
            logged["client_seen_attempt"] = seen

    def deployment_that_just_failed(self, step: Mapping[str, object]) -> str | None:
        """``_deployment_that_just_failed``: the deployment the metadata an attempt inherits names,
        before the attempt stamps its own; ``None`` when the walk's level has run none yet."""
        model_info: Final = as_str_mapping(self._scope(step.get("scope")).metadata.get("model_info"))
        model_id: Final = model_info.get("id") if model_info is not None else None
        return model_id if isinstance(model_id, str) else None

    def request_retry_count(self, step: Mapping[str, object]) -> object:
        """The level's ``request_retry_count``, as the retry loop has counted it so far."""
        return self._scope(step.get("scope")).metadata.get("request_retry_count")

    def previous_models(self, step: Mapping[str, object]) -> object:
        """The level's ``previous_models``, the failures the retry loop has recorded so far."""
        return self._scope(step.get("scope")).metadata.get("previous_models")

    def stamp(
        self, step: Mapping[str, object], kwargs: Mapping[str, object], shape: "AttemptShape"
    ) -> Mapping[str, object]:
        """The attempt's kwargs with its level's walk metadata and hop kwargs laid over them."""
        scope: Final = self._scope(step.get("scope"))
        metadata: Final = scope.metadata
        metadata["attempted_retries"] = step.get("retry")
        metadata["max_retries"] = step.get("max_retries")
        metadata["model_group_size"] = step.get("model_group_size")
        self._write_through(
            scope, {"attempted_retries": metadata["attempted_retries"], "max_retries": metadata["max_retries"]}
        )
        # `include_fallback_errors` is the walk's own flag: the fallback loggers see it, the provider never does.
        hop: Final = {
            key: scope.kwargs[key] for key in _HOP_KWARGS if key in scope.kwargs and key != "include_fallback_errors"
        }
        given: Final = kwargs.get(self._field)
        # The requested group's attempts stamp the caller's own dict in place, as
        # `_update_kwargs_with_deployment` stamps it: the proxy's post-call write-backs land in the dict
        # its spend row reads. A fallback hop stamps its own copy (`run_async_fallback`'s kwargs).
        served: Final = (
            given  # pyright: ignore[reportUnknownVariableType]  # the caller's metadata dict
            if isinstance(given, dict) and not shape.is_fallback
            else dict(as_str_mapping(given) or {})
        )
        served.update({key: metadata[key] for key in _WALK_KEYS if key in metadata})
        metadata.update({key: served.get(key) for key in _SERVED_KEYS})
        sent: Final = (
            {key: value for key, value in kwargs.items() if key != "mock_timeout"}
            if shape.drops_mock_timeout
            else kwargs
        )
        return {**sent, **hop, self._field: served}


async def _log_failed_fallbacks(ctx: "RoutingContext", detail: str, parent_otel_span: "Span | None") -> None:
    from litellm._logging import verbose_router_logger
    from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments_with_debug_info

    cooldown_info: Final = await async_get_cooldown_deployments_with_debug_info(
        ctx=ctx, parent_otel_span=parent_otel_span
    )
    verbose_router_logger.error(
        "litellm.router.py::async_function_with_fallbacks() - "
        "Error occurred while trying to do fallbacks - %s\n"
        "Debug Information:\nCooldown Deployments=%s",
        detail,
        cooldown_info,
    )


_Logging: TypeAlias = Coroutine[object, object, None]


def _log_hop(original: str, kwargs: Mapping[str, object], error: Exception, succeeded: bool) -> _Logging:
    from litellm.router_utils import fallback_event_handlers as handlers

    if succeeded:
        return handlers.log_success_fallback_event(  # pyright: ignore[reportUnknownMemberType]  # takes the kwargs as an untyped dict
            original_model_group=original, kwargs=dict(kwargs), original_exception=error
        )
    return handlers.log_failure_fallback_event(  # pyright: ignore[reportUnknownMemberType]  # see above
        original_model_group=original, kwargs=dict(kwargs), original_exception=error
    )


class FallbackOutcomes:
    """What ``run_async_fallback`` does when a hop returns: it logs the hop to the process's
    custom loggers and, under ``include_fallback_errors``, lists the level's errors (its own
    first, then each hop that failed) in the response's ``x-litellm-fallback-errors``."""

    __slots__ = ("_failed", "_header_errors", "_include", "_pending")

    def __init__(self, request: Mapping[str, object]) -> None:
        self._include: Final = request.get("include_fallback_errors", False) is True
        self._failed: Final[dict[object, list[object]]] = {}  # mutable-ok: each level's failed hops, in order
        self._header_errors: Final[list[list[object]]] = []  # mutable-ok: each successful hop's errors, innermost first
        self._pending: Final[list[_Logging | partial[_Logging]]] = []  # mutable-ok: logger calls not yet awaited

    def done(
        self,
        event: Mapping[str, object],
        level_error: BaseException | None,
        hop_error: BaseException | None,
        kwargs: Mapping[str, object],
    ) -> None:
        from litellm.litellm_core_utils.add_retry_fallback_headers import get_fallback_error_info

        if level_error is None or not isinstance(level_error, Exception):
            return
        parent: Final = event.get("parent")
        failed: Final = self._failed.setdefault(parent, [])
        original: Final = str(event.get("from"))
        if event.get("succeeded") is True:
            if self._include:
                self._header_errors.append([get_fallback_error_info(level_error), *failed])
            self._pending.append(partial(_log_hop, original, dict(kwargs), level_error))
            return
        if isinstance(hop_error, Exception):
            failed.append(get_fallback_error_info(hop_error))
        self._pending.append(_log_hop(original, kwargs, level_error, False))

    def failed_fallbacks(self, ctx: "RoutingContext", detail: str, parent_otel_span: "Span | None") -> None:
        """The ``except`` around the regular fallbacks of ``async_function_with_fallbacks_common_utils``:
        ``detail`` is the failure's text as it read then, the cooldowns are read when the pending calls run."""
        self._pending.append(_log_failed_fallbacks(ctx, detail, parent_otel_span))

    def take_pending(self) -> tuple[Coroutine[object, object, None], ...]:
        pending: Final = tuple(call(True) if isinstance(call, partial) else call for call in self._pending)
        self._pending.clear()
        return pending

    def hand_to_stream(self, served: "StreamAttempt | None") -> None:
        """A served stream that logs its own fallbacks takes the hops that led to it, to log each as
        the stream turns out when it ends."""
        if served is None or served.fallback_hops is None:
            return
        served.take_fallbacks(*(call for call in self._pending if isinstance(call, partial)))
        self._pending[:] = [call for call in self._pending if not isinstance(call, partial)]

    def add_headers(self, response: object, attempted_fallbacks: int) -> object:
        """``add_fallback_headers_to_response`` for each successful hop, innermost first."""
        from litellm.litellm_core_utils.add_retry_fallback_headers import add_fallback_headers_to_response

        headed: object = response  # rebind-ok: gains each level's errors
        for errors in self._header_errors:
            headed = add_fallback_headers_to_response(
                response=headed,
                attempted_fallbacks=attempted_fallbacks,
                fallback_errors=errors,  # pyright: ignore[reportArgumentType]  # FallbackErrorInfo dicts
            )
        return headed


async def await_all(pending: Sequence[Coroutine[object, object, None]]) -> None:
    for call in pending:
        await call


__all__ = ["RETRY_BREADCRUMB_LIMIT", "FallbackOutcomes", "WalkMetadata", "await_all"]
