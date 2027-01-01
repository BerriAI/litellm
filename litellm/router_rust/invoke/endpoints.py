"""
The Rust router core's endpoints: what each public router method does before, around and after
the routed call, as the Python router's endpoint methods do it.

An endpoint is either routed (the Rust core picks the deployment, retries and falls back, and the
host runs each attempt) or served directly (the Python router calls litellm's function without
routing: no model group, an id that names no deployment, a fan-out over every deployment). Every
call out goes through the host: ``host.invoke(op)``, where an op is a litellm function name or a
dotted path to one (``vector_stores.main.asearch``), looked up when it is called.
"""

import asyncio
import copy
import dataclasses
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from itertools import accumulate, chain, count, product, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._internal_context import service_target
from litellm._logging import verbose_router_logger
from litellm.constants import SILENT_MODEL_MIRROR_ALLOWED_CALL_TYPES, X_LITELLM_DISABLE_CALLBACKS
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    add_fallback_headers_to_response,
    add_retry_headers_to_response,
)
from litellm.litellm_core_utils.batch_utils import get_router_metadata_variable_name
from litellm.litellm_core_utils.clientside_credential_handler import (
    UPSTREAM_BOUND_PARAMS,
    aws_identity_fields_a_caller_key_pair_clears,
    blank_request_credentials_over_configured,
)
from litellm.litellm_core_utils.core_helpers import (
    drops_unsupported_params,
    independent_snapshot,  # pyright: ignore[reportUnknownVariableType]  # the shared helper uses untyped dicts
    only,
    without,
)
from litellm.litellm_core_utils.internal_call_metadata import (
    without_budget_reservation,
    without_logging_record_ids,
    without_logging_record_ids_in_call_kwargs,
)
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id, without_router_only_kwargs
from litellm.responses.input_items_query import INPUT_ITEMS_QUERY_KEYS
from litellm.responses.retrieve_stream_query import without_retrieve_stream_defaults
from litellm.router_api import RoutingContext
from litellm.router_rust.invoke.cache_controls import with_model_cache_controls
from litellm.router_rust.invoke.shaping import (
    ROUTER_CLIENTS_TARGET,
    STREAM_TIMEOUT_AWARE_GENERIC_HANDLERS,
    Shaping,
    as_dict,
    deployment_params_with_request_reasoning_override,
    drop_unsupported_classifier_reasoning_effort,
    metadata_bucket,
    stamp_deployment_num_retries,
    stamp_failed_deployment_id,
    stamp_retry_skip_deployment_id,
    update_kwargs_with_deployment,
    without_caller_aws_fields_the_target_does_not_opt_in,
)
from litellm.router_rust.steps.precall import EmbeddingText
from litellm.router_strategy.complexity_router.context_compaction import (
    Surface,
    compact_to_fit,
    initialize_compaction_state,
    surface_for_call,
)
from litellm.router_utils.dynamic_queue_router import DynamicQueueRouter, bound_request_queue
from litellm.router_utils.endpoint_eligibility import endpoint_for_call
from litellm.types.llms.anthropic import ANTHROPIC_API_HEADERS
from litellm.vector_stores.search_query import store_search_params

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.redis.stores.router_usage import RouterUsage
    from litellm.router_api import RouterRegistry
    from litellm.router_rust.core import RustCore
    from litellm.router_rust.steps.selection import StrategySelectors
    from litellm.rust_bridge._rust import RouterCoreHandle
    from litellm.types.router import Deployment


class EndpointCore(Protocol):
    """What the endpoints use of the core they serve: its host, Rust handle, settings, routing
    cache, registry lookups and call drivers. ``RustCore`` provides it through ``_EndpointPort``;
    a Rust host's endpoint layer would have to provide the same list."""

    @property
    def router(self) -> "RustCore":
        """The core itself, for the provider handlers and helpers that take a router."""
        ...

    @property
    def public(self) -> object:
        """The ``Router`` that owns the core, for litellm functions that take ``router=``."""
        ...

    @property
    def host(self) -> "PythonHost": ...

    @property
    def handle(self) -> "RouterCoreHandle": ...

    @property
    def resolved(self) -> "Resolved": ...

    @property
    def shaping(self) -> Shaping: ...

    @property
    def routing_cache(self) -> "DualCache": ...

    @property
    def router_usage(self) -> "RouterUsage": ...

    @property
    def selectors(self) -> "StrategySelectors": ...

    @property
    def endpoints(self) -> "RustEndpoints": ...

    async def drive(
        self,
        plan: "Plan",
        request: Mapping[str, object],
        overrides: Mapping[str, object] | None = None,
        *,
        passthrough: Callable[[Mapping[str, object], str], Awaitable[object]] | None = None,
        prepared_already: bool = False,
    ) -> object: ...

    def call_sync(
        self, plan: "Plan", request: Mapping[str, object], overrides: Mapping[str, object] | None = None
    ) -> object: ...

    def routing_callbacks(self) -> Iterable[object]: ...

    def resolve_alias(self, model: str) -> str | None: ...

    def group_deployments(self, model_name: str, team_id: str | None = None) -> Sequence[Mapping[str, object]] | None:
        """``_core_get_model_list(model_name=..., team_id=...)`` on the host registry."""
        ...

    def group_members(self, model_name: str) -> Sequence[tuple[object, object]] | None: ...

    def served_deployments(self) -> tuple[Mapping[str, object], ...]:
        """Every deployment as a pick serves it, with the litellm_params values its JSON record carries as text."""
        ...

    def routed_name(self, model: object) -> str:
        """``RustCore.routed_name``: what a ``model`` that is no string raises, or the name it routes under."""
        ...

    def service_logged(
        self, call_type: str, start_time: float, end_time: float, request: Mapping[str, object]
    ) -> None: ...

    async def set_response_headers(
        self, response: object, model_group: str | None, request_kwargs: Mapping[str, object]
    ) -> object: ...

    def configured_deployment(self, model_id: str) -> "Deployment | None":
        """``_core_get_deployment``: the deployment as the host registry holds it now."""
        ...

    def registry(self) -> "RouterRegistry": ...

    async def select(
        self,
        model: str,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: the RouterCore signature
        *,
        kind: str = "pick",
        specific_deployment: bool | None = None,
        messages: object = None,
        batch_upload: bool = False,
        batch_api: bool = False,
    ) -> Mapping[str, object] | Sequence[Mapping[str, object]]: ...

    async def acompletion(self, *args: object, **kwargs: object) -> object: ...  # kwargs-ok: endpoint payload


Kind = Literal[  # rebind-ok: rebound as the Python router rebinds it
    "chat",
    "text",
    "embedding",
    "image",
    "transcription",
    "speech",
    "rerank",
    "adapter",
    "generic",
    "generic_sync",
    "batch",
    "cancel_batch",
    "vector_store_create",
    "moderation",
    "create_file",
    "search",
]
Stamp = Literal["deployment", "retry_skip", "none"]  # rebind-ok: rebound as the Python router rebinds it
CountKey = Literal["deployment", "group", "empty"]  # rebind-ok: rebound as the Python router rebinds it

# The text of the user message each attempt helper hands its pick in place of the request's own
# (`_aimage_generation`, `_aadapter_completion`, `_acreate_batch`, ...).
_PICK_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "image": "prompt",
        "transcription": "prompt",
        "speech": "prompt",
        "adapter": "default text",
        "batch": "files-api-fake-text",
        "create_file": "files-api-fake-text",
        "cancel_batch": "batch-api-fake-text",
        "vector_store_create": "vector-store-api-fake-text",
    }
)


def _user_message(content: object) -> list[dict[str, object]]:  # mutable-ok: a fresh list, as each pick builds it
    return [{"role": "user", "content": content}]


PINNED_DEPLOYMENT_KEY: Final = "_pinned_deployment_id"
_PINNABLE_REALTIME_ENDPOINTS: Final = frozenset(
    {
        "_arealtime",
        "acreate_realtime_client_secret",
        "arealtime_calls",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
    }
)
_GENERIC_MIRROR_STATE_KEY: Final = "_silent_experiment_state"

# Request keys the router reads to route the call; the deployment call never receives them.
ROUTING_KEYS: Final = frozenset(
    {
        "model",
        PINNED_DEPLOYMENT_KEY,
        "num_retries",
        "disable_fallbacks",
        "specific_deployment",
        "_router_weights",
        "_retry_skipped_deployment_ids",
        "_excluded_deployment_ids",
        "_target_order",
        "original_function",
        _GENERIC_MIRROR_STATE_KEY,
        # The walk's own settings, which `async_function_with_fallbacks` pops before the attempt.
        "model_group_retry_policy",
        "fallbacks",
        "context_window_fallbacks",
        "content_policy_fallbacks",
        "mock_testing_fallbacks",
        "mock_testing_context_fallbacks",
        "mock_testing_content_policy_fallbacks",
        "mock_testing_rate_limit_error",
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class Plan:
    """How one endpoint runs its routed attempts."""

    endpoint: str
    host_op: str
    kind: Kind
    sync: bool = False
    # The bucket `_update_kwargs_before_fallbacks` writes the requested group into; None for the
    # endpoints that write `metadata.model_group` alone (no trace id, no alias).
    prepare_field: str | None = "metadata"
    function_name: str | None = None
    splits_stream_timeout: bool = False
    stamp: Stamp = "retry_skip"
    total_key: CountKey | None = "deployment"
    success_key: CountKey | None = "deployment"
    fail_key: CountKey | None = "deployment"
    # One attempt, no retries and no fallbacks.
    single_attempt: bool = False
    # Whether the attempt's metadata carries the walk's keys (``original_model_group``, the retry
    # counts): not for an endpoint whose metadata goes to the provider as the caller sent it.
    stamps_walk: bool = True
    # The named parameter the endpoint takes beside **kwargs, sent between the deployment params and
    # the request (`{**data, name: value, **kwargs}`).
    named: tuple[str, ...] = ()

    @property
    def handler(self) -> str:
        """The handler name the host op ends in, which route capabilities and pre-routing strategies key on."""
        return self.host_op.rsplit(".", 1)[-1]

    @property
    def on_its_own_loop(self) -> bool:
        """``function_with_fallbacks`` runs these sync endpoints' whole walk on a private event loop."""
        return self.sync and self.kind in ("chat", "embedding", "image")

    def pick_input(self, request: Mapping[str, object], *, for_context_window: bool = False) -> tuple[object, object]:
        """The ``messages`` and ``input`` the endpoint's attempt helper hands its pick, which every
        selection stage reads: the pre-call checks run when either is set."""
        match self.kind:
            case "chat":
                return request.get("messages"), None
            case "text":
                return _user_message(request.get("prompt")), None
            case "embedding":
                value: Final = request.get("input")
                return None, EmbeddingText(value) if for_context_window and isinstance(value, str) else value
            case "rerank" | "moderation" | "search":
                return None, None
            case "generic" | "generic_sync":
                return request.get("messages"), request.get("input")
            case _:
                return _user_message(_PICK_TEXTS[self.kind]), None

    @property
    def sets_headers(self) -> bool:
        """Whether the response gets the router's headers (the sync generic wrapper adds none)."""
        return self.kind != "generic_sync"

    @property
    def stamps_failed_deployment(self) -> bool:
        """Whether the attempt stamps ``failed_deployment_id`` on its error, which weighted failover
        reads: every endpoint but file and batch creation (whose result belongs to the deployment
        that served it), moderation's pass-through, search and vector store creation (whose
        handler calls the provider without the attempt wrapper)."""
        return self.kind not in ("batch", "cancel_batch", "create_file", "moderation", "search", "vector_store_create")

    @property
    def metadata_field(self) -> str:
        """Where `_update_kwargs_with_deployment` writes the deployment it routed to."""
        return get_router_metadata_variable_name(function_name=self.function_name)


@dataclasses.dataclass(slots=True)
class _GenericMirrorState:
    disable_fallbacks: bool = False
    ran_guardrails: tuple[object, ...] = ()
    scheduled: bool = False

    def mark_scheduled(self) -> None:
        self.scheduled = True


def with_generic_mirror_state(plan: Plan, request: Mapping[str, object]) -> Mapping[str, object]:
    if plan.kind != "generic" or plan.host_op not in SILENT_MODEL_MIRROR_ALLOWED_CALL_TYPES:
        return request
    primary: Final = request.get(_GENERIC_MIRROR_STATE_KEY)
    return {
        **request,
        _GENERIC_MIRROR_STATE_KEY: _GenericMirrorState(
            disable_fallbacks=request.get("disable_fallbacks") is True,
            ran_guardrails=primary.ran_guardrails if isinstance(primary, _GenericMirrorState) else (),
        ),
    }


def _generic(endpoint: str, host_op: str | None = None, *, sync: bool = False, single_attempt: bool = True) -> Plan:
    if sync:
        return Plan(
            endpoint=endpoint,
            host_op=host_op or endpoint,
            kind="generic_sync",
            sync=True,
            prepare_field="litellm_metadata",
            function_name="generic_api_call",
            splits_stream_timeout=_handler_name(host_op or endpoint) in STREAM_TIMEOUT_AWARE_GENERIC_HANDLERS,
            stamp="none" if single_attempt else "deployment",
            fail_key="group",
            single_attempt=single_attempt,
        )
    return Plan(
        endpoint=endpoint,
        host_op=host_op or endpoint,
        kind="generic",
        prepare_field="litellm_metadata",
        function_name="_ageneric_api_call_with_fallbacks",
        splits_stream_timeout=_handler_name(host_op or endpoint) in STREAM_TIMEOUT_AWARE_GENERIC_HANDLERS,
        stamp="deployment",
        fail_key="group",
    )


def _handler_name(host_op: str) -> str:
    return host_op.rsplit(".", 1)[-1]


def invoked_handler_name(core: EndpointCore, plan: Plan) -> str | None:
    """The generic handler's ``__name__`` (`original_generic_function.__name__`): the function the
    host serves for the op, which decides the stream-timeout split and the responses socket."""
    function: Final[object] = core.host.invoke(plan.host_op)  # pyright: ignore[reportUnknownMemberType]  # the core's host
    name: Final[object] = getattr(function, "__name__", None)
    return name if isinstance(name, str) else None


# The endpoints whose pick runs under the name of their attempt helper.
_SELECTION_CALLS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "acompletion": "_acompletion",
        "completion": "_completion",
        "atext_completion": "_atext_completion",
        "text_completion": "text_completion",
        "aadapter_completion": "_aadapter_completion",
    }
)


def selection_endpoint(core: EndpointCore, plan: Plan) -> str | None:
    """The endpoint ``endpoint_selection`` names around the plan's pick. A generic attempt, sync or
    async, reads the handler's name and module."""
    call: Final = _SELECTION_CALLS.get(plan.endpoint)
    if call is not None:
        return endpoint_for_call(call)
    if plan.kind not in ("generic", "generic_sync"):
        return None
    function: Final[object] = core.host.invoke(plan.host_op)  # pyright: ignore[reportUnknownMemberType]  # the core's host
    return endpoint_for_call(getattr(function, "__name__", None), getattr(function, "__module__", None))


PLANS: Final[Mapping[str, Plan]] = MappingProxyType(
    {
        "acompletion": Plan(
            "acompletion", "acompletion", "chat", splits_stream_timeout=True, stamp="deployment", named=("messages",)
        ),
        "completion": Plan(
            "completion",
            "completion",
            "chat",
            sync=True,
            splits_stream_timeout=True,
            stamp="deployment",
            total_key=None,
            success_key=None,
            fail_key=None,
            named=("messages",),
        ),
        "atext_completion": Plan(
            "atext_completion",
            "atext_completion",
            "text",
            splits_stream_timeout=True,
            fail_key="group",
            named=("prompt",),
        ),
        "text_completion": Plan(
            "text_completion",
            "text_completion",
            "text",
            sync=True,
            splits_stream_timeout=True,
            fail_key="group",
            named=("prompt",),
        ),
        # `_asearch_with_fallbacks`: the search tool name routes as the model, with no deployment
        # picked; its helper picks among the router's search tools.
        "asearch": Plan(
            "asearch",
            "search.asearch",
            "search",
            prepare_field="litellm_metadata",
            stamp="none",
            total_key=None,
            success_key=None,
            fail_key=None,
        ),
        "aembedding": Plan("aembedding", "aembedding", "embedding", named=("input",)),
        "embedding": Plan("embedding", "embedding", "embedding", sync=True, named=("input",)),
        "aimage_generation": Plan("aimage_generation", "aimage_generation", "image", named=("prompt",)),
        "image_generation": Plan(
            "image_generation",
            "image_generation",
            "image",
            sync=True,
            prepare_field=None,
            total_key="empty",
            success_key="empty",
            fail_key="empty",
            named=("prompt",),
        ),
        "atranscription": Plan(
            "atranscription",
            "atranscription",
            "transcription",
            total_key="group",
            success_key="group",
            fail_key="group",
            named=("file",),
        ),
        "aspeech": Plan(
            "aspeech",
            "aspeech",
            "speech",
            total_key="group",
            success_key="group",
            fail_key="group",
            named=("input",),
        ),
        "arerank": Plan("arerank", "arerank", "rerank"),
        "aadapter_completion": Plan(
            "aadapter_completion",
            "aadapter_completion",
            "adapter",
            prepare_field=None,
            splits_stream_timeout=True,
            fail_key="group",
        ),
        "acreate_batch": Plan(
            "acreate_batch",
            "acreate_batch",
            "batch",
            prepare_field="litellm_metadata",
            function_name="_acreate_batch",
            fail_key="group",
        ),
        "acancel_batch": Plan(
            "acancel_batch",
            "acancel_batch",
            "cancel_batch",
            prepare_field="litellm_metadata",
            function_name="_acancel_batch",
            fail_key="group",
        ),
        "acreate_file": Plan(
            "acreate_file",
            "acreate_file",
            "create_file",
            function_name="acreate_file",
            stamp="none",
            total_key=None,
            success_key=None,
            fail_key="group",
        ),
        "avector_store_create": Plan(
            "avector_store_create",
            "vector_stores.acreate",
            "vector_store_create",
            prepare_field=None,
            function_name="avector_store_create",
            stamp="none",
            fail_key="group",
            single_attempt=True,
            stamps_walk=False,
        ),
        "amoderation": Plan(
            "amoderation",
            "amoderation",
            "moderation",
            stamp="none",
            total_key=None,
            success_key=None,
            fail_key=None,
            single_attempt=True,
        ),
        # The Python router's anthropic messages host op is `anthropic_messages`.
        "aanthropic_messages": _generic("aanthropic_messages", "anthropic_messages"),
        "anthropic_messages": _generic("anthropic_messages", "anthropic_messages"),
        "aresponses": _generic("aresponses"),
        "responses": _generic("responses", sync=True, single_attempt=False),
    }
)

# --- the generic endpoints ------------------------------------------------------------------

# endpoint -> host op, for the async generic endpoints routed through
# `_ageneric_api_call_with_fallbacks` when they carry a model.
_HOST_GENERIC: Final[Mapping[str, str]] = MappingProxyType(
    {
        "afile_delete": "afile_delete",
        "afile_content": "afile_content",
        "afile_list": "afile_list",
        "aget_responses": "aget_responses",
        "acancel_responses": "acancel_responses",
        "acompact_responses": "acompact_responses",
        "adelete_responses": "adelete_responses",
        "alist_input_items": "alist_input_items",
        "_arealtime": "_arealtime",
        "acreate_realtime_client_secret": "acreate_realtime_client_secret",
        "arealtime_calls": "arealtime_calls",
        "acreate_realtime_transcription_session": "acreate_realtime_transcription_session",
        "acreate_realtime_translation_client_secret": "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls": "arealtime_translation_calls",
        "_aresponses_websocket": "_aresponses_websocket",
        "acreate_fine_tuning_job": "acreate_fine_tuning_job",
        "acancel_fine_tuning_job": "acancel_fine_tuning_job",
        "alist_fine_tuning_jobs": "alist_fine_tuning_jobs",
        "aretrieve_fine_tuning_job": "aretrieve_fine_tuning_job",
        "aimage_edit": "aimage_edit",
        "allm_passthrough_route": "allm_passthrough_route",
        "acreate_skill": "acreate_skill",
        "alist_skills": "alist_skills",
        "aget_skill": "aget_skill",
        "adelete_skill": "adelete_skill",
        "agenerate_content": "google_genai.agenerate_content",
        "agenerate_content_stream": "google_genai.agenerate_content_stream",
        "aocr": "ocr.aocr",
        "adecisions": "decisions.adecisions",
        "asystemone": "systemone.asystemone",
        "aextraction": "extraction.aextraction",
        **{f"avideo_{name}": f"videos.avideo_{name}" for name in ("generation", "list", "status", "content", "remix")},
        **{
            name: f"containers.{name}"
            for name in ("acreate_container", "alist_containers", "aretrieve_container", "adelete_container")
        },
        **{
            name: f"containers.endpoint_factory._generated_endpoints.{name}"
            for name in (
                "aupload_container_file",
                "alist_container_files",
                "aretrieve_container_file",
                "adelete_container_file",
                "aretrieve_container_file_content",
            )
        },
        **{
            f"avector_store_{name}": f"vector_stores.main.a{name}"
            for name in ("search", "retrieve", "list", "update", "delete")
        },
        **{
            f"avector_store_file_{name}": f"vector_store_files.main.a{target}"
            for name, target in (
                ("create", "create"),
                ("list", "list"),
                ("retrieve", "retrieve"),
                ("content", "retrieve_content"),
                ("update", "update"),
                ("delete", "delete"),
            )
        },
        "acreate_interaction": "interactions.acreate",
        "aget_interaction": "interactions.aget",
        "adelete_interaction": "interactions.adelete",
        "acancel_interaction": "interactions.acancel",
    }
)

_SYNC_GENERIC: Final[Mapping[str, str]] = MappingProxyType(
    {
        "generate_content": "google_genai.generate_content",
        "generate_content_stream": "google_genai.generate_content_stream",
        "ocr": "ocr.ocr",
        # The sync wrapper routes a search tool name as a model group, unlike `asearch`.
        "search": "search.search",
        "decisions": "decisions.decisions",
        "systemone": "systemone.systemone",
        "extraction": "extraction.extraction",
        **{f"video_{name}": f"videos.video_{name}" for name in ("generation", "list", "status", "content", "remix")},
        **{
            name: f"containers.{name}"
            for name in ("create_container", "list_containers", "retrieve_container", "delete_container")
        },
        **{
            f"vector_store_{name}": f"vector_stores.main.{name}"
            for name in ("search", "create", "retrieve", "list", "update", "delete")
        },
    }
)

_ROUTER_RETRIED_SYNC_GENERIC: Final = frozenset({"generate_content", "generate_content_stream"})

_CONTAINER_FILE_ROUTED: Final = frozenset(
    {
        "aupload_container_file",
        "alist_container_files",
        "aretrieve_container_file",
        "adelete_container_file",
        "aretrieve_container_file_content",
    }
)
_VIDEO_DIRECT: Final = frozenset({"avideo_create_character", "avideo_get_character", "avideo_edit", "avideo_extension"})
_SYNC_VIDEO_UNBRANCHED: Final = frozenset(
    {"video_create_character", "video_get_character", "video_edit", "video_extension"}
)
_SYNC_CONTAINER_FILES_UNBRANCHED: Final = frozenset(
    {
        "upload_container_file",
        "list_container_files",
        "retrieve_container_file",
        "delete_container_file",
        "retrieve_container_file_content",
    }
)
_UNBRANCHED: Final = frozenset(
    {
        "aadapter_generate_content",
        *_SYNC_VIDEO_UNBRANCHED,
        *_SYNC_CONTAINER_FILES_UNBRANCHED,
        "get_interaction",
        "delete_interaction",
        "cancel_interaction",
    }
)
_MANAGED_AGENTS: Final[Mapping[str, str]] = MappingProxyType(
    {  # comprehension-ok: a flat walk of nested rows
        f"{prefix}{name}": f"interactions.agents.{prefix}{target}"
        for prefix in ("a", "")
        for name, target in (
            ("create_agent", "create"),
            ("list_agents", "list"),
            ("get_agent", "get"),
            ("delete_agent", "delete"),
            ("list_agent_versions", "list_versions"),
        )
    }
)
_SYNC_VECTOR_STORE_FILES: Final[Mapping[str, str]] = MappingProxyType(
    {
        f"vector_store_file_{name}": f"vector_store_files.main.{target}"
        for name, target in (
            ("create", "create"),
            ("list", "list"),
            ("retrieve", "retrieve"),
            ("content", "retrieve_content"),
            ("update", "update"),
            ("delete", "delete"),
        )
    }
)

# The endpoints ``RustEndpoints`` serves with a method of its own, by the same name.
_DIRECT_ENDPOINTS: Final = frozenset(
    {
        "avector_store_create",
        "acreate_file",
        "acreate_batch",
        "acancel_batch",
        "aretrieve_batch",
        "alist_batches",
        "aadapter_completion",
        "abatch_completion",
        "abatch_completion_one_model_multiple_requests",
        "abatch_completion_fastest_response",
        "schedule_acompletion",
        "priority_header_update",
        "aguardrail",
        "asearch",
    }
)


def is_batch_upload(request: Mapping[str, object]) -> bool:
    return request.get("purpose") == "batch"


_TARGET_MODEL_NAMES_KEY: Final = "target_model_names"
_COVERED_TARGET_MODEL_NAMES_KEY: Final = "covered_target_model_names"
_TARGET_MODEL_NAMES_BY_DEPLOYMENT_KEY: Final = "target_model_names_by_deployment"
_TARGET_MODEL_NAMES: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_NO_SERVED_NAMES: Final[Mapping[str, str]] = MappingProxyType({})
_TARGET_ORDER_KEY: Final = "_target_order"


@dataclasses.dataclass(frozen=True, slots=True)
class _TargetRouting:
    own: Mapping[str, Mapping[str, str]]
    at_reached_order: Mapping[str, Mapping[str, str]]


_NO_TARGET_ROUTING: Final = _TargetRouting(own=MappingProxyType({}), at_reached_order=MappingProxyType({}))


def _deployment_id(deployment: Mapping[str, object]) -> str:
    return str(as_dict(deployment.get("model_info")).get("id"))


def _covered_targets(
    names_by_target: Mapping[str, Mapping[str, str]],
    deployment_ids: frozenset[str],
    targets_by_proxy_deployment: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    return tuple(
        target
        for target, served in names_by_target.items()
        if served
        and served.keys() <= deployment_ids
        and all(_copy_names_target(target, targets_by_proxy_deployment.get(deployment_id)) for deployment_id in served)
    )


def _copy_names_target(target: str, served_targets: tuple[str, ...] | None) -> bool:
    return served_targets is None or target in served_targets


def _served_targets(
    deployment_id: str,
    targets: Sequence[str],
    requested_target: str,
    names_by_target: Mapping[str, Mapping[str, str]],
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            target
            for target in targets
            if target == requested_target or deployment_id in names_by_target.get(target, _NO_SERVED_NAMES)
        )
    )


def _served_target_names(
    deployment_id: str,
    targets: Sequence[str],
    requested: tuple[str, str],
    names_by_target: Mapping[str, Mapping[str, str]],
) -> str:
    requested_target, requested_name = requested
    names: Final = (
        requested_name if target == requested_target else names_by_target[target][deployment_id]
        for target in _served_targets(deployment_id, targets, requested_target, names_by_target)
    )
    return ",".join(dict.fromkeys(names))


def endpoint_names() -> frozenset[str]:
    """Every endpoint name ``RustEndpoints.member`` may serve: what ``dir()`` of a router lists."""
    return frozenset(
        {
            *PLANS,
            *_HOST_GENERIC,
            *_VIDEO_DIRECT,
            *_SYNC_GENERIC,
            *_UNBRANCHED,
            *_MANAGED_AGENTS,
            *_SYNC_VECTOR_STORE_FILES,
            *_DIRECT_ENDPOINTS,
            "create_interaction",
        }
    )


def plan_for(endpoint: str) -> Plan:
    plan: Final = generic_plan(endpoint)
    if plan is None:
        raise KeyError(endpoint)
    return plan


_RESPONSE_LOOKUP_ENDPOINTS: Final = frozenset(
    {"aget_responses", "acancel_responses", "adelete_responses", "alist_input_items"}
)


def response_not_found(plan: Plan, request: Mapping[str, object], refusal: BaseException) -> BaseException:
    """``refusal``, or the 404 a response id that names no deployment gets when the router refused ``model=None``."""
    from litellm.exceptions import BadRequestError, NotFoundError
    from litellm.types.router import RouterErrors

    response_id: Final = request.get("response_id")
    if plan.endpoint not in _RESPONSE_LOOKUP_ENDPOINTS or response_id is None or request.get("model") is not None:
        return refusal
    if not isinstance(refusal, BadRequestError) or refusal.llm_provider:
        return refusal
    if not refusal.message.endswith(f"model=None. {RouterErrors.no_healthy_deployments.value}"):
        return refusal
    return NotFoundError(
        message=(
            f"Response '{response_id}' not found. LiteLLM cannot tell which deployment holds this response id, "
            "so it was not sent to a provider"
        ),
        model=None,
        llm_provider="",
    )


def generic_plan(endpoint: str) -> Plan | None:
    if endpoint in PLANS:
        return PLANS[endpoint]
    if endpoint in _HOST_GENERIC:
        return _generic(endpoint, _HOST_GENERIC[endpoint])
    if endpoint in _VIDEO_DIRECT:
        return _generic(endpoint, f"videos.{endpoint}")
    if endpoint in _SYNC_GENERIC:
        return _generic(
            endpoint,
            _SYNC_GENERIC[endpoint],
            sync=True,
            single_attempt=endpoint not in _ROUTER_RETRIED_SYNC_GENERIC,
        )
    return None


# --- preparing the request -------------------------------------------------------------------


def prepare_request(
    plan: Plan, request: Mapping[str, object], model: str, aliases: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the call's kwargs
    """What the router adds once before the first attempt (`_update_kwargs_before_fallbacks`): a
    trace id and the requested group, in the caller's own metadata dict."""
    prepared: Final = dict(request)
    if plan.kind == "vector_store_create":
        return prepared  # routed straight to a deployment, with no group recorded
    if plan.prepare_field is None:
        metadata_bucket(prepared, "metadata").update({"model_group": model})
        return prepared
    prepared.setdefault("litellm_trace_id", str(uuid.uuid4()))
    metadata_bucket(prepared, plan.prepare_field).update(
        {"model_group": model, "model_group_alias": model if model in aliases else None}
    )
    return prepared


# --- one attempt ----------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class AttemptCall:
    """One attempt's host call: the op, its kwargs, and the request kwargs the router kept (the
    ones its response headers are read from)."""

    host_op: str
    kwargs: Mapping[str, object]
    served: Mapping[str, object]
    model_name: str
    group: str
    # `_embedding`'s batch-size refusal, raised by the driver in place of the host call.
    refused: Exception | None = None
    ignored_cache_controls: tuple[str, ...] = ()


def reports_own_success(call: AttemptCall) -> bool:
    """A realtime attempt's return says nothing about the session (a dropped one returns too), so
    the host counts its success itself (`clean_realtime_session_deployment`)."""
    return call.host_op == "_arealtime"


def clean_realtime_session_deployment(call: AttemptCall) -> str | None:
    """`_ageneric_api_call_with_fallbacks`: the deployment a finished `_arealtime` session counts a
    success against, when its success handlers ran and it did not end abnormally."""
    from litellm.constants import REALTIME_SESSION_ENDED_ABNORMALLY_KEY, REALTIME_SESSION_SUCCESS_LOGGED_KEY
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    session_logging: Final = call.kwargs.get("litellm_logging_obj")
    if not reports_own_success(call) or not isinstance(session_logging, LiteLLMLogging):
        return None
    details: Final = session_logging.model_call_details
    if details.get(REALTIME_SESSION_SUCCESS_LOGGED_KEY) is not True:
        return None
    if details.get(REALTIME_SESSION_ENDED_ABNORMALLY_KEY) is True:
        return None
    deployment_id: Final = as_dict(call.kwargs.get("model_info")).get("id")
    return None if deployment_id is None else str(deployment_id)


def realtime_session_refusal(call: AttemptCall) -> BaseException | None:
    from litellm.constants import REALTIME_SESSION_REFUSAL_KEY
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    session_logging: Final = call.kwargs.get("litellm_logging_obj")
    if not reports_own_success(call) or not isinstance(session_logging, LiteLLMLogging):
        return None
    refusal: Final = session_logging.model_call_details.get(REALTIME_SESSION_REFUSAL_KEY)
    return refusal if isinstance(refusal, BaseException) else None


# `_scheduler` once `del router.scheduler` ran (None is a scheduler not built yet).
_NO_SCHEDULER: Final = object()


class Counters:
    """`total_calls`, `success_calls` and `fail_calls`, keyed as each endpoint keys them."""

    __slots__ = ("fail_calls", "success_calls", "total_calls")

    def __init__(self) -> None:
        self.total_calls: defaultdict[str, int] = defaultdict(int)  # mutable-ok: the router's live counters
        self.success_calls: defaultdict[str, int] = defaultdict(int)  # mutable-ok: same
        self.fail_calls: defaultdict[str, int] = defaultdict(int)  # mutable-ok: same

    @staticmethod
    def _key(which: CountKey, model_name: str, group: str) -> str:
        return model_name if which == "deployment" else group if which == "group" else ""

    def started(self, plan: Plan, call: AttemptCall) -> None:
        if plan.total_key is not None:
            self.total_calls[self._key(plan.total_key, call.model_name, call.group)] += 1

    def retract_start(self, plan: Plan, call: AttemptCall) -> None:
        if plan.total_key is not None:
            self.total_calls[self._key(plan.total_key, call.model_name, call.group)] -= 1

    def succeeded(self, plan: Plan, call: AttemptCall) -> None:
        if plan.success_key is not None:
            self.success_calls[self._key(plan.success_key, call.model_name, call.group)] += 1

    def retract_success(self, plan: Plan, call: AttemptCall) -> None:
        """A served response the router then raised over: the attempt helper never reached its count."""
        if plan.success_key is not None:
            self.success_calls[self._key(plan.success_key, call.model_name, call.group)] -= 1

    def failed(self, plan: Plan, model_name: str | None, group: str) -> None:
        if plan.fail_key is None:
            return
        if plan.fail_key == "deployment" and model_name is None:
            return
        self.fail_calls[self._key(plan.fail_key, model_name or "", group)] += 1


def _compaction_surface(core: EndpointCore, plan: Plan) -> Surface | None:
    """``surface_for_call`` over the function the Python router's fallback loop is handed."""
    if plan.kind == "generic" and surface_for_call(_handler_name(plan.host_op)) is not None:
        return surface_for_call(invoked_handler_name(core, plan) or "")
    return "chat" if plan.kind == "chat" and not plan.sync else None


def arm_compaction_state(
    core: EndpointCore,
    plan: Plan,
    request: dict[str, object],  # mutable-ok: the request kwargs, written in place as the Python router writes them
) -> None:
    """``initialize_compaction_state`` at the top of ``async_function_with_fallbacks``."""
    surface: Final = _compaction_surface(core, plan)
    if surface is not None:
        request["_context_compaction_state"] = initialize_compaction_state(request, surface)  # rebind-ok: its own


async def compacted_attempt(
    core: EndpointCore, plan: Plan, deployment: Mapping[str, object], call: "AttemptCall"
) -> Mapping[str, object]:
    """The attempt's kwargs after ``compact_to_fit``, which ``_acompletion`` and the generic helper
    run on every attempt: it is also what refuses a compactor's own oversized child call."""
    if plan.kind != "generic" and (plan.kind != "chat" or plan.sync):
        return call.kwargs
    ctx: Final = RoutingContext(core.router)  # pyright: ignore[reportArgumentType]  # the checks read registry(), settings() and the token count
    return await compact_to_fit(ctx, deployment, call.kwargs, _compaction_surface(core, plan))


_VECTOR_STORE_SEARCH_OPS: Final = frozenset({"vector_stores.main.asearch", "vector_stores.main.search"})


def _deployment_params(
    plan: Plan, deployment: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the attempt's own copy of the deployment params
    params: Final = as_dict(deployment.get("litellm_params"))
    return as_dict(store_search_params(params)) if plan.host_op in _VECTOR_STORE_SEARCH_OPS else params


def _validate_decisions_connection(plan: Plan, data: Mapping[str, object], request: Mapping[str, object]) -> None:
    if _handler_name(plan.host_op) not in {"decisions", "adecisions", "systemone", "asystemone"}:
        return
    from litellm.decisions.call import validate_router_connection

    validate_router_connection(str(data.get("model")), _generic_provider(data), request)


def attempt_call(
    core: EndpointCore,
    plan: Plan,
    request: Mapping[str, object],
    deployment: Mapping[str, object],
    *,
    group: str,
    requested: str,
    fallback_model_group: str | None = None,
    authenticated: Mapping[str, object] | None = None,
) -> AttemptCall:
    """``authenticated`` is the request before a fallback's own params went over it, the only place the
    virtual key's cache controls are read from."""
    params, merged_request, ignored = with_model_cache_controls(
        as_dict(deployment.get("litellm_params")), request, authenticated
    )
    call: Final = _attempt_call(
        core,
        plan,
        merged_request,
        {**deployment, "litellm_params": params},
        group=group,
        requested=requested,
        fallback_model_group=fallback_model_group,
    )
    return dataclasses.replace(call, ignored_cache_controls=ignored) if ignored else call


def _attempt_call(
    core: EndpointCore,
    plan: Plan,
    request: Mapping[str, object],
    deployment: Mapping[str, object],
    *,
    group: str,
    requested: str,
    fallback_model_group: str | None = None,
) -> AttemptCall:
    """The host call for one attempt of ``plan`` against ``deployment``: the request (as the attempt
    helper receives it), shaped for the deployment and merged with its litellm params."""
    shaping: Final = core.shaping
    kwargs: Final = without(request, *ROUTING_KEYS)
    named: Final = {name: kwargs.pop(name) for name in plan.named if name in kwargs}
    data: Final = _deployment_params(plan, deployment)
    model_name: Final = str(data.get("model"))
    _validate_decisions_connection(plan, data, request)
    caching: Final = shaping.cache_responses
    if fallback_model_group is not None:
        field: Final = plan.prepare_field or "metadata"
        kwargs[field] = {**as_dict(kwargs.get(field)), "model_group": fallback_model_group}
    match plan.kind:
        case "chat":
            host = core.host  # rebind-ok: rebound as the Python router rebinds it
            drop_unsupported_classifier_reasoning_effort(deployment, requested, kwargs, host)
            params = (  # rebind-ok: rebound as the Python router rebinds it
                deployment_params_with_request_reasoning_override(data, kwargs)
            )
            silent_model = params.pop("silent_model", None)  # rebind-ok: rebound as the Python router rebinds it
            start_silent_experiments(core, plan, silent_model, named.get("messages"), kwargs)
            if "messages" in named:
                kwargs.setdefault("messages", named["messages"])
            update_kwargs_with_deployment(
                shaping, deployment, kwargs, usage=core.router_usage, splits_stream_timeout=True
            )
            kwargs.pop("silent_model", None)
            final = without_router_only_kwargs(  # rebind-ok: rebound as the Python router rebinds it
                {
                    **params,
                    **named,
                    "caching": caching,
                    "client": model_client(core, plan, deployment, kwargs),
                    **kwargs,
                }
            )
            return AttemptCall(plan.host_op, final, kwargs, str(params.get("model")), group)
        case "text" | "embedding" | "image" | "transcription" | "rerank" | "adapter":
            update_kwargs_with_deployment(
                shaping, deployment, kwargs, usage=core.router_usage, splits_stream_timeout=plan.splits_stream_timeout
            )
            refused: Final = embedding_batch_refusal(plan, deployment, named.get("input"), kwargs, requested)
            if refused is not None:
                return AttemptCall(plan.host_op, kwargs, kwargs, model_name, group, refused)
            final = {  # rebind-ok: rebound as the Python router rebinds it
                **data,
                **named,
                "caching": caching,
                "client": model_client(core, plan, deployment, kwargs),
                **kwargs,
            }
            return AttemptCall(plan.host_op, without_router_only_kwargs(final), kwargs, model_name, group)
        case "speech":
            update_kwargs_with_deployment(shaping, deployment, kwargs, usage=core.router_usage)
            voice = kwargs.pop("voice", None)  # rebind-ok: rebound as the Python router rebinds it
            final = {  # rebind-ok: rebound as the Python router rebinds it
                **data,
                **named,
                "voice": data.get("voice") if voice is None else voice,
                "client": model_client(core, plan, deployment, kwargs),
                **kwargs,
            }
            return AttemptCall(plan.host_op, final, kwargs, model_name, group)
        case "batch" | "cancel_batch" | "vector_store_create":
            if plan.kind == "cancel_batch":
                data.update(_resolved_credentials(core, deployment, requested))
                data.pop("litellm_credential_name", None)
            update_kwargs_with_deployment(
                shaping, deployment, kwargs, usage=core.router_usage, function_name=plan.function_name
            )
            deployment_provider: Final = _provider(core, data)
            final = {  # rebind-ok: rebound as the Python router rebinds it
                **data,
                "caching": caching,
                "client": model_client(core, plan, deployment, kwargs),
                **kwargs,
                "custom_llm_provider": _routed_provider(lambda: deployment_provider, deployment, data, kwargs),
            }
            return AttemptCall(plan.host_op, final, kwargs, str(data.get("model")), group)
        case "generic":
            return _generic_attempt(
                core, plan, kwargs, deployment, data, requested, group, request.get(_GENERIC_MIRROR_STATE_KEY)
            )
        case "generic_sync":
            update_kwargs_with_deployment(
                shaping,
                deployment,
                kwargs,
                usage=core.router_usage,
                function_name="generic_api_call",
                splits_stream_timeout=invoked_handler_name(core, plan) in STREAM_TIMEOUT_AWARE_GENERIC_HANDLERS,
            )
            endpoint = kwargs.get("endpoint")  # rebind-ok: rebound as the Python router rebinds it
            if endpoint and isinstance(endpoint, str):
                kwargs["endpoint"] = endpoint.replace(requested, model_name)
            kwargs["model"] = model_name
            final = {  # rebind-ok: rebound as the Python router rebinds it
                **data,
                "caching": caching,
                **kwargs,
                "custom_llm_provider": _routed_provider(lambda: _generic_provider(data), deployment, data, kwargs),
            }
            return AttemptCall(plan.host_op, final, kwargs, model_name, group)
        case "moderation":
            update_kwargs_with_deployment(shaping, deployment, kwargs, usage=core.router_usage)
            kwargs["model"] = model_name
            kwargs.update(without(data, "timeout"))
            return AttemptCall(plan.host_op, kwargs, kwargs, model_name, group)
        case "search":
            return _search_attempt(core, plan, kwargs, group)
        case "create_file":
            # `_acreate_file` creates the file on every healthy deployment of the hop's name, not
            # only the picked one: the driver hands the request to `create_file_everywhere`.
            return AttemptCall(plan.host_op, kwargs, kwargs, requested, group)


_INPUT_ITEMS_CALLER_ONLY_KEYS: Final = INPUT_ITEMS_QUERY_KEYS | {"extra_query"}


def _caller_only_keys(endpoint: str) -> frozenset[str]:
    return _INPUT_ITEMS_CALLER_ONLY_KEYS if endpoint == "alist_input_items" else frozenset()


def _deployment_call_params(
    endpoint: str, data: Mapping[str, object], kwargs: Mapping[str, object]
) -> Mapping[str, object]:
    params: Final = without_retrieve_stream_defaults(data, kwargs)
    caller_only_keys: Final = _caller_only_keys(endpoint)
    return without(params, *caller_only_keys) if caller_only_keys else params


def _passthrough_route_model_id(
    core: EndpointCore, model_name: str, provider: str | None, kwargs: Mapping[str, object]
) -> str:
    from litellm.types.utils import LlmProviders

    if provider == LlmProviders.BEDROCK.value:
        return _bedrock_model_id(model_name)
    try:
        stripped, _, _, _ = core.host.invoke("get_llm_provider")(
            model=model_name,
            custom_llm_provider=kwargs.get("custom_llm_provider"),
            api_base=kwargs.get("api_base"),
        )
    except Exception:  # noqa: BLE001  # as the Python router: an unresolvable model is used as is
        return model_name
    return str(stripped)


def _bedrock_model_id(model_name: str) -> str:
    from urllib.parse import unquote

    from litellm.litellm_core_utils.model_latest_aliases import resolve_model_latest_alias
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
    from litellm.llms.bedrock.common_utils import split_bedrock_region_path
    from litellm.passthrough.utils import CommonUtils
    from litellm.types.utils import LlmProviders

    _, model_id = split_bedrock_region_path(model_name)
    resolved: Final = resolve_model_latest_alias(model_id, LlmProviders.BEDROCK.value)
    aws_model_id: Final = BaseAWSLLM.get_bedrock_model_id(
        {}, BaseAWSLLM.get_bedrock_invoke_provider(resolved), resolved
    )
    arn: Final = unquote(aws_model_id)
    return CommonUtils.encode_bedrock_runtime_modelid_arn(arn) if arn.startswith("arn:") else aws_model_id


def _generic_attempt(
    core: EndpointCore,
    plan: Plan,
    kwargs: dict[str, object],  # mutable-ok: the attempt's own kwargs
    deployment: Mapping[str, object],
    data: dict[str, object],  # mutable-ok: the attempt's copy of the deployment params
    requested: str,
    group: str,
    mirror_state: object,
) -> AttemptCall:
    """`_ageneric_api_call_with_fallbacks_helper` for one deployment."""
    from litellm.llms.base_llm.passthrough.transformation import replace_path_segment
    from litellm.router_rust.invoke.websocket import turn_admission, turn_usage_recorder

    handler: Final = invoked_handler_name(core, plan)
    from litellm._internal_context import in_mirrored_call
    from litellm.exceptions import MalformedRequestFieldError

    mirrored: Final = plan.host_op in SILENT_MODEL_MIRROR_ALLOWED_CALL_TYPES and in_mirrored_call()
    if mirrored and _configures_mcp(kwargs, data, core.shaping.default_litellm_params):
        raise MalformedRequestFieldError(
            message="silent model deployment cannot run MCP tools", model=requested, llm_provider=""
        )
    if mirrored and _configures_stateful(kwargs, data, core.shaping.default_litellm_params):
        raise MalformedRequestFieldError(
            message="silent model deployment cannot run background or conversation requests",
            model=requested,
            llm_provider="",
        )
    ran_guardrails: Final = mirror_state.ran_guardrails if isinstance(mirror_state, _GenericMirrorState) else ()
    if mirrored and (_adds_guardrails(data, ran_guardrails) or _adds_guardrails(kwargs, ran_guardrails)):
        raise MalformedRequestFieldError(
            message="silent model deployment has guardrails the request did not run", model=requested, llm_provider=""
        )
    _start_generic_silent_experiments(
        core,
        plan,
        data,
        {**kwargs, "store": False}
        if _opts_out_of_storage(plan.endpoint, data, core.shaping.default_litellm_params, kwargs)
        else kwargs,
        mirror_state,
    )
    shadow_extras: Final[Mapping[str, object]] = (
        _generic_shadow_extras(kwargs, data, core.shaping.default_litellm_params) if mirrored else {}
    )
    socket: Final = handler == "_aresponses_websocket"
    update_kwargs_with_deployment(
        core.shaping,
        deployment,
        kwargs,
        usage=core.router_usage,
        function_name="_ageneric_api_call_with_fallbacks",
        splits_stream_timeout=handler in STREAM_TIMEOUT_AWARE_GENERIC_HANDLERS,
        opens_responses_socket=socket,
        caller_only_keys=_caller_only_keys(plan.endpoint),
    )
    model_name: Final = str(data.get("model"))
    provider: Final = _generic_provider(data)
    endpoint: Final = kwargs.get("endpoint")
    if endpoint:
        kwargs["endpoint"] = (  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
            replace_path_segment(
                str(endpoint), requested, _passthrough_route_model_id(core, model_name, provider, kwargs)
            )
        )
    final: Final = {
        **_deployment_call_params(plan.endpoint, data, kwargs),
        "caching": core.shaping.cache_responses,
        **kwargs,
        **shadow_extras,
        "model": model_name,
        **_session_with_model(kwargs.get("session"), model_name),
        **(
            {
                "turn_admission": turn_admission(core, requested, deployment, kwargs),
                "turn_usage_recorder": turn_usage_recorder(core, requested, kwargs),
            }
            if socket
            else {}
        ),
    }
    if provider is not None:
        final["custom_llm_provider"] = provider
    return AttemptCall(plan.host_op, without(final, "silent_model"), kwargs, model_name, group)


_SEARCH_PROTECTED_PARAMS: Final = frozenset(
    {"search_provider", "api_key", "api_base", "search_tool_name", "litellm_credential_name"}
)


def _search_attempt(
    core: EndpointCore,
    plan: Plan,
    kwargs: dict[str, object],  # mutable-ok: the attempt's own kwargs
    group: str,
) -> AttemptCall:
    """One of the search tools named ``group`` at random, called with its provider, credentials and params under the request's."""
    import random

    tools: Final = [tool for tool in core.endpoints.search_tools if as_dict(tool).get("search_tool_name") == group]
    if not tools:
        raise ValueError(f"Search tool '{group}' not found in router.search_tools")
    selected: Final = random.choice(tools)  # load balancing, as the Python router picks
    params: Final = as_dict(as_dict(selected).get("litellm_params"))
    search_provider: Final = params.get("search_provider")
    if not search_provider:
        raise ValueError(f"search_provider not found in litellm_params for search tool '{group}'")
    caller: Final = without_caller_aws_fields_the_target_does_not_opt_in(kwargs, params)
    request_params: Final = without(caller, *blank_request_credentials_over_configured(caller, params))
    tool_params: Final = without(params, *aws_identity_fields_a_caller_key_pair_clears(caller))
    search_params: Final = {
        key: value
        for source in (tool_params, request_params)
        for key, value in source.items()
        if key not in _SEARCH_PROTECTED_PARAMS and value is not None
    }  # comprehension-ok: the tool's params, then the request's
    tool_credential: Final = {
        key: value for key, value in params.items() if key == "litellm_credential_name" and value is not None
    }
    final: Final = {
        "search_provider": search_provider,
        "api_key": params.get("api_key"),
        "api_base": params.get("api_base"),
        "search_tool_name": params.get("search_tool_name"),
        **tool_credential,
        **search_params,
    }
    return AttemptCall(plan.host_op, final, kwargs, group, group)


def unrouted_fields(plan: Plan) -> Mapping[str, object]:
    """A search tool name is no model group: the Rust core hands every attempt to the host as is."""
    return {"unrouted": True} if plan.kind == "search" else {}


def failover_fields(plan: Plan) -> Mapping[str, object]:
    """An endpoint whose attempt stamps no ``failed_deployment_id`` never runs weighted failover."""
    return {} if plan.stamps_failed_deployment else {"skip_weighted_failover": True}


# The Python router's handler names for the plans whose `function_name` differs from it.
_PYTHON_HANDLER_NAMES: Final[Mapping[str, str]] = MappingProxyType({"acreate_file": "_acreate_file"})


def python_handler_name(plan: Plan) -> str:
    function_name: Final = plan.function_name or plan.host_op
    return _PYTHON_HANDLER_NAMES.get(function_name, function_name)


def scoped_fallback_fields(plan: Plan, request: Mapping[str, object]) -> Mapping[str, object]:
    """A request that creates or names a resource only one provider holds (a file upload, a batch
    on an uploaded file, a fine-tuning job) falls back within its own model group only
    (``run_async_fallback``'s ``same_model_group_only``), decided by the Python router's own rules."""
    from litellm.router_utils.fallback_event_handlers import (
        creates_provider_scoped_resource,
        references_provider_scoped_resource,
    )

    handlers: Final = {
        "original_function": _Handler(python_handler_name(plan)),
        "original_generic_function": _Handler(plan.host_op),
    }
    kwargs: Final = {**request, **handlers}
    scoped: Final = references_provider_scoped_resource(kwargs) or creates_provider_scoped_resource(kwargs)
    return {"same_group_fallbacks_only": True} if scoped else {}


@dataclasses.dataclass(frozen=True, slots=True)
class _Handler:
    """A stand-in for a handler function: the scoped-resource rules read only its name."""

    __name__: str


def _session_with_model(session: object, model_name: str) -> Mapping[str, object]:
    if not isinstance(session, Mapping):
        return {}
    typed: Final = as_dict(session)  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
    if "model" not in typed and typed.get("type") != "transcription":
        return {}
    from litellm.realtime_api.main import with_resolved_session_model

    return {"session": with_resolved_session_model(typed, model_name)}


def _generic_provider(data: Mapping[str, object]) -> str | None:
    from litellm.litellm_core_utils.routing_common_utils import provider_for_generic_call

    return provider_for_generic_call(data)  # pyright: ignore[reportArgumentType]  # deployment params


def model_client(
    core: EndpointCore, plan: Plan, deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> object:
    """The SDK client cached for the deployment (`_get_async_openai_model_client`; `_get_client`
    with the sync keys for sync completion and embedding), dropped when the request carries
    another api key."""
    from litellm.litellm_core_utils.core_helpers import get_parent_otel_span_from_kwargs

    if as_dict(deployment.get("litellm_params")).get("kubernetes_pod_discovery") is True:
        return None
    model_id: Final = as_dict(deployment.get("model_info")).get("id")
    sync_keys: Final = plan.sync and plan.kind in ("chat", "embedding")
    stream: Final = "stream_" if kwargs.get("stream") is True else ""
    key: Final = f"{model_id}_{stream}client" if sync_keys else f"{model_id}_{stream}async_client"
    span: Final = get_parent_otel_span_from_kwargs(dict(kwargs))
    client: Final = _cached_client(core, key, span, local_only=not sync_keys)
    dynamic_api_key: Final = kwargs.get("api_key")
    if dynamic_api_key is not None and client is not None and dynamic_api_key != getattr(client, "api_key", None):
        return None
    return client


def _cached_client(core: EndpointCore, key: str, span: object, *, local_only: bool) -> object:
    cache: Final = core.routing_cache
    with service_target(ROUTER_CLIENTS_TARGET):
        if local_only:
            return cache.get_cache(key=key, local_only=True, parent_otel_span=span)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportArgumentType]  # the cache holds untyped values
        return cache.get_cache(key=key, parent_otel_span=span)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportArgumentType]  # see above


def _routed_provider(
    deployment_provider: Callable[[], object],
    deployment: Mapping[str, object],
    params: Mapping[str, object],
    kwargs: Mapping[str, object],
) -> object:
    """The provider a routed call runs on: the deployment's, unless the deployment is a wildcard whose
    params name no provider, which leaves the choice to the caller's ``custom_llm_provider``. A caller
    value naming another provider is dropped under ``drop_params`` and refused without it."""
    requested: Final = kwargs.get("custom_llm_provider")
    if requested and _leaves_provider_to_caller(deployment):
        return requested
    provider: Final = deployment_provider()
    if not requested or provider is None or str(requested).partition("/")[0] == provider:
        return requested or provider
    if drops_unsupported_params(kwargs.get("drop_params", params.get("drop_params"))):
        return provider
    from litellm.exceptions import UnsupportedParamsError

    raise UnsupportedParamsError(
        message=(
            f"custom_llm_provider={requested} does not match {provider}, the provider of the deployment "
            f"model={deployment.get('model_name')} routes to. Remove it, or set drop_params=True to ignore it."
        ),
        llm_provider=str(provider),
        model=str(params.get("model")),
    )


def _leaves_provider_to_caller(deployment: Mapping[str, object]) -> bool:
    params: Final = as_dict(deployment.get("litellm_params"))
    names: Final = (deployment.get("model_name"), as_dict(deployment.get("model_info")).get("team_public_model_name"))
    prefix, separator, _ = str(params.get("model")).partition("/")
    return (
        any("*" in str(name) for name in names if name)
        and not params.get("custom_llm_provider")
        and not (separator and _is_known_provider(prefix))
    )


def _is_known_provider(prefix: str) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import is_registered_custom_provider
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry
    from litellm.types.utils import LlmProvidersSet

    return prefix in LlmProvidersSet or JSONProviderRegistry.exists(prefix) or is_registered_custom_provider(prefix)


def _provider(core: EndpointCore, data: Mapping[str, object]) -> object:
    """The deployment's declared provider, else the one its model names (`get_llm_provider`)."""
    declared: Final = data.get("custom_llm_provider")
    _, inferred, _, _ = core.host.invoke("get_llm_provider")(model=data["model"], custom_llm_provider=declared)
    return declared or inferred


def _resolved_credentials(core: EndpointCore, deployment: Mapping[str, object], requested: str) -> Mapping[str, object]:
    """`get_deployment_credentials_with_provider` for the picked deployment (`_acancel_batch`)."""
    registry: Final = core.registry()
    model_id: Final = as_dict(deployment.get("model_info")).get("id")
    resolved: Final = registry.credentials(str(model_id or requested), form="with_provider")
    return as_dict(resolved)  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values


def embedding_batch_refusal(
    plan: Plan, deployment: Mapping[str, object], input: object, kwargs: Mapping[str, object], model: str
) -> Exception | None:
    """``_embedding``'s check, past the deployment's kwargs shaping: an input the deployment admits
    drops the mark an earlier rejected attempt left on the shared logging object."""
    if plan.kind != "embedding":
        return None
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.router_utils.embedding_batch_size_check import (
        clear_rejected_before_provider_call,
        embedding_batch_too_large_error,
    )

    error: Final = embedding_batch_too_large_error(
        deployment=deployment,
        input=input,
        request_kwargs=kwargs,
        model=model,  # pyright: ignore[reportArgumentType]  # opaque values
    )
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if error is None and isinstance(logging_obj, LiteLLMLogging):
        clear_rejected_before_provider_call(logging_obj)
    return error


def log_refused_call_sync(call: AttemptCall, refused: Exception) -> None:
    """``_embedding`` logs its refusal before raising it: no provider call will."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.router_utils.embedding_batch_size_check import log_rejection_before_provider_call

    logging_obj: Final = call.kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLogging):
        log_rejection_before_provider_call(logging_obj, refused)


async def log_refused_call(call: AttemptCall, refused: Exception) -> None:
    """``log_refused_call_sync`` for ``_aembedding``."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.router_utils.embedding_batch_size_check import async_log_rejection_before_provider_call

    logging_obj: Final = call.kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLogging):
        await async_log_rejection_before_provider_call(logging_obj, refused)


def stamp_error(
    plan: Plan, error: BaseException, deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> None:
    """What each attempt helper stamps on the error it raises."""
    match plan.stamp:
        case "deployment":
            stamp_deployment_num_retries(error, deployment)
            stamp_failed_deployment_id(error, kwargs.get("model_info") or deployment.get("model_info"))
        case "retry_skip":
            stamp_retry_skip_deployment_id(error, kwargs)
        case "none":
            pass
    if plan.stamp != "deployment" and plan.stamps_failed_deployment:
        # `_stamp_failed_attempt`: the deployment `_update_kwargs_with_deployment` put on the kwargs.
        stamp_failed_deployment_id(error, kwargs.get("model_info"))


# --- silent experiments ---------------------------------------------------------------------


_SILENT_TOOL_LIST_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_GENERIC_MIRROR_EXTRA_BODY: Final[TypeAdapter[Mapping[str, JsonValue] | None]] = TypeAdapter(
    Mapping[str, JsonValue] | None
)
_GENERIC_MIRROR_UPSTREAM_OVERRIDES: Final = UPSTREAM_BOUND_PARAMS.difference(("extra_headers", "extra_body")).union(
    (
        "access_token",
        "authorization",
        "client",
        "credentials",
        "custom_llm_provider",
        "endpoint",
        "litellm_credential_name",
        "token",
    )
)
_GENERIC_MIRROR_PRIMARY_ONLY: Final = frozenset(
    (
        "extra_headers",
        "extra_query",
        "headers",
        "provider_specific_header",
        "proxy_server_request",
    )
)
_GENERIC_MIRROR_BODY_OVERRIDES: Final = _GENERIC_MIRROR_UPSTREAM_OVERRIDES.union(
    _GENERIC_MIRROR_PRIMARY_ONLY,
    (
        "background",
        "conversation",
        "cookie",
        "extra_body",
        "model",
        "password",
        "proxy_authorization",
    ),
)
_GENERIC_MIRROR_SAFE_HEADERS: Final = frozenset(ANTHROPIC_API_HEADERS).union(
    ("traceparent", "tracestate", "x-request-id")
)


def _has_mcp_config(params: Mapping[str, object]) -> bool:
    if params.get("mcp_servers"):
        return True
    tools: Final = params.get("tools")
    if not isinstance(tools, Sequence) or isinstance(tools, str | bytes):
        return False
    validated: Final = _SILENT_TOOL_LIST_ADAPTER.validate_python(tools)
    return any(as_dict(tool).get("type") == "mcp" for tool in validated)


def _configures_mcp(*configured: Mapping[str, object]) -> bool:
    return any(_has_mcp_config(params) or _has_mcp_config(as_dict(params.get("extra_body"))) for params in configured)


def _configures_stateful(*configured: Mapping[str, object]) -> bool:
    return any(
        params.get(key) or as_dict(params.get("extra_body")).get(key)
        for params, key in product(configured, ("background", "conversation"))
    )


def _nested_json_values(
    level: Sequence[JsonValue | Mapping[str, JsonValue]], _depth: int
) -> tuple[JsonValue | Mapping[str, JsonValue], ...]:
    return (
        *chain.from_iterable(node.values() for node in level if isinstance(node, Mapping)),
        *chain.from_iterable(node for node in level if isinstance(node, list)),
    )


_TOOL_SCHEMA_KEYS: Final = frozenset(("input_schema", "parameters"))


def _without_tool_schema(tool: JsonValue) -> JsonValue:
    if not isinstance(tool, Mapping):
        return tool
    return {key: value for key, value in tool.items() if key not in _TOOL_SCHEMA_KEYS}


def _without_tool_schemas(extra_body: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    tools: Final = extra_body.get("tools")
    return {**extra_body, "tools": list(map(_without_tool_schema, tools))} if isinstance(tools, list) else extra_body


def _has_shadow_body_override(value: JsonValue | Mapping[str, JsonValue]) -> bool:
    levels: Final = takewhile(bool, accumulate(count(), _nested_json_values, initial=(value,)))
    mappings: Final = (node for node in chain.from_iterable(levels) if isinstance(node, Mapping))
    return any(key.lower().replace("-", "_") in _GENERIC_MIRROR_BODY_OVERRIDES for key in chain.from_iterable(mappings))


def _generic_shadow_extras(
    kwargs: Mapping[str, object], deployment: Mapping[str, object], defaults: Mapping[str, object]
) -> Mapping[str, object]:
    headers: Final = as_dict(kwargs.get("extra_headers"))
    configured: Final = {
        key: as_dict(defaults[key] if defaults.get(key) is not None else deployment.get(key))
        for key in ("extra_headers", "extra_body")
    }
    caller_body: Final = as_dict(kwargs.get("extra_body"))
    opted_out: Final = kwargs.get("store") is False or caller_body.get("store") is False
    body: Final = {**caller_body, **without(configured["extra_body"], *(("store",) if opted_out else ()))}
    return {
        **(
            {
                "extra_headers": {
                    name.lower(): value for name, value in {**headers, **configured["extra_headers"]}.items()
                }
            }
            if headers
            else {}
        ),
        **(
            {"extra_body": without(body, "stream", *(("store",) if kwargs.get("store") is False else ()))}
            if caller_body or configured["extra_body"]
            else {}
        ),
    }


def _opts_out_of_storage(
    endpoint: str, deployment: Mapping[str, object], defaults: Mapping[str, object], kwargs: Mapping[str, object]
) -> bool:
    configured: Final = {key: value for key, value in defaults.items() if value is not None}
    sent: Final = {**_deployment_call_params(endpoint, deployment, kwargs), **configured, **kwargs}
    return as_dict(sent.get("extra_body")).get("store", sent.get("store")) is False


def _mirror_safe_headers(headers: object) -> dict[str, str]:  # mutable-ok: a fresh dict of request headers
    return {
        name.lower(): value
        for name, value in as_dict(headers).items()
        if name.lower() in _GENERIC_MIRROR_SAFE_HEADERS and isinstance(value, str)
    }


def _mirror_provider_specific_header(scoped: object) -> tuple[Mapping[str, object], ...]:
    single: Final = as_dict(scoped)
    try:
        entries: Final[tuple[object, ...]] = (single,) if single else _SILENT_TOOL_LIST_ADAPTER.validate_python(scoped)
    except ValidationError:
        return ()
    return tuple(
        {**as_dict(entry), "extra_headers": safe_headers}
        for entry in entries
        if (safe_headers := _mirror_safe_headers(as_dict(entry).get("extra_headers")))
    )


def _mirror_logged_request(proxy_server_request: object) -> Mapping[str, object]:
    """The parts of the caller's request that spend logs and request tags read, without its credentials."""
    import litellm

    logged_headers: Final = _GENERIC_MIRROR_SAFE_HEADERS.union(
        ("user-agent",), (name.lower() for name in litellm.extra_spend_tag_headers or ())
    )
    request: Final = as_dict(proxy_server_request)
    headers: Final = {
        name: value for name, value in as_dict(request.get("headers")).items() if name.lower() in logged_headers
    }
    return {**only(request, "url", "method", "body"), "headers": headers} if request else {}


def _generic_silent_snapshot(
    kwargs: Mapping[str, object], extra_body: Mapping[str, JsonValue] | None
) -> Mapping[str, object]:
    # Custom header names can carry credentials for the primary provider.
    safe_headers: Final = _mirror_safe_headers(
        {**as_dict(kwargs.get("headers")), **as_dict(kwargs.get("extra_headers"))}
    )
    request: Final = without(kwargs, *_GENERIC_MIRROR_PRIMARY_ONLY, *_GENERIC_MIRROR_UPSTREAM_OVERRIDES, "extra_body")
    body: Final = without(extra_body, "stream") if extra_body else {}
    provider_specific_header: Final = _mirror_provider_specific_header(kwargs.get("provider_specific_header"))
    logged_request: Final = _mirror_logged_request(kwargs.get("proxy_server_request"))
    copied: Final = as_dict(
        independent_snapshot(  # pyright: ignore[reportUnknownArgumentType]  # as_dict validates the helper's untyped return
            {
                **request,
                **({"extra_body": body} if body else {}),
                **({"provider_specific_header": provider_specific_header} if provider_specific_header else {}),
                **({"proxy_server_request": logged_request} if logged_request else {}),
            }
        )
    )
    metadata: Final = without_budget_reservation(without_logging_record_ids(as_dict(copied.get("litellm_metadata"))))
    metadata.pop("litellm_parent_otel_span", None)
    metadata.pop("standard_logging_guardrail_information", None)
    metadata["is_silent_experiment"] = True
    return {
        **without(
            copied,
            "cache_key",
            "litellm_call_id",
            "litellm_logging_obj",
            "standard_logging_object",
            "attempt_function",
            "silent_model",
        ),
        **({"extra_headers": safe_headers} if safe_headers else {}),
        **_redacted_no_log_marker(kwargs),
        "litellm_metadata": metadata,
        "stream": False,
    }


_OBJECT_MAPPING: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _object_mapping(value: object) -> Mapping[str, object]:
    try:
        return _OBJECT_MAPPING.validate_python(value)
    except ValidationError:
        return {}


_CALLBACK_NAMES: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def _callback_names(value: object) -> tuple[str, ...]:
    try:
        return tuple(name for name in _CALLBACK_NAMES.validate_python(value) if isinstance(name, str))
    except ValidationError:
        return ()


def _redacted_no_log_marker(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """The client's ``no-log``, and the callbacks its ``x-litellm-disable-callbacks`` header turns off as
    ``litellm_disabled_callbacks``, for the shadow of a request that ``no_log_mode: redact`` logs. The shadow's
    ``proxy_server_request`` keeps the caller's url, method, and the headers spend logs and request tags read, with a
    body that holds only ``no-log``."""
    from litellm.litellm_core_utils.redact_messages import is_redacted_no_log_call

    if not is_redacted_no_log_call(kwargs):
        return {}
    header: Final = _object_mapping(_object_mapping(kwargs.get("proxy_server_request")).get("headers")).get(
        X_LITELLM_DISABLE_CALLBACKS
    )
    disabled: Final = (
        tuple(name.strip().lower() for name in header.split(",") if name.strip()) if isinstance(header, str) else ()
    )
    names: Final = list(dict.fromkeys((*_callback_names(kwargs.get("litellm_disabled_callbacks")), *disabled)))
    return {
        "proxy_server_request": {
            **_mirror_logged_request(kwargs.get("proxy_server_request")),
            "body": {"no-log": True},
        },
        **({"litellm_disabled_callbacks": names} if disabled else {}),
    }


async def _shadow_admitted(core: EndpointCore, plan: Plan, target: str, kwargs: Mapping[str, object]) -> bool:
    ctx: Final = RoutingContext(core.router)  # pyright: ignore[reportArgumentType]  # the checks read registry() and settings()
    request: Final = {**kwargs, "original_generic_function": core.host.invoke(plan.host_op)}
    return await ctx.fallback_access_allowed(
        model=target, request_kwargs=request
    ) and await ctx.fallback_budget_allowed(model=target, request_kwargs=request)


_GUARDRAIL_NAMES: Final = TypeAdapter(tuple[object, ...])


def _guardrail_names(configured: object) -> tuple[object, ...]:
    if isinstance(configured, str):
        return (configured,)
    try:
        return _GUARDRAIL_NAMES.validate_python(configured or ())
    except ValidationError:
        return (configured,)


def _adds_guardrails(shadow: Mapping[str, object], ran: Sequence[object]) -> bool:
    return any(guardrail not in ran for guardrail in _guardrail_names(shadow.get("guardrails")))


async def _run_generic_silent(core: EndpointCore, plan: Plan, target: str, kwargs: Mapping[str, object]) -> None:
    from litellm._internal_context import mirrored_call

    try:
        if not await _shadow_admitted(core, plan, target, kwargs):
            verbose_router_logger.debug("Silent experiment skipped for model %s: not admitted for this caller", target)
            return
        with mirrored_call():
            await core.drive(plan, {**kwargs, "model": target})
    except Exception as error:  # noqa: BLE001  # a background mirror must not fail the primary request
        verbose_router_logger.error("Silent experiment failed for model %s: %s", target, type(error).__name__)


def _start_generic_silent_experiments(
    core: EndpointCore,
    plan: Plan,
    deployment_params: Mapping[str, object],
    kwargs: Mapping[str, object],
    state: object,
) -> None:
    if not isinstance(state, _GenericMirrorState) or state.scheduled or not deployment_params.get("silent_model"):
        return
    if plan.host_op not in SILENT_MODEL_MIRROR_ALLOWED_CALL_TYPES:
        return
    if _has_mcp_config(kwargs) or _configures_mcp(deployment_params, core.shaping.default_litellm_params):
        return
    if _configures_stateful(kwargs, core.shaping.default_litellm_params):
        return
    # Caller credentials and destination overrides belong to the primary deployment.
    if any(kwargs.get(key) is not None for key in _GENERIC_MIRROR_UPSTREAM_OVERRIDES):
        return
    ran_guardrails: Final = (
        *_guardrail_names(deployment_params.get("guardrails")),
        *_guardrail_names(kwargs.get("guardrails")),
    )
    shadow_params: Final = {
        target: tuple(
            as_dict(deployment.get("litellm_params"))
            for deployment in core.group_deployments(target, get_request_team_id(kwargs)) or ()
        )
        for target in _silent_targets(deployment_params.get("silent_model"))
    }
    targets: Final = tuple(
        target
        for target, configured in shadow_params.items()
        if not _configures_mcp(*configured)
        and not _configures_stateful(*configured)
        and not any(_adds_guardrails(params, ran_guardrails) for params in configured)
    )
    if not targets:
        return
    try:
        extra_body: Final = _GENERIC_MIRROR_EXTRA_BODY.validate_python(kwargs.get("extra_body"))
    except ValidationError:
        return
    if extra_body and (_has_shadow_body_override(_without_tool_schemas(extra_body)) or _has_mcp_config(extra_body)):
        return
    try:
        loop: Final = asyncio.get_running_loop()
        snapshots: Final = tuple((target, _generic_silent_snapshot(kwargs, extra_body)) for target in targets)
    except Exception as error:  # noqa: BLE001  # a background mirror must not fail the primary request
        verbose_router_logger.error("Could not prepare silent experiment: %s", error)
        return
    state.mark_scheduled()
    for target, snapshot in snapshots:
        _ = loop.create_task(
            _run_generic_silent(
                core,
                plan,
                target,
                {
                    **snapshot,
                    **({"disable_fallbacks": True} if state.disable_fallbacks else {}),
                    _GENERIC_MIRROR_STATE_KEY: _GenericMirrorState(ran_guardrails=ran_guardrails),
                },
            )
        )


_SilentModel: TypeAlias = str | list[str]
_SILENT_MODEL_ADAPTER: Final[TypeAdapter[_SilentModel]] = TypeAdapter(_SilentModel)


def _silent_targets(silent_model: object) -> tuple[str, ...]:
    """`_silent_experiment_targets`: none inside a mirrored call or for a malformed value."""
    from litellm._internal_context import in_mirrored_call

    if silent_model is None or in_mirrored_call():
        return ()
    try:
        targets: Final = _SILENT_MODEL_ADAPTER.validate_python(silent_model)
    except ValidationError:
        verbose_router_logger.warning(
            "silent_model must be a model name or a list of model names, got %r; skipping shadow traffic",
            silent_model,
        )
        return ()
    return (targets,) if isinstance(targets, str) else tuple(targets)


def _silent_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: the experiment's own kwargs
    """`_get_silent_experiment_kwargs`."""
    from litellm.litellm_core_utils.core_helpers import (
        safe_deep_copy,  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
        with_parent_otel_span_hidden,
    )

    silent: Final = safe_deep_copy(with_parent_otel_span_hidden(kwargs))  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
    original_metadata: Final = kwargs.get("metadata")
    if original_metadata is not None and silent.get("metadata") is original_metadata:  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
        silent["metadata"] = dict(original_metadata)  # pyright: ignore[reportArgumentType, reportCallIssue]  # the request's metadata dict
    if "metadata" not in silent:
        silent["metadata"] = {}
    metadata: Final = silent["metadata"]  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
    if isinstance(metadata, dict):
        metadata.pop("litellm_parent_otel_span", None)  # pyright: ignore[reportUnknownMemberType]  # the request's metadata dict
        metadata["is_silent_experiment"] = True
    silent.pop("litellm_call_id", None)  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
    silent.pop("litellm_logging_obj", None)  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
    silent.pop("standard_logging_object", None)  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
    return without_logging_record_ids_in_call_kwargs(as_dict(silent))  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values


def _snapshot(kwargs: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: a snapshot handed to a background task
    snapshot: Final = dict(kwargs)
    metadata: Final = snapshot.get("metadata")
    if isinstance(metadata, Mapping):
        snapshot["metadata"] = dict(as_dict(metadata))  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
    return snapshot


async def _run_silent(core: EndpointCore, silent_model: str, messages: object, kwargs: Mapping[str, object]) -> None:
    from litellm._internal_context import mirrored_call

    remaining: Final = without(kwargs, "stream")
    with mirrored_call():
        response: Final = await core.acompletion(
            model=silent_model, messages=messages, stream=bool(kwargs.get("stream", False)), **remaining
        )
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

        if not isinstance(response, CustomStreamWrapper):
            return
        async for _ in response:
            pass


async def _silent_async(core: EndpointCore, silent_model: str, messages: object, kwargs: Mapping[str, object]) -> None:
    try:
        silent: Final = _silent_kwargs(kwargs)
        as_dict_metadata: Final = silent["metadata"]
        if isinstance(as_dict_metadata, dict):
            as_dict_metadata["model_group"] = silent_model
        await _run_silent(core, silent_model, copy.deepcopy(messages), silent)
    except Exception:  # noqa: BLE001, S110  # a silent experiment never fails the primary call
        pass


def _silent_thread(core: EndpointCore, silent_model: str, messages: object, kwargs: Mapping[str, object]) -> None:
    try:
        silent: Final = _silent_kwargs(kwargs)
        metadata: Final = silent["metadata"]
        if isinstance(metadata, dict):
            metadata["model_group"] = silent_model
        loop: Final = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:

            async def run() -> None:
                await _run_silent(core, silent_model, copy.deepcopy(messages), silent)
                pending: Final = asyncio.all_tasks()
                current: Final = asyncio.current_task()
                if current is not None:
                    pending.discard(current)
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            loop.run_until_complete(run())
        finally:
            loop.close()
    except Exception:  # noqa: BLE001, S110  # a silent experiment never fails the primary call
        pass


def start_silent_experiments(
    core: EndpointCore, plan: Plan, silent_model: object, messages: object, kwargs: Mapping[str, object]
) -> None:
    """Mirror the call to each silent model in the background: a task on the async path, a daemon
    thread on the sync one."""
    for target in _silent_targets(silent_model):
        if plan.sync:
            threading.Thread(
                target=_silent_thread, args=(core, target, messages, _snapshot(kwargs)), daemon=True
            ).start()
        else:
            _ = asyncio.create_task(
                _silent_async(core, target, messages, _snapshot(kwargs))
            )  # fire and forget, as the Python router


# --- the endpoints ----------------------------------------------------------------------------

_KEEPS_CLIENT: Final = frozenset(
    {
        "acreate_realtime_client_secret",
        "arealtime_calls",
        "acreate_realtime_transcription_session",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
    }
)
_KEEPS_PROVIDER_AND_CLIENT: Final = frozenset({"afile_delete", "afile_content"})
_RESPONSE_ID_ENDPOINTS: Final = frozenset(
    {"aget_responses", "acancel_responses", "acompact_responses", "adelete_responses", "alist_input_items"}
)
_CONTAINER_ENDPOINTS: Final = frozenset(
    {"acreate_container", "alist_containers", "aretrieve_container", "adelete_container", *_CONTAINER_FILE_ROUTED}
)
_VECTOR_STORE_ENDPOINTS: Final = frozenset(
    {
        *(f"avector_store_{name}" for name in ("search", "create", "retrieve", "list", "update", "delete")),
        *(f"avector_store_file_{name}" for name in ("create", "list", "retrieve", "content", "update", "delete")),
    }
)
_INTERACTION_ENDPOINTS: Final = frozenset(
    {"acreate_interaction", "aget_interaction", "adelete_interaction", "acancel_interaction"}
)
_MISSING: Final = object()


def pinned_video_deployment(plan: Plan, request: Mapping[str, object]) -> Mapping[str, object]:
    """`_video_call_pin`: the deployment a video id names, for a call on that video only."""
    from litellm.types.videos.utils import VIDEO_ID_CALL_TYPES, decode_video_id_with_provider

    video_id: Final = request.get("video_id")
    if plan.endpoint not in VIDEO_ID_CALL_TYPES or not isinstance(video_id, str):
        return {}
    deployment_id: Final = decode_video_id_with_provider(video_id).get("deployment_id")
    return {"pinned_deployment_id": deployment_id} if deployment_id else {}


def pinned_request_deployment(plan: Plan, request: Mapping[str, object]) -> Mapping[str, object]:
    """The deployment a call names because the upstream object it reaches lives on that deployment's account:
    a vector store file, or a realtime call from its client secret to the sideband that meters it."""
    deployment_id: Final = request.get(PINNED_DEPLOYMENT_KEY)
    pins: Final = plan.endpoint.startswith("avector_store_file_") or plan.endpoint in _PINNABLE_REALTIME_ENDPOINTS
    if not pins or not isinstance(deployment_id, str) or not deployment_id:
        return {}
    return {"pinned_deployment_id": deployment_id}


async def _await(value: object) -> object:
    """``await value``, raising the TypeError Python raises for a value that is not awaitable."""
    return await value  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # deliberately awaited as the Python router does


def _missing_model() -> TypeError:
    return TypeError("_ageneric_api_call_with_fallbacks() missing 1 required positional argument: 'model'")


class RustEndpoints:
    """The public endpoint methods of one Rust core, beyond the routed call loop the core drives."""

    def __init__(self, core: EndpointCore, config: "RouterConfig") -> None:
        from litellm.litellm_core_utils.request_timeout_resolver import get_configured_request_timeout
        from litellm.router_utils.request_priority import InvalidPriority, parse_default_priority

        self._core: Final = core
        self.counters: Final = Counters()
        explicit: Final = config.get("timeout")
        self._explicit_timeout: Final = explicit
        self._request_timeout: Final = get_configured_request_timeout() if explicit is not None else None
        self._stream_timeout: Final = config.get("stream_timeout")
        # apply() flips it after construction, as on the Python core
        self._cache_responses: bool = bool(config.get("cache_responses"))
        # These three are assigned by apply() after construction, as on the Python core.
        tools: Final = list(_as_items(config.get("search_tools")))
        self._search_tools: list[object] = tools  # mutable-ok: the router's live list
        self._guardrails: list[object] = list(_as_items(config.get("guardrail_list")))  # mutable-ok: same
        parsed: Final = parse_default_priority(config.get("default_priority"))
        if isinstance(parsed, InvalidPriority):
            from litellm._logging import verbose_router_logger

            verbose_router_logger.warning(
                "router_settings.default_priority is ignored, no request is queued by default: %s",
                parsed.message,
            )
        # apply() assigns it after construction, kept as given, as the Python core's attribute is.
        self._default_priority: int | None = None if isinstance(parsed, InvalidPriority) else parsed
        self._polling_interval: Final = config.get("polling_interval")
        self._caching_groups: Final = config.get("caching_groups")
        self._default_max_parallel_requests: object = config.get("default_max_parallel_requests")
        self._scheduler: object = None
        self._queue_router: DynamicQueueRouter | None = None

    @property
    def cache_responses(self) -> bool:
        return self._cache_responses

    def set_cache_responses(self, value: bool) -> None:
        """``cache_responses`` assigned after construction (the proxy turns it on once its cache
        exists): later calls pass ``caching=value``, as the Python core's flag does."""
        self._cache_responses = value

    def assign_setting(self, name: str, value: object) -> None:
        """``search_tools``, ``guardrail_list``, ``default_max_parallel_requests`` or
        ``default_priority`` assigned after construction, kept as given: later searches, guardrail
        picks, slot limits and queued calls read it, as the Python core's attributes are read."""
        if name == "search_tools":
            self._search_tools = value  # pyright: ignore[reportAttributeAccessIssue]  # stored as given, as the Python core stores it
        elif name == "guardrail_list":
            self._guardrails = value  # pyright: ignore[reportAttributeAccessIssue]  # same
        elif name == "default_max_parallel_requests":
            self._default_max_parallel_requests = value
        elif name == "default_priority":
            self._default_priority = value  # pyright: ignore[reportAttributeAccessIssue]  # stored as given, as the Python core stores it
        else:
            raise ValueError(f"not an endpoint setting: {name}")

    @property
    def default_max_parallel_requests(self) -> object:
        """The setting as given: ``settings()`` reports it and the slot limits read it."""
        return self._default_max_parallel_requests

    @property
    def search_tools(self) -> list[object]:  # mutable-ok: the router's live list, as the Python router reports it
        return self._search_tools

    @property
    def guardrail_list(self) -> list[object]:  # mutable-ok: same
        return self._guardrails

    @staticmethod
    def prepare_host(config: "RouterConfig", host: "PythonHost") -> None:
        """`cache_responses` sets the process cache, unless one is set already (the proxy's)."""
        if not config.get("cache_responses") or host.global_cache() is not None:
            return
        from litellm.caching.caching import Cache

        redis_url: Final = config.get("redis_url")
        redis_host: Final = config.get("redis_host")
        redis_port: Final = config.get("redis_port")
        cache_config: Final[dict[str, object]] = {}  # mutable-ok: the request kwargs the Python router mutates in place
        cache_type: str = "local"  # rebind-ok: redis when the router is given one
        if redis_url is not None or (redis_host is not None and redis_port is not None):
            cache_type = "redis"  # rebind-ok: rebound as the Python router rebinds it
            if redis_url is not None:
                cache_config["url"] = redis_url
            if redis_host is not None:
                cache_config["host"] = redis_host
            if redis_port is not None:
                cache_config["port"] = str(redis_port)
            if config.get("redis_password") is not None:
                cache_config["password"] = config.get("redis_password")
            if config.get("redis_db") is not None:
                cache_config["db"] = str(config.get("redis_db"))
            cache_config.update(as_dict(config.get("cache_kwargs")))
        host.set_global_cache(Cache(type=cache_type, **cache_config))  # pyright: ignore[reportArgumentType]  # the Python router's cache config

    def shaping(self, resolved: "Resolved") -> Shaping:
        return Shaping(
            default_litellm_params=self.default_litellm_params(resolved),
            timeout=resolved.timeout,
            explicit_timeout=self._explicit_timeout,
            request_timeout=self._request_timeout,
            stream_timeout=self._stream_timeout,
            cache_responses=self._cache_responses,
            host=self._core.host,
        )

    def default_litellm_params(self, resolved: "Resolved") -> Mapping[str, object]:
        """The defaults the Python constructor completes before any call: the router ``timeout``
        argument, no client retries, and the caching groups in the default metadata."""
        configured: Final = resolved.default_litellm_params
        metadata: Final = configured.get("metadata")
        return MappingProxyType(
            {
                "timeout": self._explicit_timeout,
                "max_retries": 0,
                **configured,
                "metadata": {
                    **(as_dict(metadata) if isinstance(metadata, Mapping) else {}),  # pyright: ignore[reportUnknownArgumentType]  # the configured metadata
                    "caching_groups": self._caching_groups,
                },
            }
        )

    def prepare(
        self, plan: Plan, request: Mapping[str, object], model: str
    ) -> dict[str, object]:  # mutable-ok: the call's kwargs
        return prepare_request(plan, request, model, self._core.resolved.model_group_alias)

    # -- host and registry ---------------------------------------------------------------------

    def _invoke(self, op: str) -> Callable[..., object]:
        return self._core.host.invoke(op)

    async def _direct(self, op: str, kwargs: Mapping[str, object]) -> object:
        return await _await(self._invoke(op)(**kwargs))

    def _group(self, name: str) -> list[Mapping[str, object]]:  # mutable-ok: a fresh list
        """`_core_get_model_list(model_name=name)`: the deployments of the group ``name``."""
        records: Final = self._core.served_deployments()
        return [record for record in (as_dict(r) for r in records) if record.get("model_name") == name]

    def _is_model_group(self, name: str) -> bool:
        """`_core_get_model_list(model_name=name)`: an alias, a routing group or a wildcard counts."""
        return bool(self._core.group_deployments(name))

    # -- members ------------------------------------------------------------------------------

    def member(self, name: str) -> Callable[..., object] | None:
        """The public endpoint ``name``, bound to this core, or None when the core has none."""
        if name in _UNBRANCHED:
            return _answers_none
        if name in _MANAGED_AGENTS:
            return self._managed_agents(name)
        if name in _SYNC_VECTOR_STORE_FILES:
            return self._sync_vector_store_files(name)
        if name == "create_interaction":
            return self._factory("create_interaction", "interactions.create")
        if name in _DIRECT_ENDPOINTS:
            direct: Final[Callable[..., object]] = getattr(self, name)  # pyright: ignore[reportAny]  # one of this class's own endpoint methods
            return direct
        if name == "responses":
            return self._sync_factory(name, PLANS["responses"])
        plan: Final = generic_plan(name)
        if plan is None or name in PLANS:
            return None
        if plan.sync:
            return self._sync_factory(name, plan)
        return self._factory(name, plan.host_op)

    # -- the factory wrappers ------------------------------------------------------------------

    def _factory(self, name: str, host_op: str) -> Callable[..., Awaitable[object]]:
        async def async_wrapper(
            custom_llm_provider: str | None = None,
            client: object = None,
            **kwargs: object,  # kwargs-ok: the endpoint's request
        ) -> object:
            return await self._wrapped(name, host_op, custom_llm_provider, client, dict(kwargs))

        async_wrapper.__name__ = name
        return async_wrapper

    async def _wrapped(
        self,
        name: str,
        host_op: str,
        custom_llm_provider: str | None,
        client: object,
        kwargs: dict[str, object],  # mutable-ok: the wrapper's own kwargs
    ) -> object:
        listed: Final = generic_plan(name)
        # The endpoint's own plan, unless the wrapper calls another litellm function for it
        # (``avector_store_create`` without a model calls ``vector_stores.main.acreate``).
        plan: Final = listed if listed is not None and listed.host_op == host_op else _generic(name, host_op)
        if name in _CONTAINER_ENDPOINTS:
            return await self._containers(plan, custom_llm_provider, kwargs)
        if name in _RESPONSE_ID_ENDPOINTS:
            from litellm.responses.utils import ResponsesAPIRequestUtils

            model_id: Final = ResponsesAPIRequestUtils.get_model_id_from_response_id(kwargs.get("response_id"))  # pyright: ignore[reportArgumentType]  # any id the caller sends
            if model_id is not None:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "model"
                ] = model_id
            return await self._ageneric(plan, kwargs)
        if name in _VECTOR_STORE_ENDPOINTS:
            return await self._vector_stores(name, plan, custom_llm_provider, kwargs)
        if name in _INTERACTION_ENDPOINTS or name == "create_interaction":
            return await self._interactions(plan, custom_llm_provider, kwargs)
        if name in _KEEPS_CLIENT:
            return await self._ageneric(plan, {**kwargs, "client": client})
        if name in _KEEPS_PROVIDER_AND_CLIENT:
            return await self._ageneric(plan, {**kwargs, "custom_llm_provider": custom_llm_provider, "client": client})
        if name == "allm_passthrough_route":
            if client:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "client"
                ] = client
            return await self._ageneric(plan, kwargs, passthrough=True, keep_filter_refusal=True)
        return await self._ageneric(plan, kwargs)

    async def generic(self, plan: Plan, request: Mapping[str, object]) -> object:
        """A dispatched generic endpoint called with its whole request (the wrapper's
        ``custom_llm_provider`` and ``client`` are consumed by the wrapper)."""
        kwargs: Final = without(request, "custom_llm_provider", "client")
        return await self._ageneric(plan, kwargs)

    async def _ageneric(
        self,
        plan: Plan,
        kwargs: Mapping[str, object],
        *,
        passthrough: bool = False,
        keep_filter_refusal: bool = False,
    ) -> object:
        """`_ageneric_api_call_with_fallbacks`."""
        if "model" not in kwargs:
            raise _missing_model()

        async def passthrough_call(prepared: Mapping[str, object], name: str) -> object:
            sent: Final = without(prepared, *ROUTING_KEYS)
            return await self._direct(plan.host_op, {"model": name, **sent})

        return await self._core.drive(
            plan,
            kwargs,
            {"keep_callback_filter_refusal": True} if keep_filter_refusal else None,
            passthrough=passthrough_call if passthrough else None,
        )

    def _sync_factory(self, name: str, plan: Plan) -> Callable[..., object]:
        is_vector_store: Final = name.startswith("vector_store_")
        attempts: Final = _SINGLE_ATTEMPT if plan.single_attempt else None

        def sync_wrapper(
            custom_llm_provider: str | None = None,
            client: object = None,
            **kwargs: object,  # kwargs-ok: the endpoint's request
        ) -> object:
            if not is_vector_store:
                if "model" not in kwargs:
                    raise TypeError(
                        "_generic_api_call_with_fallbacks() missing 1 required positional argument: 'model'"
                    )
                return self._core.call_sync(plan, kwargs, attempts)
            provider_kwargs: dict[  # mutable-ok: the request kwargs the Python router mutates in place  # rebind-ok: rebound as the Python router rebinds it
                str, object
            ] = (
                {**kwargs, "custom_llm_provider": custom_llm_provider}
                if custom_llm_provider and "custom_llm_provider" not in kwargs
                else dict(kwargs)
            )
            if name == "vector_store_search":
                provider_kwargs = {  # rebind-ok: rebound as the Python router rebinds it
                    **provider_kwargs,
                    "_direct_vector_store_embedding_executor": self._embedding_executor(kwargs),
                }
            if provider_kwargs.get("model"):
                return self._core.call_sync(plan, provider_kwargs, attempts)
            if name == "vector_store_search":
                return self._invoke(plan.host_op)(**{**provider_kwargs, "router": self._core.public})
            return self._invoke(plan.host_op)(**provider_kwargs)

        sync_wrapper.__name__ = name
        return sync_wrapper

    def _embedding_executor(self, kwargs: Mapping[str, object]) -> object:
        from litellm.llms.base_llm.vector_store.transformation import (
            RouterVectorStoreEmbeddingExecutor,
            vector_store_request_metadata,
        )

        return RouterVectorStoreEmbeddingExecutor(
            router=self._core.router,  # pyright: ignore[reportArgumentType]  # the router serves aembedding
            metadata=vector_store_request_metadata(kwargs),
        )

    async def _containers(
        self,
        plan: Plan,
        custom_llm_provider: str | None,
        kwargs: dict[str, object],  # mutable-ok: the request kwargs the Python router mutates in place
    ) -> object:
        """`_init_containers_api_endpoints`."""
        from litellm.responses.utils import ResponsesAPIRequestUtils

        if custom_llm_provider and "custom_llm_provider" not in kwargs:
            kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                "custom_llm_provider"
            ] = custom_llm_provider
        container_id: Final = kwargs.get("container_id")
        forwarded: Final = kwargs.get("model_id")
        if isinstance(container_id, str):
            decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
            original_id: Final = decoded.get("response_id", container_id)
            if original_id != container_id:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "container_id"
                ] = original_id
            decoded_provider: Final = decoded.get("custom_llm_provider")
            if decoded_provider and kwargs.get("custom_llm_provider") == "openai":
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "custom_llm_provider"
                ] = decoded_provider
            model_id: Final = decoded.get("model_id") or (
                forwarded.strip() if isinstance(forwarded, str) and forwarded.strip() else None
            )
            if model_id:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "model"
                ] = model_id
                return await self._ageneric(plan, kwargs)
        requested: Final = kwargs.get("model")
        if isinstance(requested, str) and requested.strip():
            return await self._ageneric(plan, kwargs, passthrough=True)
        return await self._direct(plan.host_op, kwargs)

    async def _vector_stores(
        self,
        name: str,
        plan: Plan,
        custom_llm_provider: str | None,
        kwargs: dict[str, object],  # mutable-ok: see _wrapped
    ) -> object:
        """`_init_vector_store_api_endpoints`."""
        if name == "avector_store_search":
            kwargs = {  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                **kwargs,
                "_direct_vector_store_embedding_executor": self._embedding_executor(kwargs),
            }
        if custom_llm_provider and "custom_llm_provider" not in kwargs:
            kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                "custom_llm_provider"
            ] = custom_llm_provider
        if kwargs.get("model"):
            return await self._ageneric(plan, kwargs)
        if name == "avector_store_search":
            return await self._direct(plan.host_op, {**kwargs, "router": self._core.public})
        return await self._direct(plan.host_op, kwargs)

    async def _interactions(
        self,
        plan: Plan,
        custom_llm_provider: str | None,
        kwargs: dict[str, object],  # mutable-ok: the request kwargs the Python router mutates in place
    ) -> object:
        """`_init_interactions_api_endpoints`."""
        if custom_llm_provider and "custom_llm_provider" not in kwargs:
            kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                "custom_llm_provider"
            ] = custom_llm_provider
        if "custom_llm_provider" not in kwargs:
            kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                "custom_llm_provider"
            ] = "gemini"
        if kwargs.get("agent") and kwargs.get("model") == kwargs.get("agent"):
            kwargs["model"] = (  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                None
            )
        if kwargs.get("model"):
            return await self._ageneric(plan, kwargs)
        return await self._direct(plan.host_op, kwargs)

    def _managed_agents(self, name: str) -> Callable[..., object]:
        op: Final = _MANAGED_AGENTS[name]

        def prepared(
            custom_llm_provider: str | None,
            kwargs: dict[str, object],  # mutable-ok: the request kwargs the Python router mutates in place
        ) -> dict[str, object]:  # mutable-ok: the call's kwargs
            if custom_llm_provider and "custom_llm_provider" not in kwargs:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "custom_llm_provider"
                ] = custom_llm_provider
            if "custom_llm_provider" not in kwargs:
                kwargs[  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                    "custom_llm_provider"
                ] = "gemini"
            return kwargs

        if name.startswith("a"):

            async def managed_agents_wrapper(
                custom_llm_provider: str | None = None,
                client: object = None,
                **kwargs: object,  # kwargs-ok: the request
            ) -> object:
                return await self._direct(op, prepared(custom_llm_provider, dict(kwargs)))

            return managed_agents_wrapper

        def managed_agents_sync_wrapper(
            custom_llm_provider: str | None = None,
            client: object = None,
            **kwargs: object,  # kwargs-ok: the request
        ) -> object:
            return self._invoke(op)(**prepared(custom_llm_provider, dict(kwargs)))

        return managed_agents_sync_wrapper

    def _sync_vector_store_files(self, name: str) -> Callable[..., object]:
        op: Final = _SYNC_VECTOR_STORE_FILES[name]

        def vector_store_file_sync_wrapper(
            custom_llm_provider: str | None = None,
            client: object = None,
            **kwargs: object,  # kwargs-ok: the request
        ) -> object:
            return self._invoke(op)(custom_llm_provider=custom_llm_provider, client=client, **kwargs)

        return vector_store_file_sync_wrapper

    # -- completions, priority and prompt management ----------------------------------------

    def _drops_params(self, model: str, kwargs: Mapping[str, object]) -> bool:
        from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
        from litellm.router_utils.request_priority import request_drops_params

        def deployment_params() -> tuple[Mapping[str, object], ...]:
            names: Final = {as_dict(r).get("model_name") for r in self._core.handle.deployments()}
            pinned: Final = (
                self._core.handle.deployment(model) if model not in names and isinstance(model, str) else None  # pyright: ignore[reportUnnecessaryIsInstance]  # a caller's value, typed for the common case
            )
            if pinned is not None:
                return (as_dict(as_dict(pinned).get("litellm_params")),)
            if kwargs.get("specific_deployment") is True:
                candidates = [  # rebind-ok: rebound as the Python router rebinds it
                    as_dict(r)
                    for r in self._core.handle.deployments()
                    if as_dict(as_dict(r).get("litellm_params")).get("model") == model
                ]
            else:
                # `_core_get_model_list`: an alias's target, a routing group's members and a
                # wildcard's deployments list here too.
                candidates = [  # rebind-ok: rebound as the Python router rebinds it
                    as_dict(record)
                    for record in self._core.registry().deployments(model, team_id=get_request_team_id(kwargs)) or ()
                ]
            return tuple(as_dict(candidate.get("litellm_params")) for candidate in candidates)

        return request_drops_params(
            kwargs,
            self._core.resolved.default_litellm_params,
            deployment_params(),
        )

    def _split_priority(
        self, model: str, kwargs: Mapping[str, object]
    ) -> tuple[int | None, dict[str, object]]:  # mutable-ok: the call's kwargs
        """`_core_split_request_priority`."""
        from litellm.router_utils.request_priority import InvalidPriority, priority_error, resolve_request_priority

        priority: Final = resolve_request_priority(
            requested=kwargs.get("priority"),
            default_priority=self._default_priority,
            drops_params=lambda: self._drops_params(model=model, kwargs=kwargs),
        )
        if isinstance(priority, InvalidPriority):
            raise priority_error(model=model, message=priority.message)
        return priority, without(kwargs, "priority")

    def priority_header_update(
        self, model: str, kwargs: Mapping[str, object], header: str | None
    ) -> Mapping[str, int | str]:
        from litellm.router_utils.request_priority import priority_header_fields

        return priority_header_fields(header, drops_params=lambda: self._drops_params(model=model, kwargs=kwargs))

    def set_scheduler(self, scheduler: object) -> None:
        """``router.scheduler = ...``, which the next prioritized call waits on."""
        self._scheduler = scheduler

    def delete_scheduler(self) -> None:
        """``del router.scheduler``: a prioritized call raises from then on, as on the Python core."""
        self._scheduler = _NO_SCHEDULER

    def _get_scheduler(self) -> object:
        if self._scheduler is _NO_SCHEDULER:
            raise AttributeError("'RustCore' object has no attribute 'scheduler'", name="scheduler")
        if self._scheduler is None:
            from litellm.scheduler import Scheduler

            self._scheduler = Scheduler(
                polling_interval=self._polling_interval,  # pyright: ignore[reportArgumentType]  # as configured
                redis_cache=self._core.routing_cache.redis_cache,
            )
        return self._scheduler

    async def _schedule(
        self, model: str, priority: int, run: Callable[[], Awaitable[object]], request: Mapping[str, object]
    ) -> object:
        """`_schedule_factory`: wait for the scheduler's turn, run, mark the response."""
        from litellm.litellm_core_utils.hidden_params import get_hidden_params
        from litellm.scheduler import FlowItem, Scheduler

        scheduler: Final = self._get_scheduler()
        assert isinstance(scheduler, Scheduler)

        async def healthy_deployments() -> Sequence[object]:
            try:
                healthy: Final = await self._core.select(model, dict(request), kind="healthy")
            except Exception:  # noqa: BLE001  # `_async_get_healthy_deployments` lists none on any lookup failure
                # It lists none while every deployment cools down, or for a group it cannot look up:
                # the request keeps its place in the queue, and the call itself raises the error.
                return []
            return list(healthy) if isinstance(healthy, Sequence) else [healthy]

        await scheduler.wait_for_turn(
            request=FlowItem(priority=priority, request_id=str(uuid.uuid4()), model_name=model),
            timeout=self._core.resolved.timeout,  # pyright: ignore[reportArgumentType]  # the router timeout
            get_healthy_deployments=healthy_deployments,
        )
        try:
            response: Final = await run()
        except Exception as error:
            setattr(error, "priority", priority)  # noqa: B010  # the Python router stamps the same attribute
            raise
        hidden: Final = get_hidden_params(response)
        if hidden is not None:
            headers: Final = hidden.setdefault("additional_headers", {})
            if isinstance(headers, dict):
                headers.update({"x-litellm-request-prioritization-used": True})  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
        return response

    async def acompletion(self, request: Mapping[str, object]) -> object:
        model: Final = request.get("model")
        if model is None and "model" in request:
            return await self._core.drive(PLANS["acompletion"], request)
        if "model" not in request:
            raise TypeError("acompletion() needs a model name")
        if not isinstance(model, str):
            _ = self._core.routed_name(model)
        kwargs: Final = {**request, "stream": request.get("stream", False)}
        start_time: Final = time.time()
        response: Final = await self._routed_acompletion(model, kwargs)  # pyright: ignore[reportArgumentType]  # the name as given
        self._core.service_logged("acompletion", start_time, time.time(), kwargs)
        return response

    async def _routed_acompletion(self, model: str, kwargs: Mapping[str, object]) -> object:
        plan: Final = PLANS["acompletion"]
        priority, rest = self._split_priority(model, kwargs)
        from litellm.router_rust.invoke.prompt_management import (
            is_prompt_management_model,
            prompt_management_acompletion,
        )

        if is_prompt_management_model(self._core, model):
            prepared: Final = self.prepare(plan, rest, model)
            messages: Final = rest.get("messages")

            def factory() -> Awaitable[object]:
                return prompt_management_acompletion(self._core, model, messages, prepared)

            return await self._prioritized(model, priority, factory, prepared)
        return await self._prioritized(model, priority, lambda: self._core.drive(plan, rest), rest)

    def _dynamic_queue(self) -> DynamicQueueRouter | None:
        settings: Final = self._core.resolved.dynamic_queue
        if settings is None:
            return None
        if self._queue_router is None or self._queue_router.settings is not settings:
            self._queue_router = self._core.host.dynamic_queue(settings, lambda: self._core.routing_cache.redis_cache)
        return self._queue_router

    async def _prioritized(
        self, model: str, priority: int | None, run: Callable[[], Awaitable[object]], request: Mapping[str, object]
    ) -> object:
        """The scheduler as ever; once it admits the request, its attempts run bound to this router's per-request
        queue, or to none, so a nested call never waits in another request's queue."""
        queue_router: Final = self._dynamic_queue()
        request_queue: Final = (
            None if queue_router is None or priority is None else queue_router.request(priority, str(uuid.uuid4()))
        )

        async def queued() -> object:
            with bound_request_queue(request_queue):
                return await run()

        return await queued() if priority is None else await self._schedule(model, priority, queued, request)

    async def atext_completion(self, request: Mapping[str, object]) -> object:
        model: Final = request.get("model")
        if model is None and "model" in request:
            return await self._core.drive(PLANS["atext_completion"], request)
        if "model" not in request:
            raise TypeError("atext_completion() needs a model name")
        if not isinstance(model, str):
            _ = self._core.routed_name(model)
        kwargs: Final = without(request, "is_retry", "is_fallback", "is_async")
        plan: Final = PLANS["atext_completion"]
        priority, rest = self._split_priority(model, kwargs)  # pyright: ignore[reportArgumentType]  # the name as given
        if priority is None:
            return await self._core.drive(plan, rest)
        return await self._schedule(model, priority, lambda: self._core.drive(plan, rest), rest)  # pyright: ignore[reportArgumentType]  # see above

    async def schedule_acompletion(
        self,
        model: str,
        messages: object,
        priority: int | None = None,
        stream: bool = False,
        **kwargs: object,  # kwargs-ok: the request
    ) -> object:
        from litellm.router_utils.request_priority import priority_error, unqueueable_priority_message

        queued, _ = self._split_priority(model, {**kwargs, "priority": priority})
        if queued is None:
            raise priority_error(model=model, message=unqueueable_priority_message(priority))
        return await self._core.acompletion(model=model, messages=messages, stream=stream, priority=queued, **kwargs)

    # -- batch completions -------------------------------------------------------------------

    async def _no_exceptions(self, **kwargs: object) -> object:  # kwargs-ok: the request
        try:
            return await self._core.acompletion(**kwargs)
        except Exception as error:  # noqa: BLE001  # returned in place, as the Python router does
            return error

    async def abatch_completion(
        self,
        models: list[str],  # mutable-ok: the request kwargs the Python router mutates in place
        messages: object,
        **kwargs: object,  # kwargs-ok: the endpoint's open request
    ) -> object:
        if isinstance(messages, list) and all(isinstance(m, dict) for m in messages):  # pyright: ignore[reportUnknownVariableType]  # checked item by item
            return await asyncio.gather(
                *(self._no_exceptions(model=model, messages=messages, **kwargs) for model in models)  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
            )
        if isinstance(messages, list) and all(isinstance(m, list) for m in messages):  # pyright: ignore[reportUnknownVariableType]  # same
            rows: Final[list[object]] = list(messages)  # pyright: ignore[reportUnknownArgumentType]  # same  # mutable-ok: the request kwargs the Python router mutates in place

            async def indexed(model: str, message: object, idx: int) -> tuple[object, int]:
                return await self._no_exceptions(model=model, messages=message, **kwargs), idx

            responses: Final = await asyncio.gather(
                *(
                    indexed(model, message, idx) for idx, message in enumerate(rows) for model in models
                )  # comprehension-ok: a flat walk of nested rows
            )
            final: Final[list[list[object]]] = [  # mutable-ok: the request kwargs the Python router mutates in place
                [] for _ in rows
            ]
            for response, idx in responses:
                final[idx].append(response)
            return final
        return None

    async def abatch_completion_one_model_multiple_requests(
        self,
        model: str,
        messages: list[object],  # mutable-ok: the request kwargs the Python router mutates in place
        **kwargs: object,  # kwargs-ok: the endpoint's open request
    ) -> object:
        return await asyncio.gather(*(self._no_exceptions(model=model, messages=m, **kwargs) for m in messages))

    async def abatch_completion_fastest_response(
        self,
        model: str,
        messages: object,
        stream: bool = False,
        **kwargs: object,  # kwargs-ok: the request
    ) -> object:
        from litellm.exceptions import BadRequestError
        from litellm.litellm_core_utils.hidden_params import get_hidden_params
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.types.utils import ModelResponse

        models: Final = [m.strip() for m in model.split(",")]

        async def no_exceptions(model_name: str) -> object:
            try:
                return await self._core.acompletion(model=model_name, messages=messages, stream=stream, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001  # see _no_exceptions
                return error

        tasks: Final = tuple(asyncio.create_task(no_exceptions(m)) for m in models)
        pending: set[  # mutable-ok: the request kwargs the Python router mutates in place  # rebind-ok: rebound as the Python router rebinds it
            asyncio.Task[object]
        ] = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                result = task.result()
                if isinstance(result, (ModelResponse, CustomStreamWrapper)):
                    for other in pending:
                        other.cancel()
                    hidden = get_hidden_params(result)
                    if hidden is not None:
                        hidden["fastest_response_batch_completion"] = True
                    return result
        client_errors: Final = tuple(
            result for result in (task.result() for task in tasks) if isinstance(result, BadRequestError)
        )
        if tasks and len(client_errors) == len(tasks):
            raise client_errors[0]
        raise Exception("All tasks failed")  # noqa: TRY002  # the Python router raises a bare Exception

    # -- moderation, text completion and adapter --------------------------------------------

    async def amoderation(self, request: Mapping[str, object]) -> object:
        """`_pass_through_moderation_endpoint_factory`: one pick when the model is a group."""
        kwargs: Final = without(request, "custom_llm_provider", "client")
        plan: Final = PLANS["amoderation"]
        model: Final = kwargs.get("model", "")
        if not isinstance(model, str):
            _ = self._core.routed_name(model)
        if model and isinstance(model, str) and self._is_model_group(model):
            return await self._core.drive(plan, kwargs, _SINGLE_ATTEMPT)
        prepared: Final = prepare_request(plan, kwargs, str(model), self._core.resolved.model_group_alias)
        return await self._direct("amoderation", prepared)

    async def aadapter_completion(
        self,
        adapter_id: str,
        model: str,
        is_retry: bool | None = False,
        is_fallback: bool | None = False,
        is_async: bool | None = False,
        **kwargs: object,  # kwargs-ok: the request
    ) -> object:
        return await self._core.drive(
            PLANS["aadapter_completion"], {**kwargs, "model": model, "adapter_id": adapter_id}
        )

    # -- files, batches and vector stores ---------------------------------------------------

    async def acreate_batch(self, model: str, **kwargs: object) -> object:  # kwargs-ok: the request
        return await self._core.drive(PLANS["acreate_batch"], {**kwargs, "model": model})

    async def acancel_batch(self, model: str, **kwargs: object) -> object:  # kwargs-ok: the request
        return await self._core.drive(PLANS["acancel_batch"], {**kwargs, "model": model})

    async def avector_store_create(self, model: str | None, **kwargs: object) -> object:  # kwargs-ok: the request
        if model is None:
            return await self._factory("avector_store_create", "vector_stores.main.acreate")(**kwargs)
        return await self._core.drive(PLANS["avector_store_create"], {**kwargs, "model": model}, _SINGLE_ATTEMPT)

    async def aretrieve_batch(self, model: str | None = None, **kwargs: object) -> object:  # kwargs-ok: the request
        """Ask every deployment of the group (or of the router) for the batch."""
        from litellm.litellm_core_utils.core_helpers import (
            safe_deep_copy,  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
        )
        from litellm.types.utils import LiteLLMBatch

        shaping: Final = self._core.shaping
        metadata_variable_name: Final = get_router_metadata_variable_name(function_name="aretrieve_batch")
        if model is not None:
            specific: Final = kwargs.pop("specific_deployment", None)
            healthy = await self._core.select(  # rebind-ok: rebound as the Python router rebinds it
                model,
                dict(kwargs),
                kind="healthy",
                specific_deployment=bool(specific) or None,
                messages=_user_message("retrieve-api-fake-text"),
                batch_api=True,
            )
        else:
            healthy = [as_dict(r) for r in self._core.served_deployments()]  # rebind-ok: as Python rebinds it
        errors: Final[list[BaseException]] = []  # mutable-ok: the request kwargs the Python router mutates in place

        async def try_retrieve(deployment: Mapping[str, object]) -> object:
            try:
                data: Final = as_dict(deployment.get("litellm_params"))
                deployment_model: Final = data.get("model")
                provider: object = data.get("custom_llm_provider")  # rebind-ok: inferred when not declared
                if deployment_model is None:
                    raise Exception(f"Model not found in litellm_params for deployment: {deployment}")  # noqa: TRY002  # as the Python router
                if not provider:
                    lookup: Final = self._core.host.invoke("get_llm_provider")
                    _, provider, _, _ = lookup(model=deployment_model)  # rebind-ok: as Python rebinds it
                new_kwargs: Final = safe_deep_copy(dict(kwargs))  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
                update_kwargs_with_deployment(
                    shaping,
                    deployment,
                    new_kwargs,  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                    usage=self._core.router_usage,
                    function_name="aretrieve_batch",
                )
                bucket: Final = metadata_bucket(new_kwargs, metadata_variable_name)  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                if not bucket.get("model_group"):
                    bucket["model_group"] = model or deployment.get("model_name")
                new_kwargs.pop("custom_llm_provider", None)  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values
                data.pop("custom_llm_provider", None)
                return await self._direct("aretrieve_batch", {**data, "custom_llm_provider": provider, **new_kwargs})  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
            except Exception as error:  # noqa: BLE001  # collected; the first one is raised when no deployment has the batch
                errors.append(error)
                return None

        deployments: Final = list(healthy) if isinstance(healthy, Sequence) else [healthy]
        if not deployments:
            raise Exception("No healthy deployments found.")  # noqa: TRY002  # as the Python router
        results: Final = await asyncio.gather(*(try_retrieve(as_dict(d)) for d in deployments), return_exceptions=True)
        for result in results:
            if isinstance(result, LiteLLMBatch):
                return result
        if errors:
            raise errors[0]
        raise Exception(f"Unable to find batch in any model. Received errors - {errors}")  # noqa: TRY002  # as the Python router

    async def alist_batches(self, model: str, **kwargs: object) -> object:  # kwargs-ok: the request
        from litellm.types.utils import LIST_BATCHES_SUPPORTED_PROVIDERS

        deployments: Final = self._group(model)

        async def try_list(deployment: Mapping[str, object]) -> object:
            params: Final = as_dict(deployment.get("litellm_params"))
            blank: Final = blank_request_credentials_over_configured(
                kwargs, params, self._core.shaping.default_litellm_params
            )
            provider: Final = _routed_provider(lambda: _generic_provider(params), deployment, params, kwargs)
            chosen: Final = {} if provider is None else {"custom_llm_provider": provider}
            try:
                return await self._direct("alist_batches", {**params, **without(kwargs, *blank), **chosen})
            except Exception as error:  # noqa: BLE001  # a failing deployment is left out, as the Python router does
                return error if provider is not None and provider not in LIST_BATCHES_SUPPORTED_PROVIDERS else None

        results: Final = await asyncio.gather(*(try_list(d) for d in deployments))
        unsupported: Final = tuple(result for result in results if isinstance(result, Exception))
        if unsupported and len(unsupported) == len(results):
            raise unsupported[0]
        final: Final[dict[str, object]] = {  # mutable-ok: the request kwargs the Python router mutates in place
            "object": "list",
            "data": [],
            "first_id": None,
            "last_id": None,
            "has_more": False,
        }
        data: Final[list[object]] = []  # mutable-ok: the request kwargs the Python router mutates in place
        final["data"] = data
        for result in results:
            if result is None or isinstance(result, Exception):
                continue
            if final["first_id"] is None and hasattr(result, "first_id"):
                final["first_id"] = getattr(result, "first_id")  # noqa: B009  # as the Python router
            final["last_id"] = getattr(result, "last_id")  # noqa: B009  # same
            data.extend(getattr(result, "data"))  # noqa: B009  # same  # pyright: ignore[reportAny]  # litellm's untyped helpers and request values
            if getattr(result, "has_more", False) is True:
                final["has_more"] = True
        return final

    async def acreate_file(self, model: str, **kwargs: object) -> object:  # kwargs-ok: the request
        return await self._core.drive(PLANS["acreate_file"], {**kwargs, "model": model})

    async def create_file_everywhere(self, kwargs: Mapping[str, object], requested: str, specific: object) -> object:
        """`_acreate_file`: create the file on every healthy deployment of the group."""
        from litellm.litellm_core_utils import batch_utils
        from litellm.litellm_core_utils.core_helpers import (
            safe_deep_copy,  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
        )
        from litellm.litellm_core_utils.hidden_params import get_hidden_params
        from litellm.litellm_core_utils.routing_common_utils import (
            add_model_file_id_mappings,  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
        )
        from litellm.llms.openai.common_utils import CreatedOnSomeDeployments, create_may_already_exist
        from litellm.types.utils import LlmProviders

        target_model_names: Final = _TARGET_MODEL_NAMES.validate_python(kwargs.get(_TARGET_MODEL_NAMES_KEY, ()))
        request: Final = without(kwargs, _TARGET_MODEL_NAMES_KEY)
        healthy: Final = await self._core.select(
            requested,
            dict(request),
            kind="healthy",
            specific_deployment=bool(specific) or None,
            messages=_user_message(_PICK_TEXTS["create_file"]),
            batch_upload=is_batch_upload(request),
            batch_api=True,
        )
        deployments: Final = list(healthy) if isinstance(healthy, Sequence) else [healthy]
        routing: Final = await self._target_routing(
            request,
            tuple(target for target in dict.fromkeys(target_model_names) if target != requested),
            deployments,
        )
        ordered_targets: Final = (
            target_model_names if requested in target_model_names else (requested, *target_model_names)
        )

        async def create_for(deployment: Mapping[str, object]) -> object:
            kwargs_copy: Final = safe_deep_copy(dict(request))  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers and request values
            update_kwargs_with_deployment(
                self._core.shaping,
                deployment,
                kwargs_copy,  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                usage=self._core.router_usage,
                function_name="acreate_file",
            )
            data: Final = as_dict(deployment.get("litellm_params"))
            model_name: Final = str(data.get("model"))
            self.counters.total_calls[model_name] += 1
            stripped, provider = self._stripped_model_and_provider(data)
            purpose: Final = request.get("purpose")
            file: object = request.get("file")  # rebind-ok: rewritten for the deployment
            if not file or not purpose:
                raise Exception("file and file_purpose are required for create_file")  # noqa: TRY002  # as the Python router
            replaces: Final = batch_utils.should_replace_model_in_jsonl(
                purpose=purpose,  # pyright: ignore[reportArgumentType]  # the caller's purpose
                passthrough=request.get("passthrough") is True,
            )
            if replaces:
                file = batch_utils.replace_model_in_jsonl(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # an untyped helper  # rebind-ok: rewritten for the deployment
                    file_content=file,  # pyright: ignore[reportArgumentType]  # the caller's file
                    new_model_name=stripped,
                    keep_line_numbers=provider == LlmProviders.VERTEX_AI.value,
                )
                kwargs_copy["file"] = file
            if provider == LlmProviders.LITELLM_PROXY.value:
                served_names: Final = _served_target_names(
                    _deployment_id(deployment),
                    ordered_targets,
                    (requested, stripped),
                    routing.at_reached_order,
                )
                kwargs_copy["extra_body"] = MappingProxyType(
                    {**as_dict(kwargs_copy.get("extra_body")), _TARGET_MODEL_NAMES_KEY: served_names}  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # litellm's untyped helpers and request values
                )
            if "gcs_bucket_name" in data:
                metadata_bucket(kwargs_copy, "litellm_metadata")["gcs_bucket_name"] = data["gcs_bucket_name"]  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
            from litellm.router_rust.invoke.slots import deployment_slot

            with deployment_slot(self._core, deployment, kwargs_copy):  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                response: Final = await self._direct(
                    "acreate_file",
                    {
                        **data,
                        "caching": self._cache_responses,
                        "client": model_client(self._core, PLANS["acreate_file"], deployment, kwargs_copy),  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                        **kwargs_copy,
                        "custom_llm_provider": _routed_provider(lambda: provider, deployment, data, request),
                    },  # pyright: ignore[reportUnknownArgumentType]  # litellm's untyped helpers and request values
                )
            self.counters.success_calls[model_name] += 1
            return response

        outcomes: Final = await asyncio.gather(*(create_for(as_dict(d)) for d in deployments), return_exceptions=True)
        failures: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, BaseException))
        if failures:
            failure: Final = next((each for each in failures if create_may_already_exist(each)), failures[0])
            if len(failures) < len(outcomes):
                raise failure from CreatedOnSomeDeployments(failure)
            raise failure
        responses: Final = [outcome for outcome in outcomes if not isinstance(outcome, BaseException)]
        if len(responses) == 0:
            raise Exception("No healthy deployments found.")  # noqa: TRY002  # as the Python router
        mapping: Final = add_model_file_id_mappings(healthy_deployments=deployments, responses=responses)  # pyright: ignore[reportArgumentType, reportUnknownVariableType]  # deployment records
        returned: Final = responses[0]
        hidden: Final = get_hidden_params(returned)
        if hidden is not None:
            hidden["model_file_id_mapping"] = mapping
            targets_by_proxy_deployment: Final = {
                _deployment_id(as_dict(d)): _served_targets(
                    _deployment_id(as_dict(d)), ordered_targets, requested, routing.at_reached_order
                )
                for d in deployments
                if self._is_litellm_proxy(d)
            }
            hidden[_COVERED_TARGET_MODEL_NAMES_KEY] = _covered_targets(
                routing.own,
                frozenset(_deployment_id(as_dict(d)) for d in deployments),
                targets_by_proxy_deployment,
            )
            hidden[_TARGET_MODEL_NAMES_BY_DEPLOYMENT_KEY] = targets_by_proxy_deployment
        return returned

    def _stripped_model_and_provider(self, params: Mapping[str, object]) -> tuple[str, object]:
        declared: Final = params.get("custom_llm_provider")
        stripped, inferred, _, _ = self._core.host.invoke("get_llm_provider")(
            model=params["model"], custom_llm_provider=declared
        )
        return stripped, declared or inferred

    def _is_litellm_proxy(self, deployment: object) -> bool:
        from litellm.types.utils import LlmProviders

        params: Final = as_dict(as_dict(deployment).get("litellm_params"))
        return self._stripped_model_and_provider(params)[1] == LlmProviders.LITELLM_PROXY.value

    async def _target_routing(
        self, request: Mapping[str, object], targets: Sequence[str], deployments: Sequence[object]
    ) -> _TargetRouting:
        if not targets or is_batch_upload(request) or not any(self._is_litellm_proxy(d) for d in deployments):
            return _NO_TARGET_ROUTING
        own_routing: Final = without(request, _TARGET_ORDER_KEY)
        if _TARGET_ORDER_KEY not in request:
            own: Final = await self._stripped_names_by_target(own_routing, targets)
            return _TargetRouting(own=own, at_reached_order=own)
        own_and_reached: Final = await asyncio.gather(
            self._stripped_names_by_target(own_routing, targets), self._stripped_names_by_target(request, targets)
        )
        return _TargetRouting(own=own_and_reached[0], at_reached_order=own_and_reached[1])

    async def _stripped_names_by_target(
        self, request: Mapping[str, object], targets: Sequence[str]
    ) -> Mapping[str, Mapping[str, str]]:
        served: Final = await asyncio.gather(*(self._stripped_names_by_deployment(t, request) for t in targets))
        return MappingProxyType(dict(zip(targets, served, strict=True)))

    async def _stripped_names_by_deployment(self, target: str, request: Mapping[str, object]) -> Mapping[str, str]:
        try:
            healthy: Final = await self._core.select(
                target,
                dict(request),
                kind="healthy",
                messages=_user_message(_PICK_TEXTS["create_file"]),
                batch_upload=is_batch_upload(request),
            )
        except Exception:  # noqa: BLE001  # a target the router cannot serve now is served by no deployment, as `healthy_deployments` treats it
            return _NO_SERVED_NAMES
        records: Final = healthy if isinstance(healthy, Sequence) else (healthy,)
        return MappingProxyType(
            {
                _deployment_id(record): self._stripped_model_and_provider(as_dict(record.get("litellm_params")))[0]
                for record in records
            }
        )

    # -- search tools -------------------------------------------------------------------------

    async def asearch(
        self,
        custom_llm_provider: str | None = None,
        client: object = None,
        **kwargs: object,  # kwargs-ok: the request
    ) -> object:
        """`_asearch_with_fallbacks`: the search tool name (``search_tool_name``, else ``model``)
        routes as the model; the factory wrapper drops ``custom_llm_provider`` and ``client``."""
        request: Final = dict(kwargs)
        search_tool_name: Final = request.get("search_tool_name", request.get("model"))
        if not search_tool_name:
            raise ValueError("search_tool_name or model parameter is required for search")
        request["model"] = search_tool_name
        return await self._core.drive(PLANS["asearch"], request)

    # -- guardrails ---------------------------------------------------------------------------

    async def aguardrail(
        self,
        guardrail_name: str,
        original_function: Callable[..., Awaitable[object]],
        **kwargs: object,  # kwargs-ok: the request
    ) -> object:
        """Pick one of the guardrails named ``guardrail_name`` (weighted) and run it. A guardrail name
        is no model group, so the router's retries never apply."""
        request: Final = dict(kwargs)
        request.setdefault("litellm_trace_id", str(uuid.uuid4()))
        metadata_bucket(request, "litellm_metadata").update(
            {
                "model_group": guardrail_name,
                "model_group_alias": guardrail_name
                if guardrail_name in self._core.resolved.model_group_alias
                else None,
            }
        )
        verdict: Final = await original_function(**request, selected_guardrail=self.available_guardrail(guardrail_name))
        # `make_call`, `async_function_with_retries` and `async_function_with_fallbacks` stamp the result.
        headed: Final = await self._core.set_response_headers(verdict, guardrail_name, request)
        return add_fallback_headers_to_response(
            response=add_retry_headers_to_response(response=headed, attempted_retries=0, max_retries=None),
            attempted_fallbacks=0,
        )

    def available_guardrail(self, guardrail_name: str) -> object:
        """``_core_get_available_guardrail``: the one guardrail configured under the name, else one of
        them picked by weight (``simple_shuffle``, the name resolved through the alias map)."""
        from litellm.router_strategy.simple_shuffle import simple_shuffle

        candidates: Final = [g for g in self._guardrails if as_dict(g).get("guardrail_name") == guardrail_name]
        if not candidates:
            raise ValueError(f"No guardrail found with name: {guardrail_name}")
        if len(candidates) == 1:
            return candidates[0]
        return simple_shuffle(  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helper
            resolve_model_alias=self._core.resolve_alias,
            healthy_deployments=candidates,  # pyright: ignore[reportArgumentType]  # guardrail configs
            model=guardrail_name,
            request_kwargs=None,
        )

    # -- attempts -----------------------------------------------------------------------------

    def attempt_failed(
        self,
        plan: Plan,
        error: BaseException,
        deployment: Mapping[str, object],
        call: AttemptCall | None,
        requested: str,
    ) -> None:
        from litellm import exceptions as litellm_exceptions
        from litellm.types.router import LiteLLM_Params

        # `_acompletion`'s Timeout branch counts no failure and adds the deployment's timeouts; the
        # sync `_completion` has no such branch.
        timed_out: Final = plan.kind == "chat" and not plan.sync and isinstance(error, litellm_exceptions.Timeout)
        if not timed_out:
            self.counters.failed(plan, call.model_name if call is not None else None, requested)
        elif isinstance(error, litellm_exceptions.Timeout) and self._core.host.dynamic().expose_router_debug_in_errors:
            params: Final = as_dict(deployment.get("litellm_params"))
            try:
                typed: Mapping[str, object] = (  # rebind-ok: rebound as the Python router rebinds it
                    LiteLLM_Params.model_validate(params).model_dump()
                )
            except Exception:  # noqa: BLE001  # the params as configured, when they do not validate
                typed = params  # rebind-ok: rebound as the Python router rebinds it
            error.message += (  # rebind-ok: the request kwargs are shaped in place, as the Python router shapes them
                f"\n\nDeployment Info: request_timeout: {typed.get('request_timeout')}"
                f"\ntimeout: {typed.get('timeout')}"
                f"\nstream_timeout: {typed.get('stream_timeout')}"
            )

    def check_response(self, plan: Plan, response: object, call: AttemptCall) -> None:
        """What the attempt helper checks of a response before it counts it as served."""

    def sync_pre_call_checks(self, plan: Plan, deployment: Mapping[str, object], request: Mapping[str, object]) -> None:
        """`routing_strategy_pre_call_checks` on the sync path: the process callbacks' pre-call checks.
        Sync completion runs them for a group but not for a deployment id."""
        from litellm.integrations.custom_logger import CustomLogger

        if plan.kind == "chat":
            model: Final = str(request.get("model"))
            names: Final = {as_dict(r).get("model_name") for r in self._core.handle.deployments()}
            if model not in names and self._core.handle.deployment(model) is not None:
                return
        for callback in tuple(self._core.routing_callbacks()):
            if isinstance(callback, CustomLogger):
                callback.pre_call_check(dict(deployment))  # pyright: ignore[reportUnknownMemberType]  # litellm's untyped helpers and request values


_SINGLE_ATTEMPT: Final[Mapping[str, object]] = MappingProxyType({"num_retries": 0, "disable_fallbacks": True})


async def _answers_none(*_args: object, **_kwargs: object) -> None:  # kwargs-ok: any request
    """An endpoint the Python router's async wrapper has no branch for."""
    return


def _as_items(value: object) -> list[object]:  # mutable-ok: a fresh list
    return list(value) if isinstance(value, list) else []  # pyright: ignore[reportUnknownArgumentType]  # a config list


if TYPE_CHECKING:
    from litellm.router_config import RouterConfig
    from litellm.router_python_host import PythonHost
    from litellm.router_rust.core import Resolved


__all__ = [
    "PINNED_DEPLOYMENT_KEY",
    "PLANS",
    "ROUTING_KEYS",
    "AttemptCall",
    "Counters",
    "Plan",
    "RustEndpoints",
    "Shaping",
    "arm_compaction_state",
    "attempt_call",
    "clean_realtime_session_deployment",
    "compacted_attempt",
    "endpoint_names",
    "failover_fields",
    "generic_plan",
    "log_refused_call",
    "log_refused_call_sync",
    "pinned_request_deployment",
    "pinned_video_deployment",
    "plan_for",
    "prepare_request",
    "realtime_session_refusal",
    "reports_own_success",
    "selection_endpoint",
    "stamp_error",
    "unrouted_fields",
]
