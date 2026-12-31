import asyncio
import functools
import json
import logging
import math
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, ParamSpec
from urllib.parse import quote, urlparse

import anyio
import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import (
    AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
    BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS,
    JWT_SESSION_KEY_PREFIX,
    OPENAI_AGENTS_AUTOMATION_DELETE_BILLING_TIMEOUT_SECONDS,
    OPENAI_AGENTS_AUTOMATION_REGISTER_RETRY_SECONDS,
    OPENAI_AGENTS_AUTOMATION_SWEEP_INTERVAL_SECONDS,
    OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS,
    USAGE_ONLY_SETTLEMENT_KEY,
)
from litellm.interactions.background_cost_polling import rebuild_logging_obj
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    bind_budget_reservation_to_callbacks,
    proxy_request_headers,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import PassThroughEndpointLoggingResultValues, PassThroughEndpointLoggingTypedDict
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    SETTLES_BACKGROUND_RESPONSE_KWARG,
    BackgroundResponseSettlement,
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import LlmProviders, StandardPassThroughResponseObject, Usage

from .background_response_creator import (
    CREATOR_BILL_DEFERRED,
    NOT_A_SETTLEMENT,
    SETTLED_BEFORE,
    SETTLES_FOR_CALLER,
    BackgroundResponseCreateContext,
    BackgroundResponseCreator,
    BackgroundResponseCreatorStore,
    BackgroundResponseSettlementDecision,
    CreatorLookupFailed,
    PrismaBackgroundResponseCreatorStore,
    SettlesForCreator,
    background_response_creator,
    leaves_the_caller_unbilled,
)
from .background_response_polling import (
    BACKGROUND_RESPONSE_SWEEP_INTERVAL_SECONDS,
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    Fetched,
    PollHeaders,
    is_pollable_response_id,
    poll_request_for_create,
    pollable_at,
    response_url,
    sweep_background_response_polls,
    sweep_periodically,
)
from .background_response_settlement import (
    BackgroundResponseSettlementStore,
    Claimed,
    ClaimedBefore,
    ClaimUnrecorded,
    PrismaBackgroundResponseSettlementStore,
)
from .llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)
from .llm_provider_handlers.assembly_passthrough_logging_handler import (
    AssemblyAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.cohere_passthrough_logging_handler import (
    CoherePassthroughLoggingHandler,
    is_cohere_embed_route,
)
from .llm_provider_handlers.cursor_passthrough_logging_handler import (
    CursorPassthroughLoggingHandler,
)
from .llm_provider_handlers.deepgram_listen_passthrough_logging_handler import (
    DeepgramListenPassthroughLoggingHandler,
)
from .llm_provider_handlers.fal_ai_job_settlement import (
    fal_ai_job_poller,
    fal_ai_job_result_read,
    fal_ai_job_submitted,
    fal_ai_settlement_headers,
    is_fal_ai_job,
)
from .llm_provider_handlers.fal_ai_passthrough_logging_handler import (
    FalAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.gemini_passthrough_logging_handler import (
    GeminiPassthroughLoggingHandler,
)
from .llm_provider_handlers.openai_agents_automation_billing import (
    AgentsAutomationRun,
    CreatedAgentsAutomation,
    InvokedAgentsAutomation,
    OpenAIAgentsAutomationSweep,
    agent_created_automations,
    changed_agents_automation,
    created_agents_automation,
    deleted_agents_automation,
    deleted_agents_automation_call,
    invoked_agents_automation,
)
from .llm_provider_handlers.openai_agents_automation_store import (
    AgentsAutomationCreator,
    AgentsAutomationCreatorStore,
    AgentsAutomationPayer,
    AgentsAutomationRunStore,
    AgentsAutomationWatch,
    AgentsAutomationWatchStore,
    KeyLookup,
    PrismaAgentsAutomationCreatorStore,
    PrismaAgentsAutomationRunStore,
    PrismaAgentsAutomationWatchStore,
)
from .llm_provider_handlers.openai_agents_turn_billing import (
    AgentsApiGet,
    AgentsTurnStart,
    DeferredAgentsRow,
    OpenAIAgentsTurnBiller,
    agents_turn_start_from_response,
    live_agents_api_get,
    openai_agents_sessions_call,
    openai_agents_turn_biller,
    openai_scope_headers,
)
from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    TinyFishPassthroughLoggingHandler,
    is_tinyfish_agent_url,
)
from .llm_provider_handlers.transcribe_passthrough_logging_handler import (
    TRANSCRIBE_CUSTOM_LLM_PROVIDER,
    PassThroughLogDispatch,
    TranscribePassthroughLoggingHandler,
)
from .llm_provider_handlers.vertex_passthrough_logging_handler import (
    DISCOVERY_RANK_URL,
    VertexPassthroughLoggingHandler,
)
from .managed_id_codec import decode as decode_managed_id
from .upstream_usage_headers import has_upstream_reported_usage

if TYPE_CHECKING:
    from .pass_through_endpoints import TeamCallbackWiring

CreatorLoggingWiring = Callable[[BackgroundResponseCreateContext], Awaitable["TeamCallbackWiring | None"]]

cohere_passthrough_logging_handler: Final = CoherePassthroughLoggingHandler()
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_RESPONSE_BODY: Final = TypeAdapter(dict[str, object])


class NormalizedPassThroughLoggingPayload(TypedDict):
    standard_logging_response_object: ReadOnly[PassThroughEndpointLoggingResultValues | None]
    kwargs: ReadOnly[dict[str, object]]


def _upstream_response_id(response_id: str) -> str:
    managed_id: Final = decode_managed_id(response_id)
    return response_id if managed_id is None else managed_id.raw_provider_id


def _tracks_interaction(creator: BackgroundResponseCreator) -> bool:
    return VertexPassthroughLoggingHandler.is_interactions_route(creator.upstream_url)


def _is_finished(creator: BackgroundResponseCreator, response_body: Mapping[str, object]) -> bool:
    from .llm_provider_handlers.openai_passthrough_logging_handler import is_finished_background_response

    if _tracks_interaction(creator):
        return VertexPassthroughLoggingHandler.is_finished_interaction(response_body)
    return is_finished_background_response(response_body)


def _creates_pollable_background(
    custom_llm_provider: str | None,
    method: str,
    url_route: str,
    request_body: Mapping[str, object],
    response_fields: Mapping[str, object],
) -> bool:
    from .llm_provider_handlers.openai_passthrough_logging_handler import OpenAIPassthroughLoggingHandler

    if custom_llm_provider == LlmProviders.OPENAI.value:
        return OpenAIPassthroughLoggingHandler.creates_pollable_background_response(
            method, url_route, request_body, response_fields
        )
    return VertexPassthroughLoggingHandler.interactions_provider(
        url_route, custom_llm_provider
    ) is not None and VertexPassthroughLoggingHandler.creates_pollable_background_interaction(
        method, url_route, request_body, response_fields
    )


def _with_query(url: httpx.URL, query: bytes) -> httpx.URL:
    return url.copy_with(query=query) if query else url


def _deleted_background_id(path: str) -> str | None:
    from .llm_provider_handlers.openai_passthrough_logging_handler import deleted_response_id

    return deleted_response_id(path) or VertexPassthroughLoggingHandler.interaction_id_of_item_route(path)


def _created_model(request_body: Mapping[str, object], response_body: Mapping[str, object]) -> str:
    return next(
        (model for model in (request_body.get("model"), response_body.get("model")) if isinstance(model, str)), ""
    )


def _response_time(response_body: Mapping[str, object], field: str, start_time: datetime) -> datetime | None:
    timestamp: Final = response_body.get(field)
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        return None
    return datetime.fromtimestamp(timestamp, tz=start_time.tzinfo)


def _run_window(response_body: Mapping[str, object], start_time: datetime) -> tuple[datetime, datetime]:
    completed: Final = _response_time(response_body, "completed_at", start_time)
    end: Final = completed if completed is not None and completed >= start_time else datetime.now(tz=start_time.tzinfo)
    created: Final = _response_time(response_body, "created_at", start_time)
    return (created if created is not None and created <= end else end), end


def _creator_litellm_params(context: BackgroundResponseCreateContext, spend_only: bool) -> Mapping[str, object]:
    metadata: Final = dict(context.metadata)
    return {"metadata": metadata, "no-log": True} if spend_only else {"metadata": metadata}


def _wires_logging(wiring: "TeamCallbackWiring | None") -> bool:
    return wiring is not None and bool(wiring.success_callbacks or wiring.failure_callbacks or wiring.logging_kwargs)


_SWEEP_NOW: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _creator(automation_id: str, upstream_url: str, payer: AgentsAutomationPayer) -> AgentsAutomationCreator:
    return AgentsAutomationCreator(
        automation_id=automation_id,
        upstream_url=upstream_url,
        scope_headers=payer.scope_headers,
        context=payer.context,
        key_id=payer.key_id,
    )


def _watch_id(turn_start: AgentsTurnStart, row: DeferredAgentsRow) -> str:
    return f"{turn_start.session_id}:{row.logging_obj.litellm_call_id}"


async def proxy_creator_logging_wiring(
    context: BackgroundResponseCreateContext, timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS
) -> "TeamCallbackWiring | None":
    from litellm.proxy.auth.auth_checks import get_key_object
    from litellm.proxy.proxy_server import prisma_client, proxy_config, user_api_key_cache

    from .pass_through_endpoints import resolve_team_callback_wiring

    key_hash: Final = context.metadata.get("user_api_key")
    if not isinstance(key_hash, str) or key_hash.startswith(f"{JWT_SESSION_KEY_PREFIX}-"):
        return None
    try:
        creator_key: Final = await asyncio.wait_for(
            get_key_object(hashed_token=key_hash, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache),
            timeout=timeout_seconds,
        )
    except (TimeoutError, asyncio.TimeoutError):
        raise
    except Exception as e:  # noqa: BLE001  # an unresolved creator key bills spend only instead of failing the bill
        verbose_proxy_logger.warning("Could not load the key that created a background response: %s", e)
        return None
    return resolve_team_callback_wiring(creator_key, proxy_config, "background response creator bill")


async def complete_despite_cancellation(work: Coroutine[object, object, None]) -> None:
    pending: Final = asyncio.create_task(work)
    try:
        await asyncio.shield(pending)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            while not pending.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(pending)
            pending.result()
        raise


_HandlerParams = ParamSpec("_HandlerParams")


def _finishes_despite_cancellation_when_finalizing(
    handler: Callable[_HandlerParams, Coroutine[object, object, None]],
) -> Callable[_HandlerParams, Coroutine[object, object, None]]:
    @functools.wraps(handler)
    async def handle(
        *args: _HandlerParams.args,
        **kwargs: _HandlerParams.kwargs,  # kwargs-ok: ParamSpec forwards the wrapped handler's exact signature
    ) -> None:
        if kwargs.get("finalize_before_dispatch") is True:
            await complete_despite_cancellation(handler(*args, **kwargs))
            return
        await handler(*args, **kwargs)

    return handle


def _safe_response_text(httpx_response: httpx.Response) -> str:
    """
    Streamed passthrough responses are relayed to the client without being read
    into memory, so accessing .text on them raises ResponseNotRead. Their body is
    intentionally uninspected; log an empty string instead of failing the row.
    """
    try:
        return httpx_response.text
    except httpx.ResponseNotRead:
        return ""


def _websocket_frames(
    response_body: Mapping[str, object] | Sequence[Mapping[str, object]] | None,
) -> tuple[Mapping[str, object], ...]:
    return tuple(
        message for message in (response_body if isinstance(response_body, list) else ()) if isinstance(message, dict)
    )


def _adopt_handler_usage(logging_obj: LiteLLMLoggingObj, handler_kwargs: Mapping[str, object]) -> None:
    """Cost finalization reads model_call_details, so without the handler's usage there it logs zero tokens."""
    usage: Final = handler_kwargs.get("combined_usage_object")
    if isinstance(usage, Usage):
        logging_obj.model_call_details["combined_usage_object"] = usage  # rebind-ok: finalization reads it
    payload: Final = handler_kwargs.get("standard_logging_object")
    if isinstance(payload, dict):
        logging_obj.model_call_details["standard_logging_object"] = payload  # rebind-ok: finalization reads it


class PassThroughEndpointLogging:
    def __init__(
        self,
        transcribe_handler: TranscribePassthroughLoggingHandler | None = None,
        log_dispatch: PassThroughLogDispatch | None = None,
        agents_turn_biller: OpenAIAgentsTurnBiller | None = None,
        background_response_settlement: BackgroundResponseSettlementStore | None = None,
        background_response_creators: BackgroundResponseCreatorStore | None = None,
        background_response_poller: BackgroundResponsePoller | None = None,
        fal_ai_job_poller_: BackgroundResponsePoller | None = None,
        creator_logging_wiring: CreatorLoggingWiring = proxy_creator_logging_wiring,
        agents_automation_creators: AgentsAutomationCreatorStore | None = None,
        agents_automation_runs: AgentsAutomationRunStore | None = None,
        agents_automation_watches: AgentsAutomationWatchStore | None = None,
        agents_api_get: AgentsApiGet = live_agents_api_get,
        key_lookup: KeyLookup | None = None,
        clock: Callable[[], datetime] = _utc_now,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        delete_billing_timeout_seconds: float = OPENAI_AGENTS_AUTOMATION_DELETE_BILLING_TIMEOUT_SECONDS,
        record_wait_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS,
    ):
        self.clock: Final = clock
        self._sleep: Final = sleep
        self._delete_billing_timeout_seconds: Final = delete_billing_timeout_seconds
        self._record_wait_seconds: Final = record_wait_seconds
        self._background_writes: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: asyncio holds tasks weakly
        self.creator_logging_wiring: Final = creator_logging_wiring
        self.agents_automation_creators: Final[AgentsAutomationCreatorStore] = (
            agents_automation_creators
            if agents_automation_creators is not None
            else PrismaAgentsAutomationCreatorStore()
        )
        self.agents_automation_runs: Final[AgentsAutomationRunStore] = (
            agents_automation_runs if agents_automation_runs is not None else PrismaAgentsAutomationRunStore()
        )
        self.agents_automation_watches: Final[AgentsAutomationWatchStore] = (
            agents_automation_watches if agents_automation_watches is not None else PrismaAgentsAutomationWatchStore()
        )
        self.agents_api_get: Final = agents_api_get
        self.key_lookup: Final = key_lookup if key_lookup is not None else KeyLookup()
        self.transcribe_passthrough_logging_handler: Final = (
            transcribe_handler if transcribe_handler is not None else TranscribePassthroughLoggingHandler()
        )
        self._injected_log_dispatch: Final = log_dispatch
        self._agents_turn_biller: Final = (
            agents_turn_biller if agents_turn_biller is not None else openai_agents_turn_biller
        )
        self.background_response_settlement: Final[BackgroundResponseSettlementStore] = (
            background_response_settlement
            if background_response_settlement is not None
            else PrismaBackgroundResponseSettlementStore()
        )
        self.background_response_creators: Final[BackgroundResponseCreatorStore] = (
            background_response_creators
            if background_response_creators is not None
            else PrismaBackgroundResponseCreatorStore()
        )
        self.background_response_poller: Final = (
            background_response_poller if background_response_poller is not None else BackgroundResponsePoller()
        )
        self.fal_ai_job_poller: Final = fal_ai_job_poller_ if fal_ai_job_poller_ is not None else fal_ai_job_poller()
        self.TRACKED_VERTEX_METHOD_ROUTES = (
            "generateContent",
            "streamGenerateContent",
            "predict",
            "rawPredict",
            "streamRawPredict",
            "search",
            "predictLongRunning",
            "embedContent",
            "batchEmbedContents",
        )
        self.TRACKED_VERTEX_RESOURCE_ROUTES = ("batchPredictionJobs",)

        # Anthropic
        self.TRACKED_ANTHROPIC_ROUTES = ["/messages", "/v1/messages/batches"]

        # Cohere
        self.TRACKED_COHERE_ROUTES = ["/v2/chat"]
        self.assemblyai_passthrough_logging_handler = AssemblyAIPassthroughLoggingHandler()

        # Langfuse
        self.TRACKED_LANGFUSE_ROUTES = ["/langfuse/"]

        # Gemini
        self.TRACKED_GEMINI_ROUTES = [
            "generateContent",
            "streamGenerateContent",
            "batchGenerateContent",
            "predictLongRunning",
        ]

        # Cursor Cloud Agents
        self.TRACKED_CURSOR_ROUTES = [
            "/v0/agents",
            "/v0/me",
            "/v0/models",
            "/v0/repositories",
        ]

        # Vertex AI Live API WebSocket
        self.TRACKED_VERTEX_AI_LIVE_ROUTES = ["/vertex_ai/live"]
        self.TRACKED_OPENAI_WEBSOCKET_ROUTES: Final = ("/openai/", "/openai_passthrough/")

    @property
    def _log_dispatch(self) -> PassThroughLogDispatch:
        return self._injected_log_dispatch if self._injected_log_dispatch is not None else self.handle_logging

    def defer_agents_turn_logging(
        self,
        turn_start: AgentsTurnStart,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: PassThroughEndpointLoggingResultValues,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        kwargs: Mapping[str, object],
    ) -> None:
        _ = self._agents_turn_biller.schedule(
            turn_start,
            DeferredAgentsRow(
                logging_obj=logging_obj,
                response_object=standard_logging_response_object,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                kwargs=kwargs,
                log=self._log_dispatch,
                agent_automations=self,
            ),
        )

    async def record_agents_automation_call(
        self,
        httpx_response: httpx.Response,
        response_body: object,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        start_time: datetime,
        custom_llm_provider: str | None,
    ) -> None:
        deleted: Final = deleted_agents_automation_call(url_route, custom_llm_provider, httpx_response)
        if deleted is not None:
            _ = self._write_in_background(self.agents_automation_creators.retire(deleted))
            return
        created: Final = created_agents_automation(url_route, custom_llm_provider, httpx_response, response_body)
        changed: Final = changed_agents_automation(url_route, custom_llm_provider, httpx_response, response_body)
        invoked: Final = invoked_agents_automation(url_route, custom_llm_provider, httpx_response, response_body)
        if created is None and changed is None and invoked is None:
            return
        await self._write_without_holding_the_response(
            self._record_automation_call(
                httpx_response, logging_obj, start_time, custom_llm_provider, created, changed, invoked
            )
        )

    def _write_in_background(self, write: Coroutine[object, object, None]) -> "asyncio.Task[None]":
        task: Final = asyncio.create_task(write)
        self._background_writes.add(task)
        task.add_done_callback(self._background_writes.discard)
        return task

    async def _write_without_holding_the_response(self, write: Coroutine[object, object, None]) -> None:
        task: Final = self._write_in_background(write)
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=self._record_wait_seconds)
        except asyncio.TimeoutError:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: the database took over %ss to record an automation call, so the "
                "response goes out while the write finishes",
                self._record_wait_seconds,
            )

    async def _record_automation_call(
        self,
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        custom_llm_provider: str | None,
        created: CreatedAgentsAutomation | None,
        changed: CreatedAgentsAutomation | None,
        invoked: InvokedAgentsAutomation | None,
    ) -> None:
        calling_key: Final = await self._payer(
            openai_scope_headers(
                proxy_request_headers(as_str_mapping(logging_obj.model_call_details.get("litellm_params")))
            ),
            background_response_creator(
                logging_obj=logging_obj,
                response_id=next(call.automation_id for call in (created, changed, invoked) if call is not None),
                create_url=httpx_response.request.url,
                model=next((call.model for call in (created, changed) if call is not None), "unknown"),
                custom_llm_provider=custom_llm_provider,
                start_time=start_time,
            ).context,
        )
        if created is not None:
            await self._register_or_retry(
                _creator(created.automation_id, created.upstream_url, calling_key), created.first_due
            )
        if changed is not None:
            await self._reassign_or_retry(
                changed.automation_id, changed.upstream_url, calling_key, int(start_time.timestamp())
            )
        if invoked is not None:
            _ = await asyncio.gather(
                self._track_or_retry(invoked.automation_id, invoked.invocation_id, calling_key),
                self.agents_automation_creators.next_sweep_at(invoked.automation_id, _SWEEP_NOW),
            )

    async def _register_or_retry(self, creator: AgentsAutomationCreator, first_due: int | None) -> None:
        if await self.agents_automation_creators.register(creator, first_due):
            return
        self._retry_in_background(
            lambda: self._register_late(creator, first_due),
            logging.ERROR,
            f"gave up recording the creator of automation {creator.automation_id}, so its runs stay unbilled",
        )

    async def _track_or_retry(self, automation_id: str, invocation_id: str, invoker: AgentsAutomationPayer) -> None:
        def track() -> Awaitable[bool]:
            return self.agents_automation_runs.track(automation_id, invocation_id, invoker)

        if await track():
            return
        self._retry_in_background(
            track,
            logging.WARNING,
            f"gave up recording who started run {invocation_id}, so it bills the key that held automation "
            f"{automation_id} then",
        )

    async def _register_late(self, creator: AgentsAutomationCreator, first_due: int | None) -> bool:
        runs_started_meanwhile: Final = await self.agents_automation_runs.pending(creator.automation_id)
        return await self.agents_automation_creators.register(creator, None if runs_started_meanwhile else first_due)

    async def _reassign_or_retry(
        self, automation_id: str, upstream_url: str, payer: AgentsAutomationPayer, changed_at: int
    ) -> None:
        def reassign() -> Awaitable[bool]:
            return self.agents_automation_creators.reassign(automation_id, upstream_url, payer, changed_at, _SWEEP_NOW)

        if await reassign():
            return
        self._retry_in_background(
            reassign,
            logging.WARNING,
            f"gave up recording that another key changed automation {automation_id}, so its later runs stay with "
            "the earlier key",
        )

    def _retry_in_background(self, write: Callable[[], Awaitable[bool]], give_up_level: int, give_up: str) -> None:
        retry: Final = asyncio.create_task(
            self._retry(write, OPENAI_AGENTS_AUTOMATION_REGISTER_RETRY_SECONDS, give_up_level, give_up)
        )
        self._background_writes.add(retry)
        retry.add_done_callback(self._background_writes.discard)

    async def _retry(
        self, write: Callable[[], Awaitable[bool]], delays: Sequence[float], give_up_level: int, give_up: str
    ) -> None:
        if not delays:
            verbose_proxy_logger.log(give_up_level, "OpenAI Agents passthrough: %s", give_up)
            return
        await self._sleep(delays[0])
        if not await write():
            await self._retry(write, delays[1:], give_up_level, give_up)

    async def _payer(
        self, scope_headers: Mapping[str, str], context: BackgroundResponseCreateContext
    ) -> AgentsAutomationPayer:
        key_hash: Final = context.metadata.get("user_api_key")
        return AgentsAutomationPayer(
            scope_headers=scope_headers,
            context=context,
            key_id=await self.key_lookup.key_id(key_hash) if isinstance(key_hash, str) and key_hash else None,
        )

    async def bill_agents_automation_run(
        self, creator: AgentsAutomationCreator, turn_start: AgentsTurnStart, run: AgentsAutomationRun
    ) -> "asyncio.Task[None]":
        return self._agents_turn_biller.schedule_automation_run(
            turn_start, await self._agents_automation_run_row(creator, run)
        )

    async def _agents_automation_run_row(
        self, creator: AgentsAutomationCreator, run: AgentsAutomationRun
    ) -> DeferredAgentsRow:
        context: Final = await self._with_current_key(creator)
        wiring: Final = await self.creator_logging_wiring(context) if context.key_or_team_logging else None
        url_route: Final = (
            f"{creator.upstream_url}/agents/automations/{run.automation_id}/invocations/{run.invocation_id}"
        )
        litellm_params: Final = {
            **_creator_litellm_params(
                context, spend_only=context.no_log or (context.key_or_team_logging and not _wires_logging(wiring))
            ),
            "api_base": url_route,
        }
        run_started_at: Final = datetime.fromtimestamp(run.created_at, tz=context.start_time.tzinfo)
        logging_obj: Final = rebuild_logging_obj(
            model=context.model,
            custom_llm_provider=context.custom_llm_provider,
            call_type="pass_through_endpoint",
            litellm_call_id=run.invocation_id,
            function_id=run.invocation_id,
            litellm_trace_id=str(uuid.uuid4()),
            start_time=run_started_at,
            litellm_params=litellm_params,
            dynamic_success_callbacks=None if wiring is None else wiring.success_callbacks,
            dynamic_failure_callbacks=None if wiring is None else wiring.failure_callbacks,
            logging_kwargs=None if wiring is None else wiring.logging_kwargs,
        )
        if context.disabled_callbacks:
            logging_obj.standard_callback_dynamic_params["litellm_disabled_callbacks"] = list(
                context.disabled_callbacks
            )
        passthrough_logging_payload: Final = PassthroughStandardLoggingPayload(
            url=url_route, request_body={}, request_method="POST"
        )
        from litellm.proxy.hooks.parallel_request_limiter import SLOT_RELEASED_BEFORE_LOGGING

        logging_obj.model_call_details["passthrough_logging_payload"] = passthrough_logging_payload
        logging_obj.model_call_details[SLOT_RELEASED_BEFORE_LOGGING] = True
        return DeferredAgentsRow(
            logging_obj=logging_obj,
            response_object=StandardPassThroughResponseObject(response=""),
            result="",
            start_time=run_started_at,
            end_time=datetime.now(tz=context.start_time.tzinfo),
            cache_hit=False,
            kwargs={
                "litellm_params": litellm_params,
                "call_type": "pass_through_endpoint",
                "litellm_call_id": run.invocation_id,
                "passthrough_logging_payload": passthrough_logging_payload,
                "standard_pass_through_logging_payload": passthrough_logging_payload,
            },
            log=self._log_dispatch,
            agent_automations=self,
        )

    async def _with_current_key(self, creator: AgentsAutomationCreator) -> BackgroundResponseCreateContext:
        context: Final = creator.context
        key_hash: Final = context.metadata.get("user_api_key")
        if not isinstance(key_hash, str) or not key_hash:
            return context
        current: Final = await self.key_lookup.current_hash(key_hash, creator.key_id)
        if current == key_hash:
            return context
        rotated: Final = {"user_api_key": current, "user_api_key_hash": current}
        return context.model_copy(update={"metadata": {**context.metadata, **rotated}})

    async def watch_agent_automations(self, turn_start: AgentsTurnStart, row: DeferredAgentsRow) -> None:
        created_from: Final = turn_start.earliest_turn_created_at
        await self.agents_automation_watches.watch(
            AgentsAutomationWatch(
                watch_id=_watch_id(turn_start, row),
                session_id=turn_start.session_id,
                upstream_url=turn_start.base_url,
                payer=await self._turn_payer(turn_start, row),
                created_from=created_from,
                created_before=created_from + int(OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS),
            ),
            sweep_after=datetime.fromtimestamp(created_from, tz=timezone.utc)
            + timedelta(seconds=OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS),
        )

    async def record_agent_automations(
        self, turn_start: AgentsTurnStart, row: DeferredAgentsRow, created_from: int, created_before: float
    ) -> None:
        created: Final = await agent_created_automations(self.agents_api_get, turn_start, created_from, created_before)
        payer: Final = await self._turn_payer(turn_start, row)
        for automation in created or ():
            await self.agents_automation_creators.register(
                _creator(automation.automation_id, turn_start.base_url, payer), automation.first_due
            )
        await self.agents_automation_watches.recheck(
            _watch_id(turn_start, row),
            created_from,
            int(created_before)
            if math.isfinite(created_before)
            else created_from + int(OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS),
            self.clock() + timedelta(seconds=OPENAI_AGENTS_AUTOMATION_SWEEP_INTERVAL_SECONDS),
        )

    async def _turn_payer(self, turn_start: AgentsTurnStart, row: DeferredAgentsRow) -> AgentsAutomationPayer:
        return await self._payer(
            turn_start.scope_headers,
            background_response_creator(
                logging_obj=row.logging_obj,
                response_id=turn_start.session_id,
                create_url=httpx.URL(f"{turn_start.base_url}/agents/automations"),
                model=turn_start.agent.model if turn_start.agent is not None else "unknown",
                custom_llm_provider="openai",
                start_time=row.start_time,
            ).context,
        )

    async def bill_agents_automation_runs_before_delete(self, method: str, target_url: str) -> None:
        automation_id: Final = deleted_agents_automation(method, target_url)
        if automation_id is None:
            return
        try:
            await asyncio.wait_for(
                self.agents_automation_sweep(target_url).bill_before_delete(automation_id),
                timeout=self._delete_billing_timeout_seconds,
            )
        except asyncio.TimeoutError:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: OpenAI did not list the runs of automation %s within %ss, so the delete "
                "goes out and runs not billed by then stay unbilled",
                automation_id,
                self._delete_billing_timeout_seconds,
            )
        except Exception:  # noqa: BLE001  # billing first must never block or fail the delete it runs before
            verbose_proxy_logger.exception("Could not bill the runs of automation %s before deleting it", automation_id)

    def agents_automation_sweep(self, api_base: str) -> OpenAIAgentsAutomationSweep:
        return OpenAIAgentsAutomationSweep(
            creators=self.agents_automation_creators,
            runs=self.agents_automation_runs,
            watches=self.agents_automation_watches,
            get=self.agents_api_get,
            bill=self.bill_agents_automation_run,
            api_base=api_base,
        )

    async def sweep_agents_automations_periodically(self, api_base: str) -> None:
        await sweep_periodically(
            self.agents_automation_sweep(api_base).sweep, OPENAI_AGENTS_AUTOMATION_SWEEP_INTERVAL_SECONDS
        )

    async def handle_logging(
        self,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: object,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        finalize_before_dispatch: bool = False,
        **kwargs: object,  # kwargs-ok: forwards the existing pass-through logging contract
    ) -> None:
        """Log pass-through success via the shared async dispatch path."""
        # Always reached from pass_through_async_success_handler, which runs in
        # an async context. call_type is "pass_through_endpoint" here, so the
        # passthrough guard in dispatch_success_handlers already forces the
        # async handler to run; pass prefer_async_handlers explicitly to match
        # the streaming sibling (_route_streaming_logging_to_handler) and keep
        # async-only loggers (e.g. the proxy spend logger) firing regardless of
        # how the call-type classification evolves.
        if finalize_before_dispatch:
            from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
            from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost

            async def finalize_and_enqueue() -> None:
                await finalize_proxy_response_cost(logging_obj, standard_logging_response_object)
                GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                    async_coroutine=self.handle_logging(
                        logging_obj=logging_obj,
                        standard_logging_response_object=standard_logging_response_object,
                        result=result,
                        start_time=start_time,
                        end_time=end_time,
                        cache_hit=cache_hit,
                        finalize_before_dispatch=False,
                        **kwargs,
                    )
                )
                bind_budget_reservation_to_callbacks(logging_obj.litellm_params)

            await complete_despite_cancellation(finalize_and_enqueue())
            return

        await logging_obj.dispatch_success_handlers(
            result=(json.dumps(result) if isinstance(result, dict) else standard_logging_response_object),
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
            prefer_async_handlers=True,
            **kwargs,
        )

    _handle_logging = handle_logging

    async def background_response_settlement_for(
        self, settled_response_id: str, response_body: Mapping[str, object], url_route: str
    ) -> BackgroundResponseSettlementDecision:
        from .llm_provider_handlers.openai_passthrough_logging_handler import targets_openai_api

        upstream_response_id: Final = _upstream_response_id(settled_response_id)
        creator: Final = (
            await self.background_response_creators.creator(upstream_response_id)
            if targets_openai_api(url_route)
            else None
        )
        if isinstance(creator, CreatorLookupFailed):
            return CREATOR_BILL_DEFERRED
        match await self.background_response_settlement.claim_outcome(
            upstream_response_id, release_if_late=creator is not None
        ):
            case ClaimedBefore():
                return SETTLED_BEFORE
            case Claimed() if creator is not None:
                return SettlesForCreator(creator=creator, response_body=response_body)
            case ClaimUnrecorded() if creator is not None:
                return CREATOR_BILL_DEFERRED
            case Claimed() | ClaimUnrecorded():
                return SETTLES_FOR_CALLER

    async def background_response_settlement_of_call(
        self,
        method: str,
        url_route: str,
        response_fields: Mapping[str, object] | None,
    ) -> BackgroundResponseSettlementDecision:
        from .llm_provider_handlers.openai_passthrough_logging_handler import (
            OpenAIPassthroughLoggingHandler,
        )

        if response_fields is None:
            return NOT_A_SETTLEMENT
        if not OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route):
            return await self._background_interaction_settlement_of_call(method, url_route, response_fields)
        settled_response_id: Final = OpenAIPassthroughLoggingHandler.background_response_settled_by_call(
            method, url_route, response_fields
        )
        if settled_response_id is None:
            return NOT_A_SETTLEMENT
        return await self.background_response_settlement_for(settled_response_id, response_fields, url_route)

    async def _background_interaction_settlement_of_call(
        self, method: str, url_route: str, response_fields: Mapping[str, object]
    ) -> BackgroundResponseSettlementDecision:
        interaction_id: Final = VertexPassthroughLoggingHandler.interaction_id_of_item_route(url_route)
        if (
            method != "GET"
            or interaction_id is None
            or not VertexPassthroughLoggingHandler.is_finished_interaction(response_fields)
        ):
            return NOT_A_SETTLEMENT
        creator: Final = await self.background_response_creators.creator(interaction_id)
        if isinstance(creator, CreatorLookupFailed):
            return CREATOR_BILL_DEFERRED
        if creator is None or not _tracks_interaction(creator):
            return NOT_A_SETTLEMENT
        match await self.background_response_settlement.claim_outcome(interaction_id, release_if_late=True):
            case ClaimedBefore():
                return SETTLED_BEFORE
            case Claimed():
                return SettlesForCreator(creator=creator, response_body=response_fields)
            case ClaimUnrecorded():
                return CREATOR_BILL_DEFERRED

    async def settle_for_creator(self, settlement: SettlesForCreator) -> None:
        await self._bill_creator_once(settlement.creator, settlement.response_body)

    async def settle_polled_background_response(
        self, creator: BackgroundResponseCreator, response_body: Mapping[str, object]
    ) -> bool:
        if not _is_finished(creator, response_body):
            await self.background_response_creators.forget(creator.response_id)
            return True
        match await self.background_response_settlement.claim_outcome(creator.response_id, release_if_late=True):
            case Claimed():
                return await self._bill_creator_once(creator, response_body)
            case ClaimedBefore():
                return True
            case ClaimUnrecorded():
                return False

    async def settle_polled_fal_ai_job(self, creator: BackgroundResponseCreator, polled: Mapping[str, object]) -> bool:
        """Bills a finished fal job to the key that submitted it, once across workers."""
        match await self.background_response_settlement.claim_outcome(creator.response_id, release_if_late=True):
            case Claimed():
                return await self._bill_creator_once(creator, polled)
            case ClaimedBefore():
                return True
            case ClaimUnrecorded():
                # Without a database the worker that took the submit is the only one that knows the job.
                return not self.fal_ai_job_poller.database_recorded() and await self._bill_creator_once(creator, polled)

    async def register_fal_ai_job(
        self,
        create_request: httpx.Request,
        response_body: object,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        custom_llm_provider: str | None,
    ) -> None:
        if not FalAIPassthroughLoggingHandler.is_fal_ai_route(str(create_request.url), custom_llm_provider):
            return
        submitted: Final = fal_ai_job_submitted(
            create_request, _RESPONSE_BODY.validate_python(response_body) if isinstance(response_body, dict) else None
        )
        if submitted is None:
            return
        model, request_id, requests_url = submitted
        creator: Final = background_response_creator(
            logging_obj=logging_obj,
            response_id=request_id,
            create_url=requests_url,
            model=model,
            custom_llm_provider=custom_llm_provider,
            start_time=start_time,
        )
        await self.background_response_creators.register(creator, self.fal_ai_job_poller.lease_until())
        self.fal_ai_job_poller.start(
            creator,
            poll_request_for_create(httpx.Request("GET", requests_url, headers=create_request.headers), request_id),
            self.settle_polled_fal_ai_job,
            self.background_response_creators,
        )

    async def settle_read_fal_ai_job(self, httpx_response: httpx.Response, custom_llm_provider: str | None) -> None:
        """Bills the submitting key when a client reads a finished job the polls have not settled, such as a late one."""
        if not FalAIPassthroughLoggingHandler.is_fal_ai_route(str(httpx_response.request.url), custom_llm_provider):
            return
        read: Final = fal_ai_job_result_read(httpx_response)
        if read is None:
            return
        request_id, polled = read
        creator: Final = await self.background_response_creators.creator(request_id)
        if not isinstance(creator, BackgroundResponseCreator) or not is_fal_ai_job(creator):
            return
        await self.settle_polled_fal_ai_job(creator, polled)

    async def sweep_fal_ai_jobs(self, api_base: str, poll_headers: PollHeaders) -> tuple["asyncio.Task[None]", ...]:
        return await sweep_background_response_polls(
            creators=self.background_response_creators,
            poller=self.fal_ai_job_poller,
            settle=self.settle_polled_fal_ai_job,
            api_base=api_base,
            poll_headers=poll_headers,
            resumes=is_fal_ai_job,
            resumes_interactions=False,
        )

    async def sweep_fal_ai_jobs_periodically(self, api_base: str, poll_headers: PollHeaders) -> None:
        await sweep_periodically(
            lambda: self.sweep_fal_ai_jobs(api_base, poll_headers),
            BACKGROUND_RESPONSE_SWEEP_INTERVAL_SECONDS,
        )

    async def _bill_creator_once(self, creator: BackgroundResponseCreator, response_body: Mapping[str, object]) -> bool:
        if not await self.bill_background_response_creator(creator, response_body):
            await self.background_response_settlement.release(creator.response_id)
            return False
        await self.background_response_creators.forget(creator.response_id)
        return True

    async def bill_background_response_creator(
        self, creator: BackgroundResponseCreator, response_body: Mapping[str, object]
    ) -> bool:
        try:
            return await self._bill_background_response_creator(creator, response_body)
        except Exception:  # noqa: BLE001  # a failed creator bill is retried, so it must not fail the read or the poll
            verbose_proxy_logger.exception(
                "Could not bill background response %s to the key that created it", creator.response_id
            )
            return False

    async def _bill_background_response_creator(
        self, creator: BackgroundResponseCreator, response_body: Mapping[str, object]
    ) -> bool:
        context: Final = creator.context
        settles_interaction: Final = _tracks_interaction(creator)
        url_route: Final = (
            creator.upstream_url
            if settles_interaction
            else f"{creator.upstream_url}/{quote(creator.response_id, safe='')}"
        )
        wiring: Final = await self.creator_logging_wiring(context) if context.key_or_team_logging else None
        rewired: Final = _wires_logging(wiring)
        run_started_at, run_ended_at = _run_window(response_body, context.start_time)
        litellm_params: Final = _creator_litellm_params(
            context, spend_only=context.no_log or (context.key_or_team_logging and not rewired)
        )
        logging_obj: Final = rebuild_logging_obj(
            model=context.model,
            custom_llm_provider=context.custom_llm_provider,
            call_type="pass_through_endpoint",
            litellm_call_id=context.litellm_call_id,
            function_id=context.litellm_call_id,
            litellm_trace_id=context.litellm_trace_id,
            start_time=run_started_at,
            litellm_params=litellm_params,
            dynamic_success_callbacks=None if wiring is None else wiring.success_callbacks,
            dynamic_failure_callbacks=None if wiring is None else wiring.failure_callbacks,
            logging_kwargs=None if wiring is None else wiring.logging_kwargs,
        )
        if context.disabled_callbacks:
            logging_obj.standard_callback_dynamic_params["litellm_disabled_callbacks"] = list(
                context.disabled_callbacks
            )
        passthrough_logging_payload: Final = PassthroughStandardLoggingPayload(
            url=url_route, request_body={"model": context.model}, request_method="GET"
        )
        logging_obj.model_call_details["passthrough_logging_payload"] = passthrough_logging_payload
        logging_obj.model_call_details[USAGE_ONLY_SETTLEMENT_KEY] = True
        if settles_interaction or is_fal_ai_job(creator):
            logging_obj.model_call_details[SETTLES_BACKGROUND_RESPONSE_KWARG] = BackgroundResponseSettlement.SETTLES
        return await self._log_llm_pass_through(
            httpx_response=httpx.Response(
                200,
                json=response_body,
                headers=fal_ai_settlement_headers(creator, response_body),
                request=httpx.Request("GET", url_route),
            ),
            response_body=dict(response_body),
            request_body={"model": context.model},
            logging_obj=logging_obj,
            url_route=url_route,
            result="",
            start_time=run_started_at,
            end_time=run_ended_at,
            cache_hit=False,
            passthrough_logging_payload=passthrough_logging_payload,
            custom_llm_provider=context.custom_llm_provider,
            finalize_before_dispatch=True,
            background_response_settled_before=False,
            forwarded={
                "litellm_params": litellm_params,
                "call_type": "pass_through_endpoint",
                "litellm_call_id": context.litellm_call_id,
                "passthrough_logging_payload": passthrough_logging_payload,
            },
        )

    async def register_background_response_create(
        self,
        create_request: httpx.Request,
        response_fields: Mapping[str, object] | None,
        request_body: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        start_time: datetime,
        custom_llm_provider: str | None,
    ) -> None:
        if response_fields is None or not _creates_pollable_background(
            custom_llm_provider, create_request.method, url_route, request_body, response_fields
        ):
            return
        response_id: Final = _upstream_response_id(str(response_fields["id"]))
        if not is_pollable_response_id(response_id):
            verbose_proxy_logger.warning(
                "Not tracking background response %r for billing: its id cannot be part of a URL path", response_id
            )
            return
        creator: Final = background_response_creator(
            logging_obj=logging_obj,
            response_id=response_id,
            create_url=create_request.url,
            model=_created_model(request_body, response_fields),
            custom_llm_provider=custom_llm_provider,
            start_time=start_time,
        )
        await self.background_response_creators.register(creator, self.background_response_poller.lease_until())
        self.background_response_poller.start(
            creator,
            poll_request_for_create(create_request, response_id),
            self.settle_polled_background_response,
            self.background_response_creators,
        )

    async def sweep_background_response_polls(
        self, api_base: str, poll_headers: PollHeaders
    ) -> tuple["asyncio.Task[None]", ...]:
        return await sweep_background_response_polls(
            creators=self.background_response_creators,
            poller=self.background_response_poller,
            settle=self.settle_polled_background_response,
            api_base=api_base,
            poll_headers=poll_headers,
            resumes=lambda creator: not is_fal_ai_job(creator),
        )

    async def sweep_background_response_polls_periodically(self, api_base: str, poll_headers: PollHeaders) -> None:
        await sweep_periodically(
            lambda: self.sweep_background_response_polls(api_base, poll_headers),
            BACKGROUND_RESPONSE_SWEEP_INTERVAL_SECONDS,
        )

    async def settle_before_delete(self, method: str, target_url: str, headers: Mapping[str, str]) -> None:
        await self.bill_agents_automation_runs_before_delete(method, target_url)
        await self.settle_background_response_before_delete(method, target_url, headers)

    async def settle_background_response_before_delete(
        self, method: str, target_url: str, headers: Mapping[str, str]
    ) -> None:
        from .llm_provider_handlers.openai_passthrough_logging_handler import targets_openai_api

        if method != "DELETE" or not (
            targets_openai_api(target_url)
            or VertexPassthroughLoggingHandler.interaction_id_of_item_route(target_url) is not None
        ):
            return
        try:
            await self._settle_background_response_before_delete(httpx.URL(target_url), headers)
        except Exception:  # noqa: BLE001  # settling first must never block or fail the delete it runs before
            verbose_proxy_logger.exception("Could not settle background response %s before deleting it", target_url)

    async def _settle_background_response_before_delete(
        self, target_url: httpx.URL, headers: Mapping[str, str]
    ) -> None:
        response_id: Final = _deleted_background_id(target_url.path)
        if response_id is None:
            return
        creator: Final = await self.background_response_creators.creator(_upstream_response_id(response_id))
        if not isinstance(creator, BackgroundResponseCreator) or not pollable_at(creator, target_url):
            return
        match await self.background_response_poller.fetch(
            BackgroundResponsePollRequest(
                url=_with_query(response_url(httpx.URL(creator.upstream_url), creator.response_id), target_url.query),
                headers=tuple(headers.items()),
            )
        ):
            case Fetched(body=body) if _is_finished(creator, body):
                await self.settle_polled_background_response(creator, body)
            case _:
                return

    def normalize_llm_passthrough_logging_payload(
        self,
        httpx_response: httpx.Response,
        response_body: Mapping[str, object] | list[dict[str, object]] | None,
        request_body: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        custom_llm_provider: str | None = None,
        background_response_settled_before: bool = False,
        **kwargs,
    ) -> NormalizedPassThroughLoggingPayload:
        standard_logging_response_object: PassThroughEndpointLoggingResultValues | None = None

        if self.is_gemini_route(url_route, custom_llm_provider):
            gemini_passthrough_logging_handler_result = GeminiPassthroughLoggingHandler.gemini_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = gemini_passthrough_logging_handler_result["result"]
            kwargs = gemini_passthrough_logging_handler_result["kwargs"]
        elif self.is_vertex_route(url_route):
            vertex_passthrough_logging_handler_result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = vertex_passthrough_logging_handler_result["result"]
            kwargs = vertex_passthrough_logging_handler_result["kwargs"]
        elif self.is_anthropic_route(url_route):
            anthropic_passthrough_logging_handler_result: Final = (
                AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
                    httpx_response=httpx_response,
                    response_body=response_body if isinstance(response_body, dict) else {},
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    request_body=request_body,
                    **kwargs,
                )
            )

            standard_logging_response_object = anthropic_passthrough_logging_handler_result["result"]
            kwargs = anthropic_passthrough_logging_handler_result["kwargs"]
        elif self.is_cohere_route(url_route):
            cohere_passthrough_logging_handler_result = cohere_passthrough_logging_handler.cohere_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = cohere_passthrough_logging_handler_result["result"]
            kwargs = cohere_passthrough_logging_handler_result["kwargs"]
        elif self.is_openai_route(url_route) and self._is_supported_openai_endpoint(url_route):
            from .llm_provider_handlers.openai_passthrough_logging_handler import (
                OpenAIPassthroughLoggingHandler,
            )

            openai_passthrough_logging_handler_result = OpenAIPassthroughLoggingHandler.openai_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                background_response_settled_before=background_response_settled_before,
                **kwargs,
            )
            standard_logging_response_object = openai_passthrough_logging_handler_result["result"]
            kwargs = openai_passthrough_logging_handler_result["kwargs"]

        elif self.is_cursor_route(url_route, custom_llm_provider):
            cursor_passthrough_logging_handler_result = CursorPassthroughLoggingHandler.cursor_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = cursor_passthrough_logging_handler_result["result"]
            kwargs = cursor_passthrough_logging_handler_result["kwargs"]
        elif self.is_comprehend_medical_route(custom_llm_provider):
            from .llm_provider_handlers.comprehend_medical_passthrough_logging_handler import (
                ComprehendMedicalPassthroughLoggingHandler,
            )

            comprehend_medical_handler_result: Final = (
                ComprehendMedicalPassthroughLoggingHandler.comprehend_medical_passthrough_handler(
                    httpx_response=httpx_response,
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    request_body=request_body,
                    **kwargs,
                )
            )
            standard_logging_response_object = comprehend_medical_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = comprehend_medical_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif self.is_tinyfish_route(url_route, custom_llm_provider):
            tinyfish_handler_result: Final = TinyFishPassthroughLoggingHandler.tinyfish_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else None,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = tinyfish_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = tinyfish_handler_result["kwargs"]  # rebind-ok: elif-chain contract

        elif self.is_azure_speech_route(custom_llm_provider):
            from .llm_provider_handlers.azure_speech_passthrough_logging_handler import (
                AzureSpeechPassthroughLoggingHandler,
            )

            azure_speech_handler_result: Final = AzureSpeechPassthroughLoggingHandler.azure_speech_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = azure_speech_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = azure_speech_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif self.is_transcribe_route(custom_llm_provider):
            transcribe_handler_result: Final = TranscribePassthroughLoggingHandler.transcribe_passthrough_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = transcribe_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = transcribe_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif custom_llm_provider in ("eu_jev", "laya", "bespoke") or self.is_openrouter_typesafe_route(
            url_route, custom_llm_provider
        ):
            from .llm_provider_handlers.typesafe_passthrough_logging_handler import (
                TypeSafePassthroughLoggingHandler,
            )

            typesafe_handler_result: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else MappingProxyType({}),
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                custom_llm_provider=custom_llm_provider or "",
                **kwargs,
            )
            standard_logging_response_object = typesafe_handler_result["result"]
            kwargs = typesafe_handler_result["kwargs"]

        elif self.is_vertex_ai_live_route(url_route):
            from .llm_provider_handlers.vertex_ai_live_passthrough_logging_handler import (
                VertexAILivePassthroughLoggingHandler,
            )

            vertex_ai_live_handler: Final = VertexAILivePassthroughLoggingHandler()

            # For WebSocket responses, response_body should be a list of messages
            websocket_messages: Final[Sequence[Mapping[str, object]]] = (
                response_body if isinstance(response_body, list) else []
            )

            vertex_ai_live_handler_result: Final = vertex_ai_live_handler.vertex_ai_live_passthrough_handler(
                websocket_messages=websocket_messages,
                logging_obj=logging_obj,
                url_route=url_route,
                start_time=start_time,
                end_time=end_time,
                request_body=request_body,
                **kwargs,
            )

            standard_logging_response_object = vertex_ai_live_handler_result["result"]
            kwargs = vertex_ai_live_handler_result["kwargs"]
        elif (
            websocket_relay_result := self._websocket_relay_logging_result(
                url_route=url_route,
                websocket_frames=_websocket_frames(response_body),
                logging_obj=logging_obj,
                httpx_response=httpx_response,
                start_time=start_time,
                kwargs=kwargs,
            )
        ) is not None:
            standard_logging_response_object = websocket_relay_result["result"]  # rebind-ok: elif-chain
            kwargs = websocket_relay_result["kwargs"]  # rebind-ok: elif-chain contract
        elif FalAIPassthroughLoggingHandler.is_fal_ai_route(url_route, custom_llm_provider):
            fal_ai_handler_result: Final = FalAIPassthroughLoggingHandler().fal_ai_passthrough_handler(
                response_body=response_body if isinstance(response_body, dict) else MappingProxyType({}),
                request_body=request_body,
                logging_obj=logging_obj,
                url_route=url_route,
                kwargs=kwargs,
                response_headers=httpx_response.headers,
                settles_job=logging_obj.model_call_details.get(USAGE_ONLY_SETTLEMENT_KEY) is True,
            )
            standard_logging_response_object = fal_ai_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = fal_ai_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        _adopt_handler_usage(logging_obj, _RESPONSE_BODY.validate_python(kwargs))
        return {
            "standard_logging_response_object": standard_logging_response_object,
            "kwargs": kwargs,
        }

    def _websocket_relay_logging_result(
        self,
        url_route: str,
        websocket_frames: tuple[Mapping[str, object], ...],
        logging_obj: LiteLLMLoggingObj,
        httpx_response: httpx.Response,
        start_time: datetime,
        kwargs: Mapping[str, object],
    ) -> PassThroughEndpointLoggingTypedDict | None:
        if self.is_openai_websocket_route(url_route):
            from .llm_provider_handlers.openai_websocket_passthrough_logging_handler import (
                OpenAIWebsocketPassthroughLoggingHandler,
            )

            return OpenAIWebsocketPassthroughLoggingHandler().openai_websocket_passthrough_handler(
                websocket_messages=websocket_frames,
                logging_obj=logging_obj,
                url_route=url_route,
                start_time=start_time,
                kwargs=kwargs,
            )
        if DeepgramListenPassthroughLoggingHandler.is_deepgram_listen_route(url_route):
            return DeepgramListenPassthroughLoggingHandler().deepgram_listen_passthrough_handler(
                websocket_messages=websocket_frames,
                logging_obj=logging_obj,
                upstream_url=str(httpx_response.request.url),
                kwargs=kwargs,
            )
        return None

    @_finishes_despite_cancellation_when_finalizing
    async def pass_through_async_success_handler(
        self,
        httpx_response: httpx.Response,
        response_body: dict[str, object] | list[dict[str, object]] | None,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict[str, object],
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        custom_llm_provider: str | None = None,
        finalize_before_dispatch: bool = False,
        **kwargs: object,
    ) -> None:
        logging_obj.model_call_details["passthrough_logging_payload"] = passthrough_logging_payload
        if self.is_tinyfish_route(url_route, custom_llm_provider):
            # polls and cancels never write spend rows; run-async bills once from the background poller
            if not TinyFishPassthroughLoggingHandler.should_log_request(httpx_response.request.method, url_route):
                return
            if TinyFishPassthroughLoggingHandler.is_run_async_route(url_route):
                TinyFishPassthroughLoggingHandler.start_async_run_billing(
                    response_body=response_body if isinstance(response_body, dict) else None,
                    logging_obj=logging_obj,
                    result=result,
                    start_time=start_time,
                    cache_hit=cache_hit,
                    **kwargs,
                )
                return
        if self.is_assemblyai_route(url_route) and not self.is_azure_speech_route(custom_llm_provider):
            if AssemblyAIPassthroughLoggingHandler.should_log_request(httpx_response.request.method) is not True:
                return
            self.assemblyai_passthrough_logging_handler.assemblyai_passthrough_logging_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                **kwargs,
            )
            return
        elif self.is_langfuse_route(url_route):
            # Don't log langfuse pass-through requests
            return
        elif self.is_transcribe_route(custom_llm_provider) and TranscribePassthroughLoggingHandler.is_priced_job_start(
            httpx_response
        ):
            self.transcribe_passthrough_logging_handler.schedule_priced_job_logging(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else None,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                log=self._log_dispatch,
                standard_pass_through_logging_payload=passthrough_logging_payload,
                **kwargs,
            )
            return
        else:
            from .llm_provider_handlers.openai_passthrough_logging_handler import (
                OpenAIPassthroughLoggingHandler,
            )

            response_fields: Final = (
                _RESPONSE_BODY.validate_python(response_body)
                if isinstance(response_body, dict)
                and (
                    OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route)
                    or VertexPassthroughLoggingHandler.is_interactions_route(url_route)
                    or VertexPassthroughLoggingHandler.interaction_id_of_item_route(url_route) is not None
                )
                else None
            )
            settlement: Final = await self.background_response_settlement_of_call(
                httpx_response.request.method, url_route, response_fields
            )
            if isinstance(settlement, SettlesForCreator):
                await self.settle_for_creator(settlement)
            await self._log_llm_pass_through(
                httpx_response=httpx_response,
                response_body=response_body,
                request_body=request_body,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                passthrough_logging_payload=passthrough_logging_payload,
                custom_llm_provider=custom_llm_provider,
                finalize_before_dispatch=finalize_before_dispatch,
                background_response_settled_before=leaves_the_caller_unbilled(settlement),
                forwarded=kwargs,
            )
            await self.register_background_response_create(
                create_request=httpx_response.request,
                response_fields=response_fields,
                request_body=request_body,
                logging_obj=logging_obj,
                url_route=url_route,
                start_time=start_time,
                custom_llm_provider=custom_llm_provider,
            )
            await self.register_fal_ai_job(
                create_request=httpx_response.request,
                response_body=response_body,
                logging_obj=logging_obj,
                start_time=start_time,
                custom_llm_provider=custom_llm_provider,
            )
            await self.record_agents_automation_call(
                httpx_response=httpx_response,
                response_body=response_body,
                logging_obj=logging_obj,
                url_route=url_route,
                start_time=start_time,
                custom_llm_provider=custom_llm_provider,
            )
            await self.settle_read_fal_ai_job(httpx_response, custom_llm_provider)

    async def _log_llm_pass_through(
        self,
        httpx_response: httpx.Response,
        response_body: dict[str, object] | list[dict[str, object]] | None,  # mutable-ok: normalize takes dicts
        request_body: dict[str, object],  # mutable-ok: normalize takes dicts
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        custom_llm_provider: str | None,
        finalize_before_dispatch: bool,
        background_response_settled_before: bool,
        forwarded: Mapping[str, object],
    ) -> bool:
        try:
            normalized_llm_passthrough_logging_payload: Final = self.normalize_llm_passthrough_logging_payload(
                httpx_response=httpx_response,
                response_body=response_body,
                request_body=request_body,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                custom_llm_provider=custom_llm_provider,
                background_response_settled_before=background_response_settled_before,
                **forwarded,
            )
        except Exception:
            if not finalize_before_dispatch:
                raise
            verbose_proxy_logger.exception("Unable to prepare pass-through success logging")
            return False
        normalized_response_object: Final = normalized_llm_passthrough_logging_payload[
            "standard_logging_response_object"
        ]
        standard_logging_response_object: Final[PassThroughEndpointLoggingResultValues] = (
            StandardPassThroughResponseObject(response=_safe_response_text(httpx_response))
            if normalized_response_object is None
            else normalized_response_object
        )
        kwargs: Final = self._set_cost_per_request(
            logging_obj=logging_obj,
            passthrough_logging_payload=passthrough_logging_payload,
            kwargs=normalized_llm_passthrough_logging_payload["kwargs"] or {},
        )
        agents_call: Final = openai_agents_sessions_call(url_route, custom_llm_provider)
        agents_turn_start: Final = (
            None
            if agents_call is None
            else agents_turn_start_from_response(
                call=agents_call,
                httpx_response=httpx_response,
                request_body=_JSON_OBJECT.validate_python(request_body),
                request_headers=proxy_request_headers(
                    as_str_mapping(logging_obj.model_call_details.get("litellm_params"))
                ),
                response_body=_JSON_OBJECT.validate_python(response_body) if isinstance(response_body, dict) else None,
                start_time=start_time,
            )
        )
        if agents_turn_start is not None:
            self.defer_agents_turn_logging(
                turn_start=agents_turn_start,
                logging_obj=logging_obj,
                standard_logging_response_object=standard_logging_response_object,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                kwargs={**kwargs, "standard_pass_through_logging_payload": passthrough_logging_payload},
            )
            return True

        await self._log_dispatch(
            logging_obj=logging_obj,
            finalize_before_dispatch=finalize_before_dispatch,
            standard_logging_response_object=standard_logging_response_object,
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            standard_pass_through_logging_payload=passthrough_logging_payload,
            **kwargs,
        )
        return True

    def is_vertex_route(self, url_route: str) -> bool:
        if any(f":{method}" in url_route for method in self.TRACKED_VERTEX_METHOD_ROUTES):
            return True
        if any(resource in url_route for resource in self.TRACKED_VERTEX_RESOURCE_ROUTES):
            return True
        return (
            bool(DISCOVERY_RANK_URL.match(url_route))
            or VertexPassthroughLoggingHandler.is_vertex_interactions_route(url_route)
            or VertexPassthroughLoggingHandler.is_vertex_decisions_route(url_route)
        )

    def is_anthropic_route(self, url_route: str):
        for route in self.TRACKED_ANTHROPIC_ROUTES:
            if route in url_route:
                return True
        return False

    def is_cohere_route(self, url_route: str) -> bool:
        return is_cohere_embed_route(url_route) or any(route in url_route for route in self.TRACKED_COHERE_ROUTES)

    def is_assemblyai_route(self, url_route: str):
        parsed_url: Final = urlparse(url_route)
        if parsed_url.hostname == "api.assemblyai.com" or "/transcript" in parsed_url.path:
            return True
        return False

    def is_comprehend_medical_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "comprehendmedical"

    def is_tinyfish_route(self, url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "tinyfish" or is_tinyfish_agent_url(url_route)

    def is_azure_speech_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == AZURE_SPEECH_CUSTOM_LLM_PROVIDER

    def is_transcribe_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == TRANSCRIBE_CUSTOM_LLM_PROVIDER

    def is_openrouter_typesafe_route(self, url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "openrouter" and urlparse(url_route).path.endswith(
            ("/alpha/decisions", "/alpha/extractions")
        )

    def is_langfuse_route(self, url_route: str):
        parsed_url: Final = urlparse(url_route)
        for route in self.TRACKED_LANGFUSE_ROUTES:
            if route in parsed_url.path:
                return True
        return False

    def is_vertex_ai_live_route(self, url_route: str):
        """Check if the URL route is a Vertex AI Live API WebSocket route."""
        if not url_route:
            return False
        for route in self.TRACKED_VERTEX_AI_LIVE_ROUTES:
            if route in url_route:
                return True
        return False

    def is_openai_websocket_route(self, url_route: str) -> bool:
        return url_route.startswith(self.TRACKED_OPENAI_WEBSOCKET_ROUTES)

    def is_cursor_route(self, url_route: str, custom_llm_provider: str | None = None):
        """Check if the URL route is a Cursor Cloud Agents API route."""
        if custom_llm_provider == "cursor":
            return True
        parsed_url: Final = urlparse(url_route)
        if parsed_url.hostname and "api.cursor.com" in parsed_url.hostname:
            return True
        for route in self.TRACKED_CURSOR_ROUTES:
            if route in url_route:
                path = parsed_url.path if parsed_url.scheme else url_route
                if path.startswith("/v0/"):
                    return custom_llm_provider == "cursor"
        return False

    def is_openai_route(self, url_route: str):
        """Check if the URL route is an OpenAI API route.

        Uses the URL-aware helper so that non-OpenAI Azure Cognitive Services
        (Speech, Vision, Language, ...) sharing the `*.cognitiveservices.azure.com`
        / `*.openai.azure.com` domains are not misclassified as OpenAI routes.
        """
        if not url_route:
            return False
        from .llm_provider_handlers.openai_passthrough_logging_handler import (
            is_openai_compatible_url,
        )

        return is_openai_compatible_url(url_route)

    def is_gemini_route(self, url_route: str, custom_llm_provider: str | None = None):
        """Check if the URL route is a Gemini API route."""
        if custom_llm_provider != "gemini":
            return False
        if VertexPassthroughLoggingHandler.is_interactions_route(url_route):
            return True
        for route in self.TRACKED_GEMINI_ROUTES:
            if route in url_route:
                return True
        return False

    def _is_supported_openai_endpoint(self, url_route: str) -> bool:
        from .llm_provider_handlers.openai_passthrough_logging_handler import (
            OpenAIPassthroughLoggingHandler,
        )

        return OpenAIPassthroughLoggingHandler.handles_route(url_route)

    def _set_cost_per_request(
        self,
        logging_obj: LiteLLMLoggingObj,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        kwargs: Mapping[str, object],
    ) -> Mapping[str, object]:
        """
        Helper function to set the cost per request in the logging object

        Only set the cost per request if it's set in the passthrough logging payload.
        If it's not set, don't set it in the logging object.

        An upstream that prices its own requests always wins: ``cost_per_request``
        is a flat per-request estimate for targets LiteLLM cannot price, and it
        defaults to 0.0 on every config-defined endpoint, so honoring it here
        would zero out the real cost the upstream reported. That holds even when
        the reported value was unusable, where the contract records 0 rather
        than billing an estimate the upstream just contradicted.
        """
        #########################################################
        # Check if cost per request is set
        #########################################################
        if has_upstream_reported_usage(logging_obj):
            return kwargs

        cost_per_request: Final = passthrough_logging_payload.get("cost_per_request")
        if cost_per_request is None:
            return kwargs
        logging_obj.model_call_details["response_cost"] = cost_per_request
        return {**kwargs, "response_cost": cost_per_request}
