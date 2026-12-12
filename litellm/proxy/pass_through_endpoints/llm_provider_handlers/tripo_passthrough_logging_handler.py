import asyncio
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Final
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.transcribe_passthrough_logging_handler import (
    PassThroughLogDispatch,
)
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.passthrough_endpoints.tripo import (
    TRIPO_COST_MAP_KEY,
    TRIPO_MAX_CONSECUTIVE_POLL_FAILURES,
    TRIPO_MAX_POLLING_ATTEMPTS,
    TRIPO_MAX_POLLING_BACKOFF,
    TRIPO_POLLING_INTERVAL,
    TRIPO_TERMINAL_STATUSES,
    TripoResponse,
    TripoTaskData,
    tripo_region_from_url,
)
from litellm.types.utils import StandardLoggingPayloadErrorInformation, StandardPassThroughResponseObject

if TYPE_CHECKING:
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter

_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
TRIPO_UNKNOWN_OUTCOME_ERROR: Final = "Tripo task outcome unknown after polling stopped"


def _failed_task_litellm_params(litellm_params: object, error: str) -> Mapping[str, object]:
    params: Final = _MAPPING_ADAPTER.validate_python(litellm_params) or {}
    metadata_key: Final = "litellm_metadata" if params.get("litellm_metadata") else "metadata"
    metadata: Final = _MAPPING_ADAPTER.validate_python(params.get(metadata_key)) or {}
    error_information: Final[StandardLoggingPayloadErrorInformation] = {"error_message": error, "llm_provider": "tripo"}
    return {**params, metadata_key: {**metadata, "status": "failure", "error_information": error_information}}


def tripo_task_creation(response: httpx.Response) -> bool:
    parts: Final = response.request.url.path.strip("/").split("/")
    return (
        response.request.method == "POST"
        and response.is_success
        and len(parts) >= 2
        and parts[0] == "v3"
        and parts[1] != "tasks"
    )


def submitted_tripo_task(response_body: object) -> TripoTaskData | None:
    try:
        parsed: Final = TripoResponse.model_validate(response_body)
    except ValidationError:
        return None
    if parsed.code != 0 or parsed.data is None or not parsed.data.task_id:
        return None
    return parsed.data


def tripo_task_cost(task: TripoTaskData | None, cost_per_credit: float | None) -> float | None:
    if task is None or task.credits_consumed is None or cost_per_credit is None:
        return None
    return task.credits_consumed * cost_per_credit


def _registered_cost_per_credit(model: str) -> float | None:
    try:
        return litellm.get_model_info(model=model).get("output_cost_per_billable_unit")
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for models it cannot resolve
        return None


def tripo_cost_per_credit(url: httpx.URL, credentials_router: "PassthroughEndpointRouter") -> float | None:
    deployment_id: Final = credentials_router.get_proxy_wide_deployment_id("tripo", tripo_region_from_url(str(url)))
    deployment_price: Final = _registered_cost_per_credit(deployment_id) if deployment_id else None
    return deployment_price if deployment_price is not None else _registered_cost_per_credit(TRIPO_COST_MAP_KEY)


def _proxy_credentials_router() -> "PassthroughEndpointRouter":
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter

    return PassthroughEndpointRouter()


def _tripo_poll_client() -> AsyncHTTPHandler:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint, params={"timeout": 30.0})


async def _release_request_parallel_slot(logging_obj: LiteLLMLoggingObj) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    await proxy_logging_obj.arelease_slot_before_logging(logging_obj)


def _task_error(task: TripoTaskData | None) -> str | None:
    if task is None:
        return TRIPO_UNKNOWN_OUTCOME_ERROR
    return None if task.status == "success" else f"Tripo task ended with status {task.status}"


async def _fetch_tripo_task(
    client: AsyncHTTPHandler, target: str, authorization: str, task_id: str
) -> TripoTaskData | None:
    try:
        response: Final = await client.get(target, headers={"Authorization": authorization}, follow_redirects=False)
        parsed: Final = TripoResponse.model_validate_json(response.content) if response.is_success else None
    except (httpx.HTTPError, ValidationError):
        return None
    if parsed is None or parsed.code != 0 or parsed.data is None:
        return None
    if parsed.data.task_id is not None and parsed.data.task_id != task_id:
        return None
    return parsed.data


async def poll_tripo_task(
    url: httpx.URL,
    authorization: str,
    task_id: str,
    client: AsyncHTTPHandler,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    max_attempts: int = TRIPO_MAX_POLLING_ATTEMPTS,
    max_consecutive_failures: int = TRIPO_MAX_CONSECUTIVE_POLL_FAILURES,
) -> TripoTaskData | None:
    target: Final = str(url.copy_with(path=f"/v3/tasks/{quote(task_id, safe='')}", query=None, fragment=None))
    consecutive_failures = 0  # rebind-ok: poll-loop state
    for attempt in range(max_attempts):
        if attempt:
            await sleep(min(TRIPO_POLLING_INTERVAL * 2.0**consecutive_failures, TRIPO_MAX_POLLING_BACKOFF))
        task = await _fetch_tripo_task(client, target, authorization, task_id)
        if task is not None and task.status in TRIPO_TERMINAL_STATUSES:
            return task
        consecutive_failures = 0 if task is not None else consecutive_failures + 1
        if consecutive_failures >= max_consecutive_failures:
            verbose_proxy_logger.warning(
                "Tripo task polling failed %s times in a row; cost remains unknown", consecutive_failures
            )
            return None
    verbose_proxy_logger.warning("Tripo task polling exhausted its attempts; cost remains unknown")
    return None


class TripoPassthroughLoggingHandler:
    def __init__(
        self,
        client_getter: Callable[[], AsyncHTTPHandler] = _tripo_poll_client,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        credentials_router: "PassthroughEndpointRouter | None" = None,
        release_request_slot: Callable[[LiteLLMLoggingObj], Awaitable[None]] = _release_request_parallel_slot,
    ) -> None:
        self.client_getter: Final = client_getter
        self.sleep: Final = sleep
        self.credentials_router: Final = credentials_router
        self.release_request_slot: Final = release_request_slot
        self.pending: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: holds running poll tasks until done

    async def handle_response(
        self,
        response: httpx.Response,
        response_body: object,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        dispatch: PassThroughLogDispatch,
        kwargs: Mapping[str, object],
    ) -> None:
        await self.release_request_slot(logging_obj)
        if self.schedule(response, response_body, logging_obj, start_time, dispatch, kwargs):
            return
        await self.log_call_without_task(response, response_body, logging_obj, start_time, dispatch, kwargs)

    def schedule(
        self,
        response: httpx.Response,
        response_body: object,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        dispatch: PassThroughLogDispatch,
        kwargs: Mapping[str, object],
    ) -> bool:
        if not tripo_task_creation(response):
            return False
        task: Final = submitted_tripo_task(response_body)
        if task is None or task.task_id is None:
            return False
        pending: Final = asyncio.create_task(
            self._poll_and_log(
                response.request.url,
                next(iter(response.request.headers.get_list("authorization")), ""),
                task.task_id,
                tripo_cost_per_credit(response.request.url, self.credentials_router or _proxy_credentials_router()),
                logging_obj,
                start_time,
                dispatch,
                kwargs,
            )
        )
        self.pending.add(pending)
        pending.add_done_callback(self.pending.discard)
        return True

    async def log_call_without_task(
        self,
        response: httpx.Response,
        response_body: object,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        dispatch: PassThroughLogDispatch,
        kwargs: Mapping[str, object],
    ) -> None:
        if response.request.method != "POST":
            return
        try:
            await self._log(
                StandardPassThroughResponseObject(response=response_body if isinstance(response_body, dict) else {}),
                0.0,
                None,
                logging_obj,
                start_time,
                dispatch,
                kwargs,
            )
        except Exception:  # noqa: BLE001  # logging must never break the relayed request
            verbose_proxy_logger.warning("Logging a Tripo call that started no task failed")

    async def _poll_and_log(
        self,
        url: httpx.URL,
        authorization: str,
        task_id: str,
        cost_per_credit: float | None,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        dispatch: PassThroughLogDispatch,
        kwargs: Mapping[str, object],
    ) -> None:
        try:
            task: Final = await poll_tripo_task(url, authorization, task_id, self.client_getter(), self.sleep)
            cost: Final = tripo_task_cost(task, cost_per_credit)
            if cost is None:
                verbose_proxy_logger.warning("Tripo task finished without known cost")
            await self._log(
                StandardPassThroughResponseObject(
                    response=task.model_dump(mode="json") if task is not None else {"task_id": task_id}
                ),
                cost,
                _task_error(task),
                logging_obj,
                start_time,
                dispatch,
                kwargs,
            )
        except asyncio.CancelledError:
            verbose_proxy_logger.warning("Tripo billing task cancelled; its cost may be unrecorded")
            raise
        except Exception:  # noqa: BLE001  # billing must never break the relayed request
            verbose_proxy_logger.warning("Tripo background billing failed; its cost may be unrecorded")

    async def _log(
        self,
        logged: StandardPassThroughResponseObject,
        cost: float | None,
        error: str | None,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        dispatch: PassThroughLogDispatch,
        kwargs: Mapping[str, object],
    ) -> None:
        end_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the start_time stamped by pass_through_request
        logging_obj.model_call_details.update(model=TRIPO_COST_MAP_KEY, custom_llm_provider="tripo", response_cost=cost)
        if error is not None:
            logging_obj.model_call_details.update(
                litellm_params=_failed_task_litellm_params(logging_obj.model_call_details.get("litellm_params"), error)
            )
        payload: Final[dict[str, object]] = {  # mutable-ok: the shared logging dispatch takes a plain dict
            **kwargs,
            "model": TRIPO_COST_MAP_KEY,
            "custom_llm_provider": "tripo",
            "response_cost": cost,
            "litellm_call_id": logging_obj.litellm_call_id,
            "litellm_params": kwargs.get("litellm_params")
            or logging_obj.model_call_details.get("litellm_params")
            or {},
        }
        standard_logging_object: Final = get_standard_logging_object_payload(
            kwargs=payload,
            init_response_obj=logged,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
            status="success" if error is None else "failure",
            error_str=error,
        )
        await dispatch(
            logging_obj=logging_obj,
            standard_logging_response_object=logged,
            result="",
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
            **{**payload, "standard_logging_object": standard_logging_object},
        )
