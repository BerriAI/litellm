from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.cost.image.providers.fal_ai import (
    FAL_BILLABLE_UNITS_HEADER,
    fal_ai_job_endpoint,
    fal_ai_passthrough_bills_from_result,
    fal_ai_queue_base,
    fal_ai_reports_billable_units,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared client factory has an untyped params dict
)
from litellm.types.llms.custom_http import httpxSpecialProvider

from ..background_response_creator import BackgroundResponseCreator
from ..background_response_polling import (
    BACKGROUND_RESPONSE_FETCH_TIMEOUT_SECONDS,
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    Fetched,
    FetchOutcome,
    RetryLater,
    StopPolling,
    is_pollable_response_id,
)

FAL_AI_JOB_COMPLETED: Final = "COMPLETED"
_JOB_STATUS: Final = TypeAdapter(dict[str, object])
_STILL_RUNNING: Final = Fetched(body={"status": "in_progress"})
_RETRYABLE_STATUS_CODES: Final = frozenset({408, 409, 429})


def _pass_through_client() -> httpx.AsyncClient:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint).client


def _queue_path(url: httpx.URL) -> str:
    base_path: Final = httpx.URL(fal_ai_queue_base()).path.strip("/")
    path: Final = url.raw_path.partition(b"?")[0].decode("ascii").strip("/")
    return path.removeprefix(f"{base_path}/") if base_path else path


def fal_ai_job_submitted(
    create_request: httpx.Request, response_body: Mapping[str, object] | None
) -> tuple[str, str, httpx.URL] | None:
    """The (model, request id, requests collection URL) of a submit whose price fal only reports once it finishes."""
    model: Final = _queue_path(create_request.url)
    request_id: Final = None if response_body is None else response_body.get("request_id")
    if create_request.method != "POST" or fal_ai_job_endpoint(model) is not None:
        return None
    if not isinstance(request_id, str) or not is_pollable_response_id(request_id):
        return None
    if not fal_ai_passthrough_bills_from_result(model):
        return None
    app: Final = "/".join(model.split("/")[:2])
    return model, request_id, httpx.URL(f"{fal_ai_queue_base().rstrip('/')}/{app}/requests")


def is_fal_ai_job(creator: BackgroundResponseCreator) -> bool:
    return creator.context.custom_llm_provider == "fal_ai"


def fal_ai_job_result_read(response: httpx.Response) -> tuple[str, Mapping[str, object]] | None:
    """The (request id, settlement body) of a finished result a client read, which bills a job the polls gave up on."""
    job: Final = fal_ai_job_endpoint(_queue_path(response.request.url))
    headers: Final = dict(response.headers)
    if response.request.method != "GET" or not response.is_success or not fal_ai_reports_billable_units(headers):
        return None
    if job is None or not job.is_result or not is_pollable_response_id(job.request_id):
        return None
    return job.request_id, {
        "status": FAL_AI_JOB_COMPLETED,
        FAL_BILLABLE_UNITS_HEADER: headers[FAL_BILLABLE_UNITS_HEADER],
    }


def fal_ai_settlement_headers(creator: BackgroundResponseCreator, polled: Mapping[str, object]) -> Mapping[str, str]:
    units: Final = polled.get(FAL_BILLABLE_UNITS_HEADER)
    return {FAL_BILLABLE_UNITS_HEADER: units} if is_fal_ai_job(creator) and isinstance(units, str) else {}


def _retryable(response: httpx.Response) -> bool:
    return response.status_code in _RETRYABLE_STATUS_CODES or response.status_code >= 500


@dataclass(frozen=True, slots=True)
class FalAIJobFetch:
    """Polls a job's status, then reads the billable units fal puts only on the finished result."""

    client: Callable[[], httpx.AsyncClient] = _pass_through_client
    timeout_seconds: float = BACKGROUND_RESPONSE_FETCH_TIMEOUT_SECONDS

    async def __call__(self, request: BackgroundResponsePollRequest) -> FetchOutcome:
        try:
            status: Final = await self._get(request.url.copy_with(path=f"{request.url.path}/status"), request)
            if _retryable(status):
                return RetryLater(reason=f"fal answered {status.status_code} for the job status")
            if not status.is_success:
                return StopPolling(status_code=status.status_code)
            if _JOB_STATUS.validate_json(status.content).get("status") != FAL_AI_JOB_COMPLETED:
                return _STILL_RUNNING
            result: Final = await self._get(request.url, request)
        except (httpx.HTTPError, ValidationError) as e:
            return RetryLater(reason=f"{type(e).__name__}: {e}")
        if _retryable(result):
            return RetryLater(reason=f"fal answered {result.status_code} for the job result")
        headers: Final = dict(result.headers)
        # A result without units it can price stays unsettled, so a later read that carries them still bills the job.
        if not result.is_success or not fal_ai_reports_billable_units(headers):
            return StopPolling(status_code=result.status_code)
        return Fetched(
            body={"status": FAL_AI_JOB_COMPLETED, FAL_BILLABLE_UNITS_HEADER: headers[FAL_BILLABLE_UNITS_HEADER]}
        )

    async def _get(self, url: httpx.URL, request: BackgroundResponsePollRequest) -> httpx.Response:
        return await self.client().get(url, headers=list(request.headers), timeout=self.timeout_seconds)


def fal_ai_job_poller() -> BackgroundResponsePoller:
    return BackgroundResponsePoller(fetch=FalAIJobFetch(), database_configured=lambda: True)
