"""Spend-tracking e2e client: a ProxyClient plus the spend-specific read endpoints.

Generic proxy operations (keys, customers, chat/embed, route probing, SpendLogs
polling) come from the shared ProxyClient, DI'd in (composition, not inheritance).
This client adds only the spend surface: /spend/calculate, /spend/tags,
key-spend polling, and the route probes the breadth test uses.

Re-exports unwrap / is_ok / unique_marker / SpendLogRow so the tests import their
helpers from one place.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final

from e2e_config import unique_marker
from e2e_http import (
    AuthHeaders,
    FileUploadForm,
    Headers,
    NoBody,
    ProbeResult,
    Result,
    StreamingResponse,
    Success,
    is_ok,
    unwrap,
)
from e2e_metadata import step
from models import (
    AnthropicMessagesBody,
    ChatBody,
    ChatMessage,
    ChatMetadata,
    ChatResponse,
    CustomerInfoParams,
    DateRangeParams,
    EmbedBody,
    EmbedResponse,
    KeyGenerateBody,
    KeyGenerateResponse,
    OpenAPISchema,
    SpendCalculateBody,
    SpendCalculateResponse,
    SpendLogRow,
    SpendLogsPage,
    SpendLogsPageParams,
    SpendTagsResponse,
    TagSpend,
    TeamInfoParams,
    TeamMemberAddBody,
    TeamMemberEntry,
    UserDeleteBody,
    UserDeleteResponse,
    UserInfoParams,
    UserNewBody,
    UserNewResponse,
    UserRole,
)
from proxy_client import Converged, ProxyClient, await_converged
from pydantic import BaseModel, Field

METRICS_PATH: Final = "/metrics/"

__all__ = [
    "BatchCreateBody",
    "BatchObject",
    "CallbackLogMetadata",
    "CallbackLogPayload",
    "ClientAttributionHeaders",
    "DailyActivityKeyBreakdown",
    "DailySpendPage",
    "FileObject",
    "ProbeResult",
    "ResponseIdentity",
    "SpendClient",
    "SpendLogRow",
    "StreamingResponse",
    "build_client",
    "is_ok",
    "unique_marker",
    "unwrap",
]


class ClientAttributionHeaders(AuthHeaders):
    """The attribution headers a coding agent attaches to every call from its own
    config (Codex CLI's config.toml ``http_headers``, Claude Code's
    ``ANTHROPIC_CUSTOM_HEADERS``) because it has no body field for the end user."""

    x_litellm_customer_id: str | None = Field(default=None, alias="x-litellm-customer-id")
    x_litellm_end_user_id: str | None = Field(default=None, alias="x-litellm-end-user-id")
    x_litellm_tags: str | None = Field(default=None, alias="x-litellm-tags")


class GeminiApiKeyHeaders(Headers):
    x_goog_api_key: str = Field(serialization_alias="x-goog-api-key")
    content_type: str = Field(default="application/json", serialization_alias="Content-Type")


class GeminiPart(BaseModel):
    text: str


class GeminiContent(BaseModel):
    parts: list[GeminiPart]


class GeminiGenerationConfig(BaseModel):
    maxOutputTokens: int


class GeminiGenerateBody(BaseModel):
    contents: list[GeminiContent]
    generationConfig: GeminiGenerationConfig


class ResponsesBody(BaseModel):
    model: str
    input: str
    cache: dict[str, bool] | None = {"no-cache": True}


class QueuedChatBody(ChatBody):
    priority: int = 0


class ResponseIdentity(BaseModel):
    id: str | None = None


class HealthParams(BaseModel):
    model: str


class ModelQuery(BaseModel):
    model: str


class FileObject(BaseModel):
    id: str


class BatchCreateBody(BaseModel):
    input_file_id: str
    endpoint: str = "/v1/chat/completions"
    completion_window: str = "24h"
    model: str
    metadata: dict[str, str]


class BatchObject(BaseModel):
    id: str
    status: str


class ProviderQuery(BaseModel):
    provider: str


class CallbackLogMetadata(BaseModel):
    user_api_key_hash: str
    user_api_key_alias: str
    user_api_key_user_id: str


class CallbackLogPayload(BaseModel):
    id: str
    litellm_call_id: str
    model: str
    call_type: str = "acompletion"
    start_time: float = Field(serialization_alias="startTime")
    end_time: float = Field(serialization_alias="endTime")
    response_cost: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    metadata: CallbackLogMetadata


class CallbackLogRecord(BaseModel):
    status: str = "success"
    standard_logging_payload: CallbackLogPayload


class CallbackLogsRequest(BaseModel):
    records: list[CallbackLogRecord]


class CallbackLogsResponse(BaseModel):
    processed: int
    failed: int


class DailyActivityParams(BaseModel):
    start_date: str
    end_date: str
    api_key: str


class DailyActivityKeyMetadata(BaseModel):
    key_alias: str | None = None
    team_id: str | None = None
    user_email: str | None = None


class DailyActivityKeyMetrics(BaseModel):
    api_requests: int = 0
    spend: float = 0.0


class DailyActivityKeyBreakdown(BaseModel):
    metrics: DailyActivityKeyMetrics
    metadata: DailyActivityKeyMetadata


class DailyActivityBreakdown(BaseModel):
    api_keys: dict[str, DailyActivityKeyBreakdown] = {}


class DailyActivityRow(BaseModel):
    date: str
    breakdown: DailyActivityBreakdown


class DailyActivityResponse(BaseModel):
    results: list[DailyActivityRow] = []


class TeamInfoSpend(BaseModel):
    spend: float | None = None


class TeamInfoSpendResponse(BaseModel):
    team_info: TeamInfoSpend


class CustomerSpendResponse(BaseModel):
    spend: float | None = None


class UserInfoSpend(BaseModel, frozen=True):
    spend: float | None = None


class UserInfoSpendResponse(BaseModel, frozen=True):
    user_info: UserInfoSpend


class UserDailySpendParams(BaseModel, frozen=True):
    start_date: str
    end_date: str
    user_id: str
    page_size: int = 100


class TeamDailySpendParams(BaseModel, frozen=True):
    start_date: str
    end_date: str
    team_ids: str
    page_size: int = 100


class DailySpendMetrics(BaseModel, frozen=True):
    spend: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_requests: int = 0
    successful_requests: int = 0


class DailySpendRow(BaseModel, frozen=True):
    metrics: DailySpendMetrics


class DailySpendPage(BaseModel, frozen=True):
    results: tuple[DailySpendRow, ...] = ()


def _chat_body(
    model: str,
    content: str,
    *,
    max_tokens: int | None = None,
    tags: list[str] | None = None,
    user: str | None = None,
    stream: bool = False,
    cache: dict[str, bool] | None = {"no-cache": True},
) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        max_tokens=max_tokens,
        stream=stream,
        user=user,
        metadata=ChatMetadata(tags=tags) if tags else None,
        cache=cache,
    )


@dataclass(frozen=True, slots=True)
class SpendClient:
    proxy: ProxyClient

    @step('Send a /chat/completions request to {model} with the prompt "{content}"')
    def chat(
        self,
        key: str,
        model: str,
        content: str,
        *,
        max_tokens: int | None = None,
        tags: list[str] | None = None,
        user: str | None = None,
        cache: dict[str, bool] | None = {"no-cache": True},
    ) -> Result[ChatResponse]:
        return self.proxy.chat(
            key,
            _chat_body(model, content, max_tokens=max_tokens, tags=tags, user=user, cache=cache),
        )

    @step('Send a streaming /chat/completions request to {model} with the prompt "{content}"')
    def chat_stream(
        self, key: str, model: str, content: str, *, max_tokens: int | None = None
    ) -> StreamingResponse:
        return self.proxy.chat_stream(
            key, _chat_body(model, content, max_tokens=max_tokens, stream=True)
        )

    @step('Send a streaming /v1/messages request to {model} with the prompt "{content}"')
    def messages_stream(
        self, key: str, model: str, content: str, *, max_tokens: int
    ) -> StreamingResponse:
        return self.proxy.messages_stream(
            key,
            AnthropicMessagesBody(
                model=model,
                messages=[ChatMessage(role="user", content=content)],
                max_tokens=max_tokens,
                stream=True,
            ),
        )

    @step('Send an /embeddings request to {model} for "{content}"')
    def embed(self, key: str, model: str, content: str) -> Result[EmbedResponse]:
        return self.proxy.embed(key, EmbedBody(model=model, input=content))

    @step("Wait for at least {min_rows} of the key's spend logs in /spend/logs")
    def poll_logs_for_key(
        self,
        key: str,
        *,
        min_rows: int = 1,
        predicate: Callable[[list[SpendLogRow]], bool] | None = None,
    ) -> list[SpendLogRow]:
        return self.proxy.poll_logs_for_key(
            key, min_rows=min_rows, predicate=predicate
        )

    @step('Estimate the cost of sending "{content}" to {model} with /spend/calculate')
    def calculate_spend(self, model: str, content: str) -> float:
        return unwrap(
            self.proxy.transport.post(
                "/spend/calculate",
                headers=self.proxy.transport.master,
                json=SpendCalculateBody(
                    model=model, messages=[ChatMessage(role="user", content=content)]
                ),
                response_type=SpendCalculateResponse,
            )
        ).cost

    @step("Read the spend per tag from /spend/tags")
    def spend_by_tags(self) -> list[TagSpend]:
        result = self.proxy.transport.get(
            "/spend/tags",
            headers=self.proxy.transport.master,
            params=NoBody(),
            response_type=SpendTagsResponse,
        )
        match result:
            case Success(data=data):
                return data.root
            case _:
                return []

    @step("Wait for the tag {tag} to reach the expected spend in /spend/tags")
    def poll_tag_spend(self, tag: str, *, minimum: float = 0.0) -> TagSpend | None:
        """Poll /spend/tags until the tag's aggregate reaches `minimum`; last seen."""
        deadline = time.monotonic() + self.proxy.poll_timeout
        entry: TagSpend | None = None
        while time.monotonic() < deadline:
            matches = [
                t for t in self.spend_by_tags() if t.individual_request_tag == tag
            ]
            if matches:
                entry = matches[0]
                if (entry.total_spend or 0.0) >= minimum:
                    return entry
            time.sleep(self.proxy.poll_interval)
        return entry

    @step("Wait for the key's spend in /key/info to reach the expected minimum")
    def poll_key_spend(self, key: str, *, minimum: float = 0.0) -> float:
        deadline = time.monotonic() + self.proxy.poll_timeout
        spend = 0.0
        while time.monotonic() < deadline:
            spend = self.proxy.key_info(key).spend or 0.0
            if spend > minimum:
                return spend
            time.sleep(self.proxy.poll_interval)
        return spend

    @step("Read the team's spend from /team/info")
    def team_spend(self, team_id: str) -> float:
        return (
            unwrap(
                self.proxy.transport.get(
                    "/team/info",
                    headers=self.proxy.transport.master,
                    params=TeamInfoParams(team_id=team_id),
                    response_type=TeamInfoSpendResponse,
                )
            ).team_info.spend
            or 0.0
        )

    @step("Wait for the team's spend in /team/info to reach the expected minimum")
    def poll_team_spend(self, team_id: str, *, minimum: float = 0.0) -> float:
        outcome: Final = await_converged(
            lambda: self.team_spend(team_id),
            converged=lambda spend: spend > minimum,
            timeout=self.proxy.poll_timeout,
            interval=self.proxy.poll_interval,
            now=time.monotonic,
            sleep=time.sleep,
        )
        return outcome.result if isinstance(outcome, Converged) else outcome.last_result

    @step("Read the end user's spend from /customer/info")
    def customer_spend(self, customer_id: str) -> float:
        """0.0 until the spend writer has upserted the end-user row, which /customer/info 404s before."""
        looked_up: Final = self.proxy.transport.get(
            "/customer/info",
            headers=self.proxy.transport.master,
            params=CustomerInfoParams(end_user_id=customer_id),
            response_type=CustomerSpendResponse,
        )
        match looked_up:
            case Success(data=data):
                return data.spend or 0.0
            case _:
                return 0.0

    @step("Wait for the end user's spend in /customer/info to go above {minimum}")
    def poll_customer_spend(self, customer_id: str, *, minimum: float = 0.0) -> float:
        outcome: Final = await_converged(
            lambda: self.customer_spend(customer_id),
            converged=lambda spend: spend > minimum,
            timeout=self.proxy.poll_timeout,
            interval=self.proxy.poll_interval,
            now=time.monotonic,
            sleep=time.sleep,
        )
        return outcome.result if isinstance(outcome, Converged) else outcome.last_result

    @step("Scrape /metrics/ on every proxy replica")
    def scrape_metrics(self) -> Mapping[str, ProbeResult]:
        """GET /metrics/ on every replica in PROXY_REPLICA_URLS, keyed by replica. The
        counter is per pod, so the union of the replicas is the fleet's exposition; the
        trailing slash is the mounted app's own path, since bare /metrics answers a 307
        whose Location drops the port behind a Host-rewriting balancer."""
        return MappingProxyType(
            {
                replica: transport.probe(METRICS_PATH, params=NoBody())
                for replica, transport in self.proxy.replicas.items()
            }
        )

    @step("Read page {page} of /spend/logs/v2 at a page size of {page_size}")
    def spend_logs_page(
        self, *, api_key: str | None, page: int, page_size: int
    ) -> SpendLogsPage:
        """One page of /spend/logs/v2 over a window wide enough to contain every
        row this test run wrote (the endpoint requires explicit dates)."""
        now = datetime.now(timezone.utc)
        fmt = "%Y-%m-%d %H:%M:%S"
        return unwrap(
            self.proxy.transport.get(
                "/spend/logs/v2",
                headers=self.proxy.transport.master,
                params=SpendLogsPageParams(
                    start_date=(now - timedelta(days=1)).strftime(fmt),
                    end_date=(now + timedelta(days=1)).strftime(fmt),
                    page=page,
                    page_size=page_size,
                    api_key=api_key,
                ),
                response_type=SpendLogsPage,
            )
        )

    @step("Call the management route {path}")
    def probe(self, path: str, *, params: DateRangeParams) -> ProbeResult:
        return self.proxy.transport.probe(path, params=params)

    @step("Call the management route {path} until it answers successfully")
    def probe_until_healthy(self, path: str, *, params: DateRangeParams) -> ProbeResult:
        outcome: Final = await_converged(
            lambda: self.probe(path, params=params),
            converged=lambda result: result.healthy,
            timeout=self.proxy.poll_timeout,
            interval=self.proxy.poll_interval,
            now=time.monotonic,
            sleep=time.sleep,
        )
        return outcome.result if isinstance(outcome, Converged) else outcome.last_result

    @step("Create an internal user with the role {role}")
    def create_user(
        self, *, email: str, role: UserRole, user_id: str, auto_create_key: bool | None = None
    ) -> str:
        return unwrap(
            self.proxy.transport.post(
                "/user/new",
                headers=self.proxy.transport.master,
                json=UserNewBody(user_email=email, user_role=role, user_id=user_id, auto_create_key=auto_create_key),
                response_type=UserNewResponse,
            )
        ).user_id

    @step("Add the internal user {user_id} to the team {team_id}")
    def add_team_member(self, team_id: str, user_id: str) -> None:
        _ = unwrap(
            self.proxy.transport.post(
                "/team/member_add",
                headers=self.proxy.transport.master,
                json=TeamMemberAddBody(team_id=team_id, member=TeamMemberEntry(role="user", user_id=user_id)),
                response_type=NoBody,
            )
        )

    @step("Read the internal user's spend from /user/info")
    def user_spend(self, user_id: str) -> float:
        return (
            unwrap(
                self.proxy.transport.get(
                    "/user/info",
                    headers=self.proxy.transport.master,
                    params=UserInfoParams(user_id=user_id),
                    response_type=UserInfoSpendResponse,
                )
            ).user_info.spend
            or 0.0
        )

    @step("Read the internal user's daily spend from /user/daily/activity")
    def user_daily_spend(self, user_id: str, *, start: date, end: date) -> DailySpendPage:
        return unwrap(
            self.proxy.transport.get(
                "/user/daily/activity",
                headers=self.proxy.transport.master,
                params=UserDailySpendParams(start_date=start.isoformat(), end_date=end.isoformat(), user_id=user_id),
                response_type=DailySpendPage,
            )
        )

    @step("Read the team's daily spend from /team/daily/activity")
    def team_daily_spend(self, team_id: str, *, start: date, end: date) -> DailySpendPage:
        return unwrap(
            self.proxy.transport.get(
                "/team/daily/activity",
                headers=self.proxy.transport.master,
                params=TeamDailySpendParams(start_date=start.isoformat(), end_date=end.isoformat(), team_ids=team_id),
                response_type=DailySpendPage,
            )
        )

    @step("Delete the internal user")
    def delete_user(self, user_id: str) -> None:
        _ = unwrap(
            self.proxy.transport.post(
                "/user/delete",
                headers=self.proxy.transport.master,
                json=UserDeleteBody(user_ids=[user_id]),
                response_type=UserDeleteResponse,
            )
        )

    @step("Generate a virtual key with {body}")
    def generate_key_record(self, body: KeyGenerateBody) -> KeyGenerateResponse:
        return unwrap(
            self.proxy.transport.post(
                "/key/generate",
                headers=self.proxy.transport.master,
                json=body,
                response_type=KeyGenerateResponse,
            )
        )

    @step('Send a /chat/completions request to {model} with the prompt "{content}"')
    def send_chat(self, key: str, model: str, content: str, *, max_tokens: int) -> StreamingResponse:
        return self.proxy.transport.send(
            "/chat/completions",
            headers=self.proxy.transport.bearer(key),
            json=_chat_body(model, content, max_tokens=max_tokens),
        )

    @step('Send a /queue/chat/completions request to {model} with the prompt "{content}"')
    def send_queued_chat(self, key: str, model: str, content: str, *, max_tokens: int) -> StreamingResponse:
        return self.proxy.transport.send(
            "/queue/chat/completions",
            headers=self.proxy.transport.bearer(key),
            json=QueuedChatBody(
                model=model,
                messages=[ChatMessage(role="user", content=content)],
                max_tokens=max_tokens,
            ),
        )

    @step('Send a /v1/messages request to {model} with the prompt "{content}"')
    def send_messages(self, key: str, model: str, content: str, *, max_tokens: int) -> StreamingResponse:
        return self.proxy.transport.send(
            "/v1/messages",
            headers=self.proxy.transport.bearer(key),
            json=AnthropicMessagesBody(
                model=model,
                messages=[ChatMessage(role="user", content=content)],
                max_tokens=max_tokens,
            ),
        )

    @step('Send a /v1/responses request to {model} with the prompt "{content}"')
    def send_responses(self, key: str, model: str, content: str) -> StreamingResponse:
        return self.send_responses_with_headers(self.proxy.transport.bearer(key), model, content)

    @step('Send a /v1/responses request to {model} with custom headers and the prompt "{content}"')
    def send_responses_with_headers(self, headers: AuthHeaders, model: str, content: str) -> StreamingResponse:
        return self.proxy.transport.send(
            "/v1/responses",
            headers=headers,
            json=ResponsesBody(model=model, input=content),
        )

    @step('Send an /embeddings request to {model} for "{content}"')
    def send_embed(self, key: str, model: str, content: str) -> StreamingResponse:
        return self.proxy.transport.send(
            "/embeddings",
            headers=self.proxy.transport.bearer(key),
            json=EmbedBody(model=model, input=content),
        )

    @step('Send a Gemini generateContent request to {model} through /gemini with the prompt "{content}"')
    def send_gemini_generate(self, key: str, model: str, content: str, *, max_tokens: int) -> StreamingResponse:
        return self.proxy.transport.send(
            f"/gemini/v1beta/models/{model}:generateContent",
            headers=GeminiApiKeyHeaders(x_goog_api_key=key),
            json=GeminiGenerateBody(
                contents=[GeminiContent(parts=[GeminiPart(text=content)])],
                generationConfig=GeminiGenerationConfig(maxOutputTokens=max_tokens),
            ),
        )

    @step("Upload a batch input file for {model} to /v1/files")
    def upload_batch_file(self, key: str, model: str, content: bytes) -> FileObject:
        return unwrap(
            self.proxy.transport.upload(
                "/v1/files",
                headers=self.proxy.transport.bearer(key),
                form=FileUploadForm(purpose="batch"),
                filename="key_attribution.jsonl",
                content=content,
                params=ModelQuery(model=model),
                response_type=FileObject,
            )
        )

    @step("Create a batch for {body.model} on /v1/batches")
    def create_batch(self, key: str, body: BatchCreateBody) -> BatchObject:
        return unwrap(
            self.proxy.transport.post(
                "/v1/batches",
                headers=self.proxy.transport.bearer(key),
                json=body,
                response_type=BatchObject,
            )
        )

    @step("Retrieve the {provider} batch from /v1/batches")
    def retrieve_batch(self, key: str, batch_id: str, *, provider: str) -> BatchObject:
        return unwrap(
            self.proxy.transport.get(
                f"/v1/batches/{batch_id}",
                headers=self.proxy.transport.bearer(key),
                params=ProviderQuery(provider=provider),
                response_type=BatchObject,
            )
        )

    @step("Post a callback log for {payload.model} to /v1/rust_control_plane/logs")
    def replay_callback_log(self, key: str, payload: CallbackLogPayload) -> CallbackLogsResponse:
        return unwrap(
            self.proxy.transport.post(
                "/v1/rust_control_plane/logs",
                headers=self.proxy.transport.bearer(key),
                json=CallbackLogsRequest(records=[CallbackLogRecord(standard_logging_payload=payload)]),
                response_type=CallbackLogsResponse,
            )
        )

    @step("Run a health check on {model} with /health")
    def health(self, model: str) -> ProbeResult:
        return self.proxy.transport.probe("/health", params=HealthParams(model=model))

    @step("Read the key's daily activity from /user/daily/activity")
    def daily_activity_for_key(self, token: str, *, start: datetime, end: datetime) -> DailyActivityKeyBreakdown | None:
        return self._key_breakdown("/user/daily/activity", token, start=start, end=end)

    @step("Read the key's usage export row from /user/daily/activity/aggregated")
    def usage_export_row_for_key(
        self, token: str, *, start: datetime, end: datetime
    ) -> DailyActivityKeyBreakdown | None:
        """The key's row on /user/daily/activity/aggregated, the response the
        dashboard's Export Usage Data CSV serializes."""
        return self._key_breakdown("/user/daily/activity/aggregated", token, start=start, end=end)

    def _key_breakdown(
        self, route: str, token: str, *, start: datetime, end: datetime
    ) -> DailyActivityKeyBreakdown | None:
        response: Final = unwrap(
            self.proxy.transport.get(
                route,
                headers=self.proxy.transport.master,
                params=DailyActivityParams(
                    start_date=start.strftime("%Y-%m-%d"),
                    end_date=end.strftime("%Y-%m-%d"),
                    api_key=token,
                ),
                response_type=DailyActivityResponse,
            )
        )
        return next(
            (row.breakdown.api_keys[token] for row in response.results if token in row.breakdown.api_keys),
            None,
        )

    @step("Wait for at least {min_requests} of the key's requests in /user/daily/activity")
    def poll_daily_activity_for_key(
        self, token: str, *, start: datetime, end: datetime, min_requests: int
    ) -> DailyActivityKeyBreakdown | None:
        return self._poll_key_breakdown(lambda: self.daily_activity_for_key(token, start=start, end=end), min_requests)

    @step("Wait for at least {min_requests} of the key's requests in /user/daily/activity/aggregated")
    def poll_usage_export_row_for_key(
        self, token: str, *, start: datetime, end: datetime, min_requests: int
    ) -> DailyActivityKeyBreakdown | None:
        return self._poll_key_breakdown(
            lambda: self.usage_export_row_for_key(token, start=start, end=end), min_requests
        )

    def _poll_key_breakdown(
        self, fetch: Callable[[], DailyActivityKeyBreakdown | None], min_requests: int
    ) -> DailyActivityKeyBreakdown | None:
        outcome: Final = await_converged(
            fetch,
            converged=lambda found: found is not None and found.metrics.api_requests >= min_requests,
            timeout=self.proxy.poll_timeout,
            interval=self.proxy.poll_interval,
            now=time.monotonic,
            sleep=time.sleep,
        )
        return outcome.result if isinstance(outcome, Converged) else outcome.last_result

    @step("Read the OpenAPI schema from /openapi.json")
    def openapi(self) -> OpenAPISchema:
        return unwrap(
            self.proxy.transport.get(
                "/openapi.json",
                headers=self.proxy.transport.master,
                params=NoBody(),
                response_type=OpenAPISchema,
            )
        )


def build_client(proxy: ProxyClient) -> SpendClient:
    return SpendClient(proxy=proxy)
