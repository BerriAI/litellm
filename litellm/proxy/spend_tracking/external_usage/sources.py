from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Final, Literal, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

Provider: TypeAlias = Literal["claude_code", "cursor"]


@dataclass(frozen=True, slots=True)
class Usage:
    email: str
    model: str
    spend: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0


class UsageSource(ABC):
    provider: Provider
    base_url: str

    def __init__(self, client: httpx.AsyncClient, api_key: str, base_url: str | None = None) -> None:
        self.client = client
        self.api_key = api_key
        self.url = (base_url or self.base_url).rstrip("/")

    @abstractmethod
    def fetch_day(self, day: date) -> AsyncIterator[Usage]: ...


class _ClaudeActor(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["user_actor", "api_actor"]
    email_address: str | None = None


class _ClaudeTokens(BaseModel):
    model_config = ConfigDict(frozen=True)
    input: int = Field(ge=0)
    output: int = Field(ge=0)
    cache_read: int = Field(ge=0)
    cache_creation: int = Field(ge=0)


class _EstimatedCost(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    amount: float = Field(ge=0)
    currency: Literal["USD"]


class _ClaudeModel(BaseModel):
    model_config = ConfigDict(frozen=True)
    model: str = Field(min_length=1, max_length=256)
    tokens: _ClaudeTokens
    estimated_cost: _EstimatedCost

    def usage(self, email: str) -> Usage:
        return Usage(
            email,
            self.model,
            self.estimated_cost.amount / 100,
            self.tokens.input,
            self.tokens.output,
            self.tokens.cache_read,
            self.tokens.cache_creation,
        )


class _ClaudeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    actor: _ClaudeActor
    model_breakdown: tuple[_ClaudeModel, ...]


class _ClaudePage(BaseModel):
    model_config = ConfigDict(frozen=True)
    data: tuple[_ClaudeRecord, ...]
    next_page: str | None = None
    has_more: bool

    @model_validator(mode="after")
    def require_cursor(self) -> "_ClaudePage":
        if self.has_more and not self.next_page:
            raise ValueError("Claude Code response was missing the next page cursor")
        return self


class ClaudeCodeUsageSource(UsageSource):
    provider: Provider = "claude_code"
    base_url = "https://api.anthropic.com"

    async def fetch_day(self, day: date) -> AsyncIterator[Usage]:
        cursor: str | None = None  # rebind-ok: vendor pagination cursor advances after each page
        for _ in range(1000):
            response = await self.client.get(
                f"{self.url}/v1/organizations/usage_report/claude_code",
                params={"starting_at": day.isoformat(), "limit": 1000, **({"page": cursor} if cursor else {})},
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            )
            page = _ClaudePage.model_validate_json(response.raise_for_status().content)
            for record in page.data:
                email = record.actor.email_address
                if record.actor.type == "user_actor" and email:
                    for model in record.model_breakdown:
                        yield model.usage(email)
            if not page.has_more:
                return
            if page.next_page == cursor:
                raise ValueError("Claude Code response repeated its page cursor")
            cursor = page.next_page
        raise ValueError("Claude Code usage exceeded the page limit")


class _CursorTokens(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    inputTokens: int = Field(ge=0)
    outputTokens: int = Field(ge=0)
    cacheReadTokens: int = Field(ge=0)
    cacheWriteTokens: int = Field(ge=0)
    totalCents: float = Field(ge=0)


class _CursorEvent(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    timestamp: int
    userEmail: str | None = None
    model: str | None = Field(default=None, max_length=256)
    chargedCents: float | None = Field(default=None, ge=0)
    tokenUsage: _CursorTokens | None = None
    product: str = "cursor"

    def usage(self, first_ms: int, last_ms: int) -> Usage | None:
        if not first_ms <= self.timestamp <= last_ms or not self.userEmail or not self.model:
            return None
        if self.product != "cursor":
            return None
        tokens: Final = self.tokenUsage
        cents: Final = self.chargedCents if self.chargedCents is not None else (tokens.totalCents if tokens else 0)
        if tokens is None:
            return Usage(self.userEmail, self.model, cents / 100, requests=1)
        return Usage(
            self.userEmail,
            self.model,
            cents / 100,
            tokens.inputTokens,
            tokens.outputTokens,
            tokens.cacheReadTokens,
            tokens.cacheWriteTokens,
            1,
        )


class _CursorPagination(BaseModel):
    model_config = ConfigDict(frozen=True)
    hasNextPage: bool


class _CursorPage(BaseModel):
    model_config = ConfigDict(frozen=True)
    usageEvents: tuple[_CursorEvent, ...]
    pagination: _CursorPagination


class CursorUsageSource(UsageSource):
    provider: Provider = "cursor"
    base_url = "https://api.cursor.com"

    async def fetch_day(self, day: date) -> AsyncIterator[Usage]:
        start: Final = datetime.combine(day, time.min, timezone.utc)
        first_ms: Final = int(start.timestamp()) * 1000
        last_ms: Final = int((start + timedelta(days=1)).timestamp()) * 1000 - 1
        for page_number in range(1, 1001):
            response = await self.client.post(
                f"{self.url}/teams/filtered-usage-events",
                auth=httpx.BasicAuth(self.api_key, ""),
                json={"startDate": first_ms, "endDate": last_ms, "page": page_number, "pageSize": 1000},
            )
            page = _CursorPage.model_validate_json(response.raise_for_status().content)
            for event in page.usageEvents:
                if (usage := event.usage(first_ms, last_ms)) is not None:
                    yield usage
            if not page.pagination.hasNextPage:
                return
        raise ValueError("Cursor usage exceeded the page limit")
