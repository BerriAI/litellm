from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared client factory has untyped params
)
from litellm.secret_managers.main import get_secret_str

from .sources import ClaudeCodeUsageSource, CursorUsageSource, Provider, UsageSource
from .store import pull_days, write_daily_usage

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


class AdminSourceSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    api_key: SecretStr
    base_url: str | None = None


class ExternalUsageSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    claude_code: AdminSourceSettings | None = None
    cursor: AdminSourceSettings | None = None
    claude_code_otel: bool = False
    lookback_days: int = Field(default=3, ge=1, le=31)
    user_mapping: Mapping[str, str] = Field(default_factory=dict)

    @property
    def admin_sources(self) -> tuple[tuple[type[UsageSource], AdminSourceSettings], ...]:
        return (
            *(((ClaudeCodeUsageSource, self.claude_code),) if self.claude_code is not None else ()),
            *(((CursorUsageSource, self.cursor),) if self.cursor is not None else ()),
        )


def external_usage_settings(settings: Mapping[str, object]) -> ExternalUsageSettings:
    config: Final = settings.get("external_usage_sources")
    return ExternalUsageSettings() if config is None else ExternalUsageSettings.model_validate(config)


class PullResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: Provider
    rows_written: int
    failed: bool


async def _pull_source(
    prisma: "PrismaClient",
    http: httpx.AsyncClient,
    adapter: type[UsageSource],
    config: AdminSourceSettings,
    settings: ExternalUsageSettings,
) -> PullResult:
    rows_written = 0  # rebind-ok: counts persisted rows even when a later day fails
    try:
        value: Final = config.api_key.get_secret_value()
        key: Final = get_secret_str(value) if value.startswith("os.environ/") else value
        if not key:
            raise ValueError("External usage API key is unavailable")
        source: Final = adapter(http, key, config.base_url)
        for day in pull_days(datetime.now(timezone.utc).date(), settings.lookback_days):
            usage = tuple([row async for row in source.fetch_day(day)])
            rows_written += await write_daily_usage(
                prisma, source.provider, day, usage, user_mapping=settings.user_mapping
            )
    except (httpx.HTTPError, ValidationError, ValueError) as exc:
        verbose_proxy_logger.warning("External usage pull failed for %s (%s)", adapter.provider, type(exc).__name__)
        return PullResult(provider=adapter.provider, rows_written=rows_written, failed=True)
    return PullResult(provider=adapter.provider, rows_written=rows_written, failed=False)


async def pull_external_usage(prisma: "PrismaClient", settings: ExternalUsageSettings) -> tuple[PullResult, ...]:
    http: Final = get_async_httpx_client(
        llm_provider="external_usage", params={"timeout": 30, "follow_redirects": False}
    ).client
    return tuple(
        [await _pull_source(prisma, http, adapter, config, settings) for adapter, config in settings.admin_sources]
    )
