"""Types for the Hide Secrets guardrail."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .base import GuardrailConfigModel


class HideSecretsCleanScanCache(BaseModel):
    """Redis connection for the clean-scan digests Hide Secrets shares across workers and pods. Fields past the
    ones listed (``url``, ``ssl``, sentinel or cluster settings) go to the Redis client as they do for
    ``coordination_redis``, and ``os.environ/`` references resolve at startup."""

    model_config = ConfigDict(extra="allow", frozen=True)

    host: str | None = Field(default=None, description="Redis host")
    port: int | str | None = Field(default=None, description="Redis port")
    password: str | None = Field(default=None, description="Redis password")
    ttl_seconds: int = Field(
        default=86400,
        gt=0,
        description="How long a clean-scan digest stays shared in Redis, in seconds (default one day)",
    )
    socket_timeout: float = Field(
        default=1.0,
        gt=0,
        description="Seconds to wait on Redis before the guardrail treats the lookup as a miss and scans",
    )


class HideSecretsGuardrailConfigModel(GuardrailConfigModel):
    """Configuration for the Hide Secrets guardrail. Detection runs in-process
    on the detect-secrets library; ``detect_secrets_config`` overrides the
    bundled plugin set."""

    detect_secrets_config: dict | None = Field(  # mutable-ok: UI type derivation maps dict to "object"
        default=None,
        description="Optional detect-secrets configuration: plugins_used replaces the bundled plugin set, plugins_removed drops detectors from the plugin set, filters_used sets filters",
    )
    scan_timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Longest a request's secret scan may take, in seconds. Unset means no limit",
    )
    scan_timeout_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description=(
            "What happens when a scan passes scan_timeout_seconds. 'fail_closed' (default) refuses the request "
            "with a 503. 'fail_open' logs a critical error and forwards the request unredacted"
        ),
    )
    clean_scan_cache: HideSecretsCleanScanCache | None = Field(
        default=None,
        description=(
            "Redis that shares the sha256 digests of texts that scanned clean across workers and pods, so a text "
            "is scanned once. Holds no text and no secret. Unset keeps the cache per worker"
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Hide Secrets"
