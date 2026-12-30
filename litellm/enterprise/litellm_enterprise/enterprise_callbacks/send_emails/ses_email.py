"""
LiteLLM x AWS SES email integration.

Uses the SES v2 SendEmail API with the same AWS credential handling LiteLLM
uses for Bedrock: boto3 picks up IAM roles, IRSA, instance profiles, and
the standard AWS_* environment variables automatically, so no SMTP credentials
are needed.

Docs: https://docs.aws.amazon.com/ses/latest/APIReference-V2/API_SendEmail.html

Required env vars:
- AWS_SES_SENDER_EMAIL: verified sender address in SES

Optional env vars:
- AWS_REGION_NAME (or the standard AWS_DEFAULT_REGION) for the SES endpoint
  region. Falls back to us-east-1 when unset.
- AWS_SES_ENDPOINT_URL: explicit SES endpoint override (must be HTTPS). When
  unset, the default regional SES endpoint is used. Any deployment-wide
  AWS_ENDPOINT_URL is intentionally ignored so that overrides for other AWS
  services cannot redirect email traffic.
- AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN: static creds;
  omit to use instance profile / IRSA / environment-provided credentials.
"""

import asyncio
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Protocol

from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache

from .base_email import BaseEmailLogger

_BOTOCORE_WIRE_LOGGERS: Final = (
    "botocore.endpoint",
    "botocore.auth",
    "botocore.parsers",
    "botocore.serialize",
    "botocore.hooks",
)
_sending_email: Final[ContextVar[bool]] = ContextVar("ses_sending_email", default=False)


class _DropWireLogsWhileSending(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not _sending_email.get()


_WIRE_LOG_FILTER: Final = _DropWireLogsWhileSending()


@contextmanager
def _without_wire_logs() -> Iterator[None]:
    """Botocore's debug logs carry the email body, signed headers, and IRSA credentials. Only this
    send's records are dropped, so overlapping sends and other AWS calls keep their own logging."""
    for name in _BOTOCORE_WIRE_LOGGERS:
        logging.getLogger(name).addFilter(_WIRE_LOG_FILTER)
    token: Final = _sending_email.set(True)
    try:
        yield
    finally:
        _sending_email.reset(token)


class _SesClient(Protocol):
    def send_email(
        self,
        *,
        FromEmailAddress: str,
        Destination: Mapping[str, Sequence[str]],
        Content: Mapping[str, object],
    ) -> Mapping[str, object]: ...


def _failure_reason(error: Exception) -> str:
    from botocore.exceptions import ClientError

    if isinstance(error, ClientError):
        return str(error.response.get("Error", {}).get("Code", "ClientError"))
    return type(error).__name__


class SESEmailLogger(BaseEmailLogger):
    """
    Send emails using AWS SES v2 SendEmail API.

    Required env vars:
    - AWS_SES_SENDER_EMAIL

    Optional env vars:
    - AWS_REGION_NAME, AWS_SES_ENDPOINT_URL
    """

    def __init__(self, internal_usage_cache: DualCache | None = None, **kwargs: object) -> None:
        super().__init__(internal_usage_cache=internal_usage_cache, **kwargs)
        self.sender_email: Final = os.getenv("AWS_SES_SENDER_EMAIL")
        self.region: Final = os.getenv("AWS_REGION_NAME") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        raw_endpoint: Final = os.getenv("AWS_SES_ENDPOINT_URL") or None
        if raw_endpoint is not None and not raw_endpoint.lower().startswith("https://"):
            raise ValueError(f"AWS_SES_ENDPOINT_URL must use HTTPS, got: {raw_endpoint!r}")
        self.endpoint_url: Final = raw_endpoint
        verbose_logger.debug("SES Email Logger initialized for region=%s", self.region)

    def _make_ses_client(self) -> _SesClient:
        try:
            import boto3
            import botocore.session
            from botocore.config import Config
        except ImportError as exc:
            raise ImportError(
                "boto3 is required to send email via AWS SES. Install it with: pip install boto3"
            ) from exc
        # Apply ignore_configured_endpoint_urls at the botocore session level so the
        # setting also covers the internal STS client used for IRSA credential exchange,
        # not just the SES client itself.
        bc_session: Final = botocore.session.Session()
        bc_session.set_config_variable("ignore_configured_endpoint_urls", True)
        session: Final = boto3.Session(botocore_session=bc_session)
        return session.client(
            "sesv2",
            region_name=self.region,
            endpoint_url=self.endpoint_url,
            config=Config(ignore_configured_endpoint_urls=True),
        )

    def _send_to_each(self, sender: str, to_email: Sequence[str], subject: str, html_body: str) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        content: Final = {
            "Simple": {
                "Subject": {"Data": subject, "Charset": "UTF-8"},
                "Body": {"Html": {"Data": html_body, "Charset": "UTF-8"}},
            }
        }
        with _without_wire_logs():
            client: Final = self._make_ses_client()

            def failure_for(recipient: str) -> Exception | None:
                try:
                    client.send_email(
                        FromEmailAddress=sender, Destination={"ToAddresses": [recipient]}, Content=content
                    )
                except (BotoCoreError, ClientError) as error:
                    return error
                return None

            failures: Final = tuple(error for error in map(failure_for, to_email) if error is not None)
        if failures:
            raise RuntimeError(
                f"AWS SES did not accept the email for {len(failures)} of {len(to_email)} recipient(s): "
                f"{', '.join(sorted(frozenset(map(_failure_reason, failures))))}"
            ) from failures[0]

    async def send_email(
        self,
        from_email: str,
        to_email: list[str],
        subject: str,
        html_body: str,
    ) -> None:
        if not self.sender_email:
            raise ValueError("AWS_SES_SENDER_EMAIL is not set. Set it to a sender address verified in SES.")
        await asyncio.to_thread(self._send_to_each, self.sender_email, tuple(to_email), subject, html_body)
        verbose_logger.debug("AWS SES accepted the email for %d recipient(s)", len(to_email))
