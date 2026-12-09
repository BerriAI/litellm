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
from contextlib import contextmanager
from typing import Final, Iterator, List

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


@contextmanager
def _suppress_botocore_wire_logging() -> Iterator[None]:
    """Raise botocore wire-level loggers to WARNING for the duration of the block.

    At DEBUG level botocore logs full request bodies (including email content)
    and signed Authorization headers. When IRSA is in use it also logs the STS
    response, which contains the temporary secret access key and session token.
    Those values survive LiteLLM's text redaction and appear in JSON debug logs.
    """
    saved: Final = {name: logging.getLogger(name).level for name in _BOTOCORE_WIRE_LOGGERS}
    for name in _BOTOCORE_WIRE_LOGGERS:
        logging.getLogger(name).setLevel(max(saved[name], logging.WARNING))
    try:
        yield
    finally:
        for name, level in saved.items():
            logging.getLogger(name).setLevel(level)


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
            raise ValueError(
                f"AWS_SES_ENDPOINT_URL must use HTTPS, got: {raw_endpoint!r}"
            )
        self.endpoint_url: Final = raw_endpoint
        verbose_logger.debug("SES Email Logger initialized for region=%s", self.region)

    def _make_ses_client(self) -> object:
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
        return session.client(  # type: ignore[no-any-return]
            "sesv2",
            region_name=self.region,
            endpoint_url=self.endpoint_url,
            config=Config(ignore_configured_endpoint_urls=True),
        )

    async def send_email(
        self,
        from_email: str,
        to_email: List[str],
        subject: str,
        html_body: str,
    ) -> None:
        if not self.sender_email:
            raise ValueError(
                "AWS_SES_SENDER_EMAIL is not set. Set it to a sender address verified in SES."
            )

        sender: Final = self.sender_email
        recipient_count: Final = len(to_email)
        verbose_logger.debug(
            "Sending email via AWS SES from %s to %d recipient(s) region=%s",
            sender,
            recipient_count,
            self.region,
        )

        client: Final = self._make_ses_client()

        def _send() -> None:
            with _suppress_botocore_wire_logging():
                response: Final = client.send_email(  # type: ignore[attr-defined]
                    FromEmailAddress=sender,
                    Destination={"ToAddresses": to_email},
                    Content={
                        "Simple": {
                            "Subject": {"Data": subject, "Charset": "UTF-8"},
                            "Body": {"Html": {"Data": html_body, "Charset": "UTF-8"}},
                        }
                    },
                )
            message_id: Final = response.get("MessageId", "unknown")  # type: ignore[union-attr]
            verbose_logger.debug(
                "SES email sent successfully message_id=%s recipient_count=%d",
                message_id,
                recipient_count,
            )

        await asyncio.to_thread(_send)
