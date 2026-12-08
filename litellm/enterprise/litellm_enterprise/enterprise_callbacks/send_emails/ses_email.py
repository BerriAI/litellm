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
- AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN: static creds;
  omit to use instance profile / IRSA / environment-provided credentials.
"""

import asyncio
import os
from typing import Final, List

from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache

from .base_email import BaseEmailLogger


class SESEmailLogger(BaseEmailLogger):
    """
    Send emails using AWS SES v2 SendEmail API.

    Required env vars:
    - AWS_SES_SENDER_EMAIL

    Optional env vars:
    - AWS_REGION_NAME
    """

    def __init__(self, internal_usage_cache: DualCache | None = None, **kwargs: object) -> None:
        super().__init__(internal_usage_cache=internal_usage_cache, **kwargs)
        self.sender_email: Final = os.getenv("AWS_SES_SENDER_EMAIL")
        self.region: Final = os.getenv("AWS_REGION_NAME") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        verbose_logger.debug("SES Email Logger initialized for region=%s", self.region)

    def _make_ses_client(self) -> object:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "boto3 is required to send email via AWS SES. Install it with: pip install boto3"
            ) from exc
        return boto3.client("sesv2", region_name=self.region)  # type: ignore[no-any-return]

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
        verbose_logger.debug(
            "Sending email via AWS SES from %s to %s subject=%r region=%s",
            sender,
            to_email,
            subject,
            self.region,
        )

        client: Final = self._make_ses_client()

        def _send() -> None:
            client.send_email(  # type: ignore[attr-defined]
                FromEmailAddress=sender,
                Destination={"ToAddresses": to_email},
                Content={
                    "Simple": {
                        "Subject": {"Data": subject, "Charset": "UTF-8"},
                        "Body": {"Html": {"Data": html_body, "Charset": "UTF-8"}},
                    }
                },
            )

        await asyncio.to_thread(_send)
        verbose_logger.debug("SES email sent successfully to %s", to_email)
