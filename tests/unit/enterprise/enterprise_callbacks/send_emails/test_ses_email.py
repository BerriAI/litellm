import asyncio
import os
import unittest.mock as mock

import pytest

from litellm_enterprise.enterprise_callbacks.send_emails.ses_email import SESEmailLogger


@pytest.fixture()
def sender_env(monkeypatch):
    monkeypatch.setenv("AWS_SES_SENDER_EMAIL", "sender@example.com")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


def _make_logger_with_mock_client(sender_env, boto3_client_mock):
    logger = SESEmailLogger()
    logger._make_ses_client = mock.MagicMock(return_value=boto3_client_mock)
    return logger


@pytest.mark.asyncio
async def test_send_email_calls_ses_send_email(sender_env):
    ses_client = mock.MagicMock()
    ses_client.send_email.return_value = {"MessageId": "msg-001"}
    logger = _make_logger_with_mock_client(sender_env, ses_client)

    await logger.send_email(
        from_email="default@litellm.ai",
        to_email=["alice@example.com"],
        subject="Hello",
        html_body="<p>Hi</p>",
    )

    ses_client.send_email.assert_called_once()
    call_kwargs = ses_client.send_email.call_args[1]
    assert call_kwargs["FromEmailAddress"] == "sender@example.com"
    assert call_kwargs["Destination"] == {"ToAddresses": ["alice@example.com"]}
    assert call_kwargs["Content"]["Simple"]["Subject"]["Data"] == "Hello"
    assert call_kwargs["Content"]["Simple"]["Body"]["Html"]["Data"] == "<p>Hi</p>"


@pytest.mark.asyncio
async def test_send_email_multiple_recipients(sender_env):
    ses_client = mock.MagicMock()
    ses_client.send_email.return_value = {"MessageId": "msg-002"}
    logger = _make_logger_with_mock_client(sender_env, ses_client)

    to = ["a@example.com", "b@example.com"]
    await logger.send_email(
        from_email="default@litellm.ai",
        to_email=to,
        subject="Budget alert",
        html_body="<p>Budget crossed</p>",
    )

    call_kwargs = ses_client.send_email.call_args[1]
    assert call_kwargs["Destination"]["ToAddresses"] == to


@pytest.mark.asyncio
async def test_send_email_raises_when_sender_not_set(monkeypatch):
    monkeypatch.delenv("AWS_SES_SENDER_EMAIL", raising=False)
    logger = SESEmailLogger()

    with pytest.raises(ValueError, match="AWS_SES_SENDER_EMAIL is not set"):
        await logger.send_email(
            from_email="default@litellm.ai",
            to_email=["alice@example.com"],
            subject="Hi",
            html_body="<p>Hi</p>",
        )


@pytest.mark.asyncio
async def test_uses_sender_email_env_not_from_email_argument(sender_env):
    """The from_email arg is what the base class passes; SES always uses the env-configured sender."""
    ses_client = mock.MagicMock()
    ses_client.send_email.return_value = {"MessageId": "msg-003"}
    logger = _make_logger_with_mock_client(sender_env, ses_client)

    await logger.send_email(
        from_email="notifications@alerts.litellm.ai",
        to_email=["bob@example.com"],
        subject="Invite",
        html_body="<p>Welcome</p>",
    )

    call_kwargs = ses_client.send_email.call_args[1]
    assert call_kwargs["FromEmailAddress"] == "sender@example.com"


def test_region_defaults_to_us_east_1(monkeypatch):
    monkeypatch.setenv("AWS_SES_SENDER_EMAIL", "sender@example.com")
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    logger = SESEmailLogger()
    assert logger.region == "us-east-1"


def test_region_reads_aws_region_name(monkeypatch):
    monkeypatch.setenv("AWS_SES_SENDER_EMAIL", "sender@example.com")
    monkeypatch.setenv("AWS_REGION_NAME", "eu-west-1")

    logger = SESEmailLogger()
    assert logger.region == "eu-west-1"
