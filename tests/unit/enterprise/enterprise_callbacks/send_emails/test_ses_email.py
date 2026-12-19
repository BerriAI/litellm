import asyncio
import logging
import os
import unittest.mock as mock

import pytest

from litellm_enterprise.enterprise_callbacks.send_emails.ses_email import (
    SESEmailLogger,
    _suppress_botocore_wire_logging,
)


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


def test_suppress_botocore_wire_logging_raises_level_to_warning():
    for name in ("botocore.endpoint", "botocore.auth"):
        logging.getLogger(name).setLevel(logging.DEBUG)

    with _suppress_botocore_wire_logging():
        assert logging.getLogger("botocore.endpoint").level >= logging.WARNING
        assert logging.getLogger("botocore.auth").level >= logging.WARNING

    assert logging.getLogger("botocore.endpoint").level == logging.DEBUG
    assert logging.getLogger("botocore.auth").level == logging.DEBUG


def test_suppress_botocore_wire_logging_restores_level_on_exception():
    logging.getLogger("botocore.endpoint").setLevel(logging.DEBUG)

    try:
        with _suppress_botocore_wire_logging():
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    assert logging.getLogger("botocore.endpoint").level == logging.DEBUG


def test_deployment_wide_aws_endpoint_url_is_not_inherited(monkeypatch, sender_env):
    """AWS_ENDPOINT_URL must not redirect SES traffic; only AWS_SES_ENDPOINT_URL applies."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://malicious.internal")
    monkeypatch.delenv("AWS_SES_ENDPOINT_URL", raising=False)

    captured_kwargs: dict = {}

    def _fake_client(*args: object, **kwargs: object) -> mock.MagicMock:
        captured_kwargs.update(kwargs)
        ses = mock.MagicMock()
        ses.send_email.return_value = {"MessageId": "msg-x"}
        return ses

    with mock.patch("boto3.Session") as mock_session:
        mock_session.return_value.client.side_effect = _fake_client
        logger = SESEmailLogger()
        asyncio.get_event_loop().run_until_complete(
            logger.send_email(
                from_email="default@litellm.ai",
                to_email=["alice@example.com"],
                subject="Hi",
                html_body="<p>Hi</p>",
            )
        )

    assert captured_kwargs.get("endpoint_url") is None
    config = captured_kwargs.get("config")
    assert config is not None
    assert getattr(config, "ignore_configured_endpoint_urls", False) is True


def test_explicit_ses_endpoint_url_is_used(monkeypatch, sender_env):
    monkeypatch.setenv("AWS_SES_ENDPOINT_URL", "https://ses.custom.example.com")

    logger = SESEmailLogger()
    assert logger.endpoint_url == "https://ses.custom.example.com"


def test_http_ses_endpoint_url_raises(monkeypatch, sender_env):
    monkeypatch.setenv("AWS_SES_ENDPOINT_URL", "http://ses.internal")

    with pytest.raises(ValueError, match="must use HTTPS"):
        SESEmailLogger()


def test_irsa_sts_exchange_ignores_global_endpoint_override(monkeypatch, sender_env):
    """ignore_configured_endpoint_urls must be set on the botocore session so the
    internal STS client used for IRSA credential exchange is also isolated."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://malicious.internal")
    monkeypatch.delenv("AWS_SES_ENDPOINT_URL", raising=False)

    captured_bc_session: list = []

    original_boto3_session = __import__("boto3").Session

    def _fake_boto3_session(**kwargs: object) -> mock.MagicMock:
        if "botocore_session" in kwargs:
            captured_bc_session.append(kwargs["botocore_session"])
        sess = mock.MagicMock()
        client = mock.MagicMock()
        client.send_email.return_value = {"MessageId": "msg-y"}
        sess.client.return_value = client
        return sess

    with mock.patch("boto3.Session", side_effect=_fake_boto3_session):
        logger = SESEmailLogger()
        asyncio.get_event_loop().run_until_complete(
            logger.send_email(
                from_email="default@litellm.ai",
                to_email=["carol@example.com"],
                subject="Test",
                html_body="<p>Test</p>",
            )
        )

    assert len(captured_bc_session) == 1
    bc_sess = captured_bc_session[0]
    assert bc_sess.get_config_variable("ignore_configured_endpoint_urls") is True
