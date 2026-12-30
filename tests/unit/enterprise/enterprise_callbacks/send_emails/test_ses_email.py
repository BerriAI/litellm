import logging
import threading
from collections.abc import Callable
from typing import Final
from unittest import mock

import pytest
from botocore.exceptions import ClientError
from litellm_enterprise.enterprise_callbacks.send_emails.ses_email import SESEmailLogger

from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_BODY: Final = "<p>Your invite link</p>"


class _FakeSes:
    def __init__(self, on_send: Callable[[str], None] = lambda recipient: None) -> None:
        self.on_send: Final = on_send
        self.sent: Final[list[dict]] = []

    def send_email(self, **request) -> dict[str, str]:
        self.on_send(request["Destination"]["ToAddresses"][0])
        self.sent.append(request)
        return {"MessageId": "msg-1"}


class _SesLogger(SESEmailLogger):
    def __init__(self, client: _FakeSes) -> None:
        super().__init__()
        self.client: Final = client
        self.client_thread: threading.Thread | None = None

    def _make_ses_client(self) -> _FakeSes:
        self.client_thread = threading.current_thread()
        return self.client


@pytest.fixture(autouse=True)
def ses_env(monkeypatch):
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_SES_SENDER_EMAIL", "sender@example.com")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.delenv("AWS_SES_ENDPOINT_URL", raising=False)


async def _send(logger: SESEmailLogger, *recipients: str) -> None:
    await logger.send_email(
        from_email="notifications@alerts.litellm.ai", to_email=list(recipients), subject="Hello", html_body=_BODY
    )


@pytest.mark.asyncio
async def test_sends_the_email_from_the_configured_sender():
    ses: Final = _FakeSes()
    await _send(_SesLogger(ses), "alice@example.com")

    assert ses.sent == [
        {
            "FromEmailAddress": "sender@example.com",
            "Destination": {"ToAddresses": ["alice@example.com"]},
            "Content": {
                "Simple": {
                    "Subject": {"Data": "Hello", "Charset": "UTF-8"},
                    "Body": {"Html": {"Data": _BODY, "Charset": "UTF-8"}},
                }
            },
        }
    ]


@pytest.mark.asyncio
async def test_each_recipient_gets_an_email_that_names_only_them():
    ses: Final = _FakeSes()
    await _send(_SesLogger(ses), "a@example.com", "b@example.com")

    assert [request["Destination"] for request in ses.sent] == [
        {"ToAddresses": ["a@example.com"]},
        {"ToAddresses": ["b@example.com"]},
    ]


@pytest.mark.asyncio
async def test_a_refused_recipient_does_not_stop_the_others_and_is_still_reported():
    def refuse_first(recipient: str) -> None:
        if recipient == "a@example.com":
            raise ClientError({"Error": {"Code": "MessageRejected", "Message": f"{recipient} refused"}}, "SendEmail")

    ses: Final = _FakeSes(refuse_first)
    with pytest.raises(RuntimeError, match=r"1 of 2 recipient\(s\): MessageRejected") as raised:
        await _send(_SesLogger(ses), "a@example.com", "b@example.com")

    assert "a@example.com" not in str(raised.value)
    assert [request["Destination"]["ToAddresses"] for request in ses.sent] == [["b@example.com"]]


@pytest.mark.asyncio
async def test_the_aws_client_is_created_off_the_event_loop():
    logger: Final = _SesLogger(_FakeSes())
    await _send(logger, "alice@example.com")
    assert logger.client_thread not in (None, threading.current_thread())


@pytest.mark.asyncio
async def test_raises_when_the_sender_is_not_set(monkeypatch):
    monkeypatch.delenv("AWS_SES_SENDER_EMAIL")
    with pytest.raises(ValueError, match="AWS_SES_SENDER_EMAIL is not set"):
        await _send(SESEmailLogger(), "alice@example.com")


def test_an_overlapping_send_never_exposes_the_wire_logs_of_another(caplog):
    caplog.set_level(logging.DEBUG, logger="botocore.endpoint")
    second_started: Final = threading.Event()
    first_finished: Final = threading.Event()

    def first(_: str) -> None:
        assert second_started.wait(10)

    def second(recipient: str) -> None:
        second_started.set()
        assert first_finished.wait(10)
        logging.getLogger("botocore.endpoint").debug("request body for %s", recipient)

    def send(on_send: Callable[[str], None], recipient: str) -> None:
        _SesLogger(_FakeSes(on_send))._send_to_each("sender@example.com", (recipient,), "Hello", _BODY)

    threads: Final = tuple(
        threading.Thread(target=send, args=args) for args in ((first, "a@example.com"), (second, "b@example.com"))
    )
    for thread in threads:
        thread.start()
    threads[0].join(10)
    logging.getLogger("botocore.endpoint").debug("another AWS call")
    first_finished.set()
    threads[1].join(10)

    assert [record.getMessage() for record in caplog.records if record.name == "botocore.endpoint"] == [
        "another AWS call"
    ]


@pytest.mark.parametrize(("region", "expected"), [(None, "us-east-1"), ("eu-west-1", "eu-west-1")])
def test_region_comes_from_the_environment(monkeypatch, region, expected):
    monkeypatch.delenv("AWS_REGION_NAME")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    if region is not None:
        monkeypatch.setenv("AWS_REGION_NAME", region)
    assert SESEmailLogger()._make_ses_client().meta.region_name == expected


def test_a_deployment_wide_aws_endpoint_does_not_redirect_email(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://other-service.internal")
    assert SESEmailLogger()._make_ses_client().meta.endpoint_url == "https://email.us-east-1.amazonaws.com"


def test_the_irsa_credential_exchange_ignores_a_deployment_wide_aws_endpoint(monkeypatch):
    import boto3

    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://other-service.internal")
    with mock.patch("boto3.Session", wraps=boto3.Session) as session:
        SESEmailLogger()._make_ses_client()
    sts: Final = session.call_args.kwargs["botocore_session"].create_client("sts", region_name="us-east-1")
    assert sts.meta.endpoint_url.startswith("https://sts.")


def test_an_explicit_https_ses_endpoint_is_used(monkeypatch):
    monkeypatch.setenv("AWS_SES_ENDPOINT_URL", "https://ses.custom.example.com")
    assert SESEmailLogger()._make_ses_client().meta.endpoint_url == "https://ses.custom.example.com"


def test_a_plaintext_ses_endpoint_is_refused(monkeypatch):
    monkeypatch.setenv("AWS_SES_ENDPOINT_URL", "http://ses.internal")
    with pytest.raises(ValueError, match="must use HTTPS"):
        SESEmailLogger()


def test_a_running_ses_logger_is_reported_under_its_callback_name():
    assert CustomLoggerRegistry.get_callback_str_from_class_type(SESEmailLogger) == "ses_email"


def test_an_enterprise_package_without_ses_keeps_the_other_email_providers():
    finished: Final = run_child_interpreter(
        """
import os, sys
sys.modules["litellm_enterprise.enterprise_callbacks.send_emails.ses_email"] = None
from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry
from litellm.litellm_core_utils.litellm_logging import _init_custom_logger_compatible_class
from litellm.proxy import utils

names = CustomLoggerRegistry.CALLBACK_CLASS_STR_TO_CLASS_TYPE
assert "ses_email" not in names and {"smtp_email", "sendgrid_email", "resend_email"} <= set(names)
smtp = _init_custom_logger_compatible_class("smtp_email", None, None, {})
assert type(smtp) is utils.SMTPEmailLogger
assert _init_custom_logger_compatible_class("ses_email", None, None, {}) is None
os.environ["AWS_SES_SENDER_EMAIL"] = "sender@example.com"
assert utils._get_email_logger_class() is utils.BaseEmailLogger
os.environ["SMTP_HOST"] = "smtp.example.com"
assert utils._get_email_logger_class() is utils.SMTPEmailLogger
""",
        timeout=120,
    )
    assert finished.returncode == 0, finished.stderr[-2000:]
