import smtplib
from types import SimpleNamespace
from typing import Final

import pytest
from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import SMTPEmailLogger
from litellm_enterprise.types.enterprise_callbacks.send_emails import SendKeyCreatedEmailEvent

from litellm.proxy._types import Litellm_EntityType, LiteLLM_UserTable

pytestmark = pytest.mark.usefixtures("row_stores")


class _UserTable:
    async def find_unique(self, where: dict[str, str]) -> LiteLLM_UserTable:
        return LiteLLM_UserTable(user_id=where["user_id"], user_email="alice@example.com")


class _SmtpServer:
    accepted: tuple[str, ...] = ()

    def __init__(self, host: str, port: int, timeout: float) -> None:
        pass

    def __enter__(self) -> "_SmtpServer":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def send_message(self, msg: object, from_addr: str, to_addrs: str) -> None:
        type(self).accepted = (*type(self).accepted, to_addrs)


class _RefusingSmtpServer(_SmtpServer):
    def send_message(self, msg: object, from_addr: str, to_addrs: str) -> None:
        raise smtplib.SMTPRecipientsRefused({to_addrs: (550, b"mailbox unavailable")})


def _key_created_event() -> SendKeyCreatedEmailEvent:
    return SendKeyCreatedEmailEvent(
        user_id="alice",
        user_email=None,
        virtual_key="sk-test",
        max_budget=None,
        spend=0.0,
        event_group=Litellm_EntityType.KEY,
        event="key_created",
        event_message="API Key Created",
    )


@pytest.fixture
def smtp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_TLS", "False")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "proxy@example.com")
    monkeypatch.delenv("SMTP_USE_SSL", raising=False)
    monkeypatch.delenv("SMTP_USERNAME", raising=False)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=_UserTable())),
    )


@pytest.mark.asyncio
async def test_awaited_key_created_email_fails_when_the_smtp_server_refuses_it(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smtplib, "SMTP", _RefusingSmtpServer)

    with pytest.raises(ValueError, match="SMTP server did not accept the email"):
        await SMTPEmailLogger().send_key_created_email(_key_created_event(), await_delivery=True)


@pytest.mark.asyncio
async def test_awaited_key_created_email_returns_after_the_smtp_server_accepted_it(
    smtp_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _AcceptingSmtpServer(_SmtpServer):
        accepted: tuple[str, ...] = ()

    monkeypatch.setattr(smtplib, "SMTP", _AcceptingSmtpServer)

    await SMTPEmailLogger().send_key_created_email(_key_created_event(), await_delivery=True)

    accepted: Final = _AcceptingSmtpServer.accepted
    assert accepted == ("alice@example.com",)
