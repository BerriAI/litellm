from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.keys import SharedKeys
from litellm.proxy.services.sources import KeySource
from litellm.types.proxy.services import ServiceDefinition

SERVICE = ServiceDefinition.model_validate(
    {
        "name": "stripe",
        "url": "https://api.example.com",
        "auth": [{"in": "header", "name": "Authorization", "prefix": "Bearer", "ref": "agent/stripe"}],
    }
)


class Vault:
    def __init__(self) -> None:
        self.now = 0.0
        self.secret: str | None = "first"
        self.failure: Exception | None = None
        self.read: list[str] = []
        self.keys = SharedKeys({"default": KeySource(self.answer, ("agent/",))}.get, lambda: self.now)

    async def answer(self, ref: str) -> str | None:
        self.read.append(ref)
        if self.failure is not None:
            raise self.failure
        return self.secret

    async def sent(self, service: ServiceDefinition = SERVICE) -> str:
        placed = await self.keys.place(service)
        return placed.code if isinstance(placed, SessionRefusal) else dict(placed.headers)[b"Authorization"].decode()


async def test_a_changed_key_is_picked_up_within_a_minute() -> None:
    vault = Vault()
    assert await vault.sent() == "Bearer first"
    vault.secret = "second"
    vault.now = 59
    assert await vault.sent() == "Bearer first"
    vault.now = 60
    assert await vault.sent() == "Bearer second"


async def test_an_outage_uses_the_last_key_for_five_minutes_and_then_refuses() -> None:
    vault = Vault()
    await vault.sent()
    vault.failure = ConnectionError("down")
    vault.now = 299
    assert await vault.sent() == "Bearer first"
    vault.now = 300
    assert await vault.sent() == "credential_unavailable"


async def test_a_removed_key_is_not_used_again() -> None:
    vault = Vault()
    await vault.sent()
    vault.secret, vault.now = None, 60
    assert await vault.sent() == "credential_unavailable"
    vault.failure = ConnectionError("down")
    assert await vault.sent() == "credential_unavailable"


async def test_a_secret_outside_the_allowed_places_is_never_read() -> None:
    vault = Vault()
    outside = SERVICE.model_copy(update={"auth": (SERVICE.auth[0].model_copy(update={"ref": "LITELLM_MASTER_KEY"}),)})
    assert await vault.sent(outside) == "credential_unavailable"
    assert vault.read == []


async def test_a_key_that_would_break_the_header_is_refused() -> None:
    vault = Vault()
    vault.secret = "one\r\nx-admin: 1"
    assert await vault.sent() == "credential_unavailable"
