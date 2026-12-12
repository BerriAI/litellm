from typing import Final

import keyring
import pytest
from keyring.backends.chainer import ChainerBackend

from litellm.litellm_core_utils.cli_keyring import (
    KeyringUnreachable,
    KeyringVault,
    SecretErased,
    SecretFound,
    SecretStored,
)


class _MemoryBackend:
    priority = 20

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.entries.get((service, account))

    def set_password(self, service: str, account: str, password: str) -> None:
        self.entries[service, account] = password

    def delete_password(self, service: str, account: str) -> None:
        del self.entries[service, account]


def test_relay_rejects_a_configured_file_backend_before_writing(monkeypatch: pytest.MonkeyPatch) -> None:
    file_backend: Final = _MemoryBackend()
    monkeypatch.delenv("LITELLM_CLI_DISABLE_KEYRING", raising=False)
    monkeypatch.setattr(keyring, "get_keyring", lambda: file_backend)
    vault: Final = KeyringVault(account="relay", require_system_backend=True)

    assert vault.read() == KeyringUnreachable()
    assert vault.write("relay secret") == KeyringUnreachable()
    assert vault.erase() == KeyringUnreachable()
    assert file_backend.entries == {}


def test_relay_chainer_uses_only_the_os_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    file_backend: Final = _MemoryBackend()
    os_backend: Final = type(
        "Keyring", (_MemoryBackend,), {"__module__": "keyring.backends.SecretService", "priority": 5}
    )()
    monkeypatch.delenv("LITELLM_CLI_DISABLE_KEYRING", raising=False)
    monkeypatch.setattr(keyring, "get_keyring", ChainerBackend)
    monkeypatch.setattr(keyring.backend, "get_all_keyring", lambda: (file_backend, os_backend))
    vault: Final = KeyringVault(account="relay", require_system_backend=True)

    assert vault.write("relay secret") == SecretStored()
    assert vault.read() == SecretFound("relay secret")
    assert vault.erase() == SecretErased()
    assert os_backend.entries == file_backend.entries == {}
