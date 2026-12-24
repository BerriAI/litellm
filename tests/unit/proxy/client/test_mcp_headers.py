import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
import time_machine
from click.testing import CliRunner

from litellm.litellm_core_utils.cli_keyring import KeyringDisabled, KeyringNotInstalled, KeyringUnreachable
from litellm.proxy.client.cli.main import cli
from litellm.proxy.client.mcp_headers import fresh_login_mcp_headers
from tests.unit.litellm_core_utils.fake_secret_vault import FakeSecretVault

GATEWAY: Final = "https://gateway.example.com"
HELPER_ARGV: Final = ("--base-url", GATEWAY, "auth", "print-token", "--mcp-headers")
KEY: Final = "stored-login-key"
PRINTED_FOR_KEY: Final = json.dumps({"x-litellm-api-key": f"Bearer {KEY}"})
SIGNED_IN_AT: Final = 1_700_000_000.0
NOW: Final = SIGNED_IN_AT + 600
EXPIRES_IN_AN_HOUR: Final = NOW + 3600
EXPIRED_A_SECOND_AGO: Final = NOW - 1

FRESH_LOGIN: Final[Mapping[str, object]] = {
    "base_url": GATEWAY,
    "user_id": "u-1",
    "timestamp": SIGNED_IN_AT,
    "expires_at": EXPIRES_IN_AN_HOUR,
}


def _key_in_keychain() -> FakeSecretVault:
    return FakeSecretVault(json.dumps({"base_url": GATEWAY, "key": KEY, "jwt_token": "", "timestamp": SIGNED_IN_AT}))


def _no_keychain(failure: KeyringDisabled | KeyringNotInstalled | KeyringUnreachable) -> Callable[[], FakeSecretVault]:
    return lambda: FakeSecretVault(available=False, failure=failure)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LITELLM_PROXY_API_KEY", raising=False)
    with time_machine.travel(NOW, tick=False):
        yield tmp_path


def _keychain_beside_the_login(
    home: Path, token_file: str | None, keychain: Callable[[], FakeSecretVault]
) -> FakeSecretVault:
    store: Final = home / ".litellm"
    store.mkdir(exist_ok=True)
    (store / "token.json").unlink(missing_ok=True)
    if token_file is not None:
        (store / "token.json").write_text(token_file)
    return keychain()


def _full_command(argv: tuple[str, ...], vault: FakeSecretVault) -> tuple[int, str]:
    result: Final = CliRunner().invoke(cli, list(argv), obj={"secret_vault": vault})
    return result.exit_code, result.stdout


@pytest.mark.parametrize(
    ("login", "keychain"),
    [
        pytest.param(
            {**FRESH_LOGIN, "key": KEY}, _no_keychain(KeyringDisabled()), id="key in the file, keychain disabled"
        ),
        pytest.param(
            {**FRESH_LOGIN, "key": KEY}, _no_keychain(KeyringNotInstalled()), id="key in the file, no keyring package"
        ),
        pytest.param(
            {**FRESH_LOGIN, "key": KEY}, _no_keychain(KeyringUnreachable()), id="key in the file, keychain unreachable"
        ),
        pytest.param({**FRESH_LOGIN, "key": KEY}, FakeSecretVault, id="key in the file, keychain empty"),
        pytest.param(FRESH_LOGIN, _key_in_keychain, id="key in the keychain"),
    ],
)
def test_a_fresh_stored_login_is_answered_with_exactly_what_the_full_command_prints(
    home: Path, login: Mapping[str, object], keychain: Callable[[], FakeSecretVault]
):
    token_file: Final = json.dumps(login)
    answered: Final = fresh_login_mcp_headers(GATEWAY, vault=_keychain_beside_the_login(home, token_file, keychain))
    full: Final = _full_command(HELPER_ARGV, _keychain_beside_the_login(home, token_file, keychain))

    assert (answered, full) == (PRINTED_FOR_KEY, (0, f"{PRINTED_FOR_KEY}\n"))


@pytest.mark.parametrize(
    ("token_file", "keychain"),
    [
        pytest.param(None, FakeSecretVault, id="no login"),
        pytest.param("{not json", FakeSecretVault, id="unreadable login"),
        pytest.param(
            json.dumps({**FRESH_LOGIN, "key": KEY, "expires_at": EXPIRED_A_SECOND_AGO}), FakeSecretVault, id="expired"
        ),
        pytest.param(
            json.dumps({**FRESH_LOGIN, "key": KEY, "base_url": "https://other.example.com"}),
            FakeSecretVault,
            id="issued by another gateway",
        ),
        pytest.param(json.dumps({**FRESH_LOGIN, "key": ""}), _no_keychain(KeyringUnreachable()), id="empty key"),
        pytest.param(
            json.dumps(FRESH_LOGIN), _no_keychain(KeyringUnreachable()), id="key left in a keychain out of reach"
        ),
        pytest.param(json.dumps(FRESH_LOGIN), FakeSecretVault, id="key in neither store"),
    ],
)
def test_a_login_the_full_command_refuses_is_left_to_the_full_command(
    home: Path, token_file: str | None, keychain: Callable[[], FakeSecretVault]
):
    answered: Final = fresh_login_mcp_headers(GATEWAY, vault=_keychain_beside_the_login(home, token_file, keychain))
    exit_code, printed = _full_command(HELPER_ARGV, _keychain_beside_the_login(home, token_file, keychain))

    assert (answered, exit_code, printed) == (None, 1, "")


def test_a_key_or_gateway_set_in_the_environment_changes_neither_answer(home: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "key-from-the-environment")
    monkeypatch.setenv("LITELLM_PROXY_URL", "https://other.example.com")
    keychain: Final = _keychain_beside_the_login(
        home, json.dumps({**FRESH_LOGIN, "key": KEY}), _no_keychain(KeyringUnreachable())
    )

    assert (fresh_login_mcp_headers(GATEWAY, vault=keychain), _full_command(HELPER_ARGV, keychain)) == (
        PRINTED_FOR_KEY,
        (0, f"{PRINTED_FOR_KEY}\n"),
    )


def test_a_gateway_named_with_a_trailing_slash_is_the_same_gateway(home: Path):
    argv: Final = ("--base-url", f"{GATEWAY}/", "auth", "print-token", "--mcp-headers")
    keychain: Final = _keychain_beside_the_login(
        home, json.dumps({**FRESH_LOGIN, "key": KEY}), _no_keychain(KeyringUnreachable())
    )

    assert (fresh_login_mcp_headers(f"{GATEWAY}/", vault=keychain), _full_command(argv, keychain)) == (
        PRINTED_FOR_KEY,
        (0, f"{PRINTED_FOR_KEY}\n"),
    )
