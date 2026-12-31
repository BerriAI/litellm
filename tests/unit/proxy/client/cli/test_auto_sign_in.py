import json
import os
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import pytest
import requests
from click.testing import CliRunner, Result
from filelock import Timeout
from requests_mock import Mocker

from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.auth import CliTokenData, get_stored_api_key, save_token
from litellm.proxy.client.cli.commands.auto_sign_in import PkceBrowserSignIn, open_browser_detached
from litellm.proxy.client.cli.commands.pkce_login import PkceCredential, PkceFailure, pkce_token_record
from tests.unit.litellm_core_utils.fake_secret_vault import FakeSecretVault

if TYPE_CHECKING:
    from requests_mock.request import Request

BASE_URL: Final = "https://proxy.example.com"
FAKE_SECRET: Final = "a1b2c3d4" * 4
SIGNED_IN_KEY: Final = "sk-signed-in"
GENERATED: Final = {"key": "sk-generated", "key_alias": "experiment-1"}
REJECTED: Final = {"error": {"message": "Authentication Error, No api key passed in.", "type": "auth_error"}}
INVALID_KEY: Final = {
    "error": {"message": "Authentication Error, Invalid API key provided", "type": "token_not_found_in_db"}
}
SIGNED_IN_AT: Final = 1_790_000_000.0
EXPIRES_AT: Final = 4_102_444_800.0


def _nothing_else_happens() -> None:
    return None


class FakeBrowserSignIn:
    def __init__(
        self, outcome: PkceCredential | PkceFailure, meanwhile: Callable[[], None] = _nothing_else_happens
    ) -> None:
        self.outcome = outcome
        self.meanwhile = meanwhile
        self.calls: list[str] = []

    def unavailable_because(self) -> PkceFailure | None:
        return None

    def __call__(self, base_url: str, echo: Callable[[str], None]) -> PkceCredential | PkceFailure:
        self.calls.append(base_url)
        echo(f"Opening browser to: {base_url}/v1/cli/authorize?state=fake")
        self.meanwhile()
        return self.outcome


def _credential(access_token: str = SIGNED_IN_KEY) -> PkceCredential:
    return PkceCredential(
        access_token=access_token,
        refresh_token="refresh-token",
        expires_at=EXPIRES_AT,
        client_id="cli-client",
        token_endpoint=f"{BASE_URL}/v1/cli/token",
        revocation_endpoint=f"{BASE_URL}/v1/cli/revoke",
        resource=BASE_URL,
        user_id="agent-user",
        team_id=None,
    )


def _classic_login(key: str) -> CliTokenData:
    return {
        "base_url": BASE_URL,
        "key": key,
        "user_id": "agent-user",
        "user_email": "unknown",
        "user_role": "cli",
        "auth_header_name": "Authorization",
        "jwt_token": "",
        "timestamp": SIGNED_IN_AT,
    }


@pytest.fixture(autouse=True)
def no_key_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_PROXY_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)


def _lite(args: Sequence[str], vault: object, sign_in: FakeBrowserSignIn, global_args: Sequence[str] = ()) -> Result:
    return CliRunner().invoke(
        cli,
        [*global_args, "--base-url", BASE_URL, *args],
        obj={"secret_vault": vault, "browser_sign_in": sign_in},
    )


class _ResponseContext(Protocol):
    status_code: int


_Respond = Callable[["Request", _ResponseContext], dict[str, dict[str, str]]]


class _MockedRoute(Protocol):
    @property
    def request_history(self) -> Sequence["Request"]: ...

    @property
    def call_count(self) -> int: ...


def _bearers(route: _MockedRoute) -> list[str | None]:
    return [request.headers.get("Authorization") for request in route.request_history]


def _key_check(requests_mock: Mocker, status_code: int) -> _MockedRoute:
    return requests_mock.get(f"{BASE_URL}/key/info", status_code=status_code, json={"info": {}})


def test_a_401_without_a_login_signs_in_once_stores_the_key_and_finishes_the_command(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )
    vault: Final = secret_vault_factory()
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(
        ["keys", "generate", "--models", "gpt-5.4-mini", "--key-alias", "experiment-1"], vault, sign_in
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert get_stored_api_key(BASE_URL, vault=vault) == SIGNED_IN_KEY
    assert f"The proxy at {BASE_URL} needs a sign-in" in result.stderr
    assert f"Opening browser to: {BASE_URL}/v1/cli/authorize" in result.stderr
    assert "Credential stored in your OS keychain." in result.stderr
    assert "Continuing `cli keys generate`" in result.stderr
    assert SIGNED_IN_KEY not in result.output


@pytest.mark.parametrize(
    "key_check",
    [{"status_code": 401}, {"status_code": 503}, {"exc": requests.exceptions.ConnectionError}],
    ids=["rejected", "unavailable", "unreachable"],
)
def test_a_stored_login_the_proxy_rejects_is_replaced_by_one_sign_in_with_only_json_on_stdout(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], key_check: dict[str, object]
) -> None:
    vault: Final = secret_vault_factory()
    save_token(pkce_token_record(BASE_URL, _credential("sk-stale")), vault=vault)
    requests_mock.get(f"{BASE_URL}/key/info", **key_check)
    revoke: Final = requests_mock.post(f"{BASE_URL}/v1/cli/revoke", status_code=500)
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == ["Bearer sk-stale", f"Bearer {SIGNED_IN_KEY}"]
    assert revoke.call_count == 1
    assert "Could not revoke the previous login's refresh token" in result.stderr
    assert get_stored_api_key(BASE_URL, vault=vault) == SIGNED_IN_KEY


def test_an_expired_login_whose_renewal_the_proxy_refuses_is_renewed_once_and_then_signs_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    vault: Final = secret_vault_factory()
    save_token(pkce_token_record(BASE_URL, replace(_credential("sk-expired"), expires_at=SIGNED_IN_AT)), vault=vault)
    renewal: Final = requests_mock.post(f"{BASE_URL}/v1/cli/token", status_code=400, json={"error": "invalid_grant"})
    requests_mock.post(f"{BASE_URL}/v1/cli/revoke", status_code=200)
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert renewal.call_count == 1
    assert result.stderr.count("Could not renew the key") == 1
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]


def test_a_login_for_another_proxy_is_never_replaced_by_an_automatic_sign_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    other_proxy: Final = "https://other.example.com"
    vault: Final = secret_vault_factory()
    save_token({**_classic_login("sk-other"), "base_url": other_proxy}, vault=vault)
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert f"lite keeps one stored login and it is for {other_proxy}" in result.stderr
    assert f"Run `lite --base-url {BASE_URL} login --pkce`" in result.stderr
    assert sign_in.calls == []
    assert _bearers(route) == [None]
    assert get_stored_api_key(other_proxy, vault=vault) == "sk-other"


def test_a_login_for_another_proxy_stored_during_the_browser_wait_is_kept_and_not_revoked(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    other_proxy: Final = "https://other.example.com"
    other_login: Final = replace(
        _credential("sk-other"),
        token_endpoint=f"{other_proxy}/v1/cli/token",
        revocation_endpoint=f"{other_proxy}/v1/cli/revoke",
        resource=other_proxy,
    )
    other_revoke: Final = requests_mock.post(f"{other_proxy}/v1/cli/revoke", status_code=200)
    vault: Final = secret_vault_factory()
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )

    def explicit_login_for_another_proxy() -> None:
        save_token(pkce_token_record(other_proxy, other_login), vault=vault)

    sign_in: Final = FakeBrowserSignIn(_credential(), meanwhile=explicit_login_for_another_proxy)

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert get_stored_api_key(other_proxy, vault=vault) == "sk-other"
    assert get_stored_api_key(BASE_URL, vault=vault) is None
    assert other_revoke.call_count == 0
    assert f"A login for {other_proxy} was stored while this sign-in waited" in result.stderr


def test_a_newer_login_for_the_same_proxy_stored_during_the_browser_wait_is_kept_and_not_revoked(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    revoke: Final = requests_mock.post(f"{BASE_URL}/v1/cli/revoke", status_code=200)
    vault: Final = secret_vault_factory()
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )

    def explicit_login_for_the_same_proxy() -> None:
        save_token(pkce_token_record(BASE_URL, _credential("sk-explicit")), vault=vault)

    sign_in: Final = FakeBrowserSignIn(_credential(), meanwhile=explicit_login_for_the_same_proxy)

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert get_stored_api_key(BASE_URL, vault=vault) == "sk-explicit"
    assert revoke.call_count == 0
    assert f"A newer login for {BASE_URL} was stored while this sign-in waited" in result.stderr


def test_the_browser_sign_in_fails_at_once_on_a_machine_without_a_browser(requests_mock: Mocker) -> None:
    def no_browser(_name: str | None) -> webbrowser.BaseBrowser:
        raise webbrowser.Error("could not locate runnable browser")

    outcome: Final = PkceBrowserSignIn(find_browser=no_browser, environ={}).unavailable_because()

    assert outcome == PkceFailure("no web browser is available on this machine")
    assert requests_mock.call_count == 0


@pytest.mark.parametrize("ci", ["true", "1", "True"])
def test_the_browser_sign_in_never_looks_for_a_browser_in_ci(requests_mock: Mocker, ci: str) -> None:
    def browser_lookup(_name: str | None) -> webbrowser.BaseBrowser:
        raise AssertionError("looked for a browser while CI is set")

    outcome: Final = PkceBrowserSignIn(find_browser=browser_lookup, environ={"CI": ci}).unavailable_because()

    assert outcome == PkceFailure("the CI environment variable is set, so lite does not open a browser")
    assert requests_mock.call_count == 0


@pytest.mark.parametrize(
    ("name", "environ"),
    [
        ("www-browser", {"TERM": "xterm"}),
        ("links", {"TERM": "xterm"}),
        ("elinks", {"TERM": "xterm"}),
        ("lynx", {"TERM": "xterm"}),
        ("w3m", {"TERM": "xterm"}),
        ("lynx", {"BROWSER": "lynx"}),
        ("/usr/bin/w3m", {"BROWSER": "/usr/bin/w3m"}),
        ("lynx", {"BROWSER": f"lynx{os.pathsep}/usr/bin/w3m"}),
    ],
)
def test_a_text_mode_browser_fails_at_once_even_when_browser_picks_it(
    requests_mock: Mocker, name: str, environ: dict[str, str]
) -> None:
    outcome: Final = PkceBrowserSignIn(
        find_browser=lambda listed: webbrowser.GenericBrowser(listed or name), environ=environ
    ).unavailable_because()

    assert outcome == PkceFailure("the web browser is a text-mode one, which lite cannot show while a command waits")
    assert requests_mock.call_count == 0


@pytest.mark.parametrize("ssh_variable", ["SSH_CONNECTION", "SSH_TTY"])
def test_an_ssh_session_without_a_display_never_opens_a_browser_on_the_remote_screen(
    requests_mock: Mocker, ssh_variable: str
) -> None:
    def browser_lookup(_name: str | None) -> webbrowser.BaseBrowser:
        raise AssertionError("looked for a browser in an SSH session without a display")

    outcome: Final = PkceBrowserSignIn(
        find_browser=browser_lookup, environ={ssh_variable: "203.0.113.7 52144 10.0.0.5 22"}
    ).unavailable_because()

    assert outcome == PkceFailure(
        "this is an SSH session without a display, so a browser would open where you cannot see it"
    )
    assert requests_mock.call_count == 0


@pytest.mark.parametrize("browser", ["", os.pathsep])
def test_an_empty_browser_list_still_gets_the_ssh_check_in_a_session_without_a_display(
    requests_mock: Mocker, browser: str
) -> None:
    def browser_lookup(_name: str | None) -> webbrowser.BaseBrowser:
        raise AssertionError("looked for a browser in an SSH session without a display")

    outcome: Final = PkceBrowserSignIn(
        find_browser=browser_lookup, environ={"SSH_CONNECTION": "203.0.113.7 52144 10.0.0.5 22", "BROWSER": browser}
    ).unavailable_because()

    assert outcome == PkceFailure(
        "this is an SSH session without a display, so a browser would open where you cannot see it"
    )
    assert requests_mock.call_count == 0


class BrowserWithoutAName(webbrowser.BaseBrowser):
    def __init__(self) -> None:
        self._name = "default"


def test_a_browser_object_without_a_name_still_starts_the_sign_in(requests_mock: Mocker) -> None:
    sign_in: Final = PkceBrowserSignIn(find_browser=lambda _name: BrowserWithoutAName(), environ={})

    assert sign_in.unavailable_because() is None
    assert requests_mock.call_count == 0


@pytest.mark.parametrize(
    "variable", ["JENKINS_URL", "TEAMCITY_VERSION", "TF_BUILD", "CODEBUILD_BUILD_ID", "bamboo_planKey"]
)
def test_a_ci_system_that_leaves_ci_unset_never_looks_for_a_browser(requests_mock: Mocker, variable: str) -> None:
    def browser_lookup(_name: str | None) -> webbrowser.BaseBrowser:
        raise AssertionError(f"looked for a browser while {variable} is set")

    outcome: Final = PkceBrowserSignIn(
        find_browser=browser_lookup, environ={variable: "True", "BROWSER": "firefox"}
    ).unavailable_because()

    assert outcome == PkceFailure(f"the {variable} environment variable is set, so lite does not open a browser")
    assert requests_mock.call_count == 0


@pytest.mark.parametrize(
    "environ",
    [
        {"BROWSER": "firefox"},
        {"CI": "false", "BROWSER": "firefox"},
        {"CI": "0", "BROWSER": "firefox"},
        {"CI": "false", "JENKINS_URL": "https://jenkins.example.com/", "BROWSER": "firefox"},
        {"SSH_CONNECTION": "203.0.113.7 52144 10.0.0.5 22", "BROWSER": "firefox"},
        {"SSH_CONNECTION": "203.0.113.7 52144 10.0.0.5 22", "DISPLAY": "localhost:10.0", "BROWSER": "firefox"},
    ],
    ids=[
        "browser-picks-it",
        "ci-false",
        "ci-zero",
        "ci-false-on-jenkins",
        "ssh-with-a-browser-forwarder",
        "ssh-with-x11-forwarding",
    ],
)
def test_a_browser_the_user_picked_starts_the_sign_in_and_names_how_long_it_waits(
    requests_mock: Mocker, environ: dict[str, str]
) -> None:
    discovery: Final = requests_mock.get(f"{BASE_URL}/.well-known/litellm-cli-auth", status_code=404)
    echoed: list[str] = []
    sign_in: Final = PkceBrowserSignIn(
        find_browser=lambda _name: webbrowser.GenericBrowser("firefox"), environ=environ
    )

    assert sign_in.unavailable_because() is None
    outcome: Final = sign_in(BASE_URL, echoed.append)

    assert isinstance(outcome, PkceFailure)
    assert discovery.call_count == 1
    assert echoed == [
        "lite is opening your browser to sign in and waits up to 5 minutes for you to approve it. "
        "A shell or agent that stops commands sooner should run this one with a longer timeout."
    ]



def test_a_browser_list_hands_the_launcher_every_listed_browser_with_a_window_in_order(
    requests_mock: Mocker,
) -> None:
    requests_mock.get(f"{BASE_URL}/.well-known/litellm-cli-auth", json=_cli_auth_contract())
    requests_mock.post(f"{BASE_URL}/register", status_code=201, json={"client_id": "cli-client"})
    launched: list[tuple[str, Sequence[str]]] = []

    def launch(url: str, browsers: Sequence[str]) -> PkceFailure:
        launched.append((url, browsers))
        return PkceFailure("the web browser did not open")

    sign_in: Final = PkceBrowserSignIn(
        find_browser=lambda name: webbrowser.GenericBrowser(name or "xdg-open"),
        environ={"BROWSER": os.pathsep.join(("lynx", "firefox", "/usr/bin/w3m", "chromium"))},
        open_browser=launch,
    )

    assert sign_in.unavailable_because() is None
    assert sign_in(BASE_URL, lambda _line: None) == PkceFailure("the web browser did not open")
    assert [browsers for _url, browsers in launched] == [("firefox", "chromium")]
    assert launched[0][0].startswith(f"{BASE_URL}/authorize?")


def _cli_auth_contract() -> dict[str, object]:
    return {
        "contract_version": 1,
        "issuer": BASE_URL,
        "authorization_endpoint": f"{BASE_URL}/authorize",
        "token_endpoint": f"{BASE_URL}/token",
        "registration_endpoint": f"{BASE_URL}/register",
        "revocation_endpoint": f"{BASE_URL}/revoke",
        "resource": BASE_URL,
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
    }


def _browser_script(path: Path, ran: Path, exit_code: int) -> Path:
    path.write_text(f'#!/bin/sh\n: > "{ran}"\nexit {exit_code}\n')
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("picked_exit_code", "expected"),
    [(0, None), (1, PkceFailure("the web browser did not open"))],
    ids=["picked-browser-opens", "picked-browser-fails"],
)
def test_the_browser_launcher_opens_only_the_browser_lite_picked_and_never_a_hidden_console_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, picked_exit_code: int, expected: PkceFailure | None
) -> None:
    picked_ran: Final = tmp_path / "picked-browser-ran"
    console_ran: Final = tmp_path / "console-browser-ran"
    picked: Final = _browser_script(tmp_path / "picked-browser", picked_ran, picked_exit_code)
    _browser_script(tmp_path / "www-browser", console_ran, 0)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("BROWSER", str(picked))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    assert open_browser_detached(f"{BASE_URL}/v1/cli/authorize?state=abc", ()) == expected
    assert picked_ran.exists()
    assert not console_ran.exists()


@pytest.mark.parametrize(
    ("second_exit_code", "expected"),
    [(0, None), (1, PkceFailure("the web browser did not open"))],
    ids=["second-browser-opens", "every-browser-fails"],
)
def test_the_browser_launcher_tries_each_listed_browser_in_order_and_never_a_console_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_exit_code: int, expected: PkceFailure | None
) -> None:
    first_ran: Final = tmp_path / "first-browser-ran"
    second_ran: Final = tmp_path / "second-browser-ran"
    console_ran: Final = tmp_path / "console-browser-ran"
    first: Final = str(_browser_script(tmp_path / "first-browser", first_ran, 1))
    second: Final = str(_browser_script(tmp_path / "second-browser", second_ran, second_exit_code))
    _browser_script(tmp_path / "www-browser", console_ran, 0)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("BROWSER", os.pathsep.join((first, second)))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    assert open_browser_detached(f"{BASE_URL}/v1/cli/authorize?state=abc", (first, second)) == expected
    assert first_ran.exists()
    assert second_ran.exists()
    assert not console_ran.exists()

@pytest.mark.parametrize(
    ("command", "method", "path", "body"),
    [
        (["keys", "list", "--format", "json"], "GET", "/key/list", {"keys": []}),
        (["models", "list", "--format", "json"], "GET", "/models", {"data": []}),
        (["model-groups", "list", "--format", "json"], "GET", "/model_group/info", {"data": []}),
        (["users", "list"], "GET", "/user/list", {"users": []}),
        (["teams", "list"], "GET", "/team/list", []),
        (["teams", "available"], "GET", "/team/available", []),
        (["credentials", "list", "--format", "json"], "GET", "/credentials", {"credentials": []}),
        (
            ["debug", "claude", "--session-id", "session-1", "--recent-bodies", "0", "--no-save"],
            "GET",
            "/spend/logs/session/ui",
            {"data": [{"request_id": "req-1"}], "total": 1, "total_pages": 1},
        ),
    ],
)
def test_every_proxy_command_group_signs_in_on_a_401_and_reruns_with_the_new_key(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    path: str,
    body: object,
) -> None:
    route: Final = requests_mock.register_uri(
        method, f"{BASE_URL}{path}", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": body}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(command, secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]


def test_credentials_connect_signs_in_on_a_401_and_starts_the_github_login_with_the_new_key(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    connect_url: Final = f"{BASE_URL}/credentials/team%2Fcopilot/user_connection"
    start: Final = requests_mock.post(
        f"{connect_url}/start",
        [
            {"status_code": 401, "json": REJECTED},
            {
                "status_code": 200,
                "json": {
                    "user_code": "ABCD-1234",
                    "verification_uri": "https://github.com/login/device",
                    "expires_in": 900,
                    "interval": 0,
                    "flow_handle": "sealed-handle",
                },
            },
        ],
    )
    poll: Final = requests_mock.post(f"{connect_url}/poll", json={"status": "connected", "github_login": "octocat"})
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["credentials", "connect", "team/copilot"], secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert _bearers(start) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert _bearers(poll) == [f"Bearer {SIGNED_IN_KEY}"]
    assert "Connected as octocat" in result.stdout


def test_models_import_signs_in_instead_of_reporting_models_it_never_added(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], tmp_path: Path
) -> None:
    models_file: Final = tmp_path / "models.yaml"
    models_file.write_text(
        "model_list:\n  - model_name: gpt-5.4-mini\n    litellm_params:\n      model: openai/gpt-5.4-mini\n"
    )
    route: Final = requests_mock.post(
        f"{BASE_URL}/model/new", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": {}}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["models", "import", str(models_file)], secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]


def _rejected_once_it_is_read(models_file: Path) -> _Respond:
    def respond(_request: "Request", context: _ResponseContext) -> dict[str, dict[str, str]]:
        models_file.unlink()
        context.status_code = 401
        return REJECTED

    return respond


def test_models_import_reads_its_file_once_so_a_piped_file_still_imports_after_the_sign_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], tmp_path: Path
) -> None:
    models_file: Final = tmp_path / "models.yaml"
    models_file.write_text(
        "model_list:\n  - model_name: gpt-5.4-mini\n    litellm_params:\n      model: openai/gpt-5.4-mini\n"
    )
    route: Final = requests_mock.post(
        f"{BASE_URL}/model/new",
        [{"json": _rejected_once_it_is_read(models_file)}, {"status_code": 200, "json": {}}],
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["models", "import", str(models_file)], secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert [request.json()["model_name"] for request in route.request_history] == ["gpt-5.4-mini", "gpt-5.4-mini"]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert "gpt-5.4-mini" in result.stdout


def test_a_401_partway_through_models_import_stops_without_signing_in_or_adding_models_twice(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], tmp_path: Path
) -> None:
    models_file: Final = tmp_path / "models.yaml"
    models_file.write_text(
        "model_list:\n"
        "  - model_name: gpt-5.4-mini\n    litellm_params:\n      model: openai/gpt-5.4-mini\n"
        "  - model_name: gpt-5.4\n    litellm_params:\n      model: openai/gpt-5.4\n"
    )
    route: Final = requests_mock.post(
        f"{BASE_URL}/model/new", [{"status_code": 200, "json": {}}, {"status_code": 401, "json": REJECTED}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["models", "import", str(models_file)], secret_vault_factory(), sign_in)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "rejected the API key after 1 of 2 models were sent" in result.stderr
    assert sign_in.calls == []
    assert [request.json()["model_name"] for request in route.request_history] == ["gpt-5.4-mini", "gpt-5.4"]


def test_models_import_still_signs_in_when_its_401_follows_a_model_the_proxy_refused(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], tmp_path: Path
) -> None:
    models_file: Final = tmp_path / "models.yaml"
    models_file.write_text(
        "model_list:\n"
        "  - model_name: gpt-5.4-mini\n    litellm_params:\n      model: openai/gpt-5.4-mini\n"
        "  - model_name: gpt-5.4\n    litellm_params:\n      model: openai/gpt-5.4\n"
    )
    route: Final = requests_mock.post(
        f"{BASE_URL}/model/new",
        [
            {"status_code": 400, "json": {"error": {"message": "invalid model params"}}},
            {"status_code": 401, "json": REJECTED},
            {"status_code": 200, "json": {}},
            {"status_code": 200, "json": {}},
        ],
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["models", "import", str(models_file)], secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert [request.json()["model_name"] for request in route.request_history] == [
        "gpt-5.4-mini",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4",
    ]
    assert _bearers(route) == [None, None, f"Bearer {SIGNED_IN_KEY}", f"Bearer {SIGNED_IN_KEY}"]


def test_credentials_connect_claude_code_signs_in_on_a_401_and_finishes_the_connection(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.client.cli.commands import claude_connection

    status: Final = json.dumps(
        {
            "loggedIn": True,
            "authMethod": "claude.ai",
            "apiProvider": "firstParty",
            "email": "owner@example.com",
            "orgId": "personal",
            "subscriptionType": "max",
        }
    ).encode()
    monkeypatch.setattr(claude_connection, "_invoke", lambda _args, _prompt="": status)
    route: Final = requests_mock.post(
        f"{BASE_URL}/credentials/team%2Fcopilot/user_connection/claude_code",
        [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": {"connected": True}}],
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["credentials", "connect", "--claude-code", "team/copilot"], secret_vault_factory(), sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]
    assert "Connected owner@example.com to team/copilot" in result.stdout


def test_a_401_from_the_keys_import_source_never_signs_in_to_the_destination(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    source: Final = "https://source.example.com"
    requests_mock.get(f"{source}/key/list", status_code=401, json=REJECTED)
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(
        ["keys", "import", "--source-base-url", source, "--source-api-key", "sk-source"],
        secret_vault_factory(),
        sign_in,
    )

    assert result.exit_code != 0
    assert sign_in.calls == []
    assert {request.netloc for request in requests_mock.request_history} == {"source.example.com"}


@pytest.mark.parametrize(
    ("global_args", "env"),
    [(["--api-key", "sk-explicit"], {}), ([], {"LITELLM_PROXY_API_KEY": "sk-explicit"})],
    ids=["flag", "env"],
)
def test_a_rejected_explicit_key_fails_cleanly_without_opening_a_browser(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    monkeypatch: pytest.MonkeyPatch,
    global_args: list[str],
    env: dict[str, str],
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    vault: Final = secret_vault_factory()
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in, global_args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "with HTTP 401 for the API key from --api-key or LITELLM_PROXY_API_KEY" in result.stderr
    assert "has the role this command needs" in result.stderr
    assert sign_in.calls == []
    assert _bearers(route) == ["Bearer sk-explicit"]
    assert [request.path for request in requests_mock.request_history] == ["/key/generate"]
    assert vault.writes == []


@pytest.mark.parametrize(
    ("command", "method", "path"),
    [
        (["users", "list"], "GET", "/user/list"),
        (["keys", "generate"], "POST", "/key/generate"),
        (["teams", "list"], "GET", "/team/list"),
    ],
    ids=["users", "keys", "teams"],
)
def test_a_rejected_explicit_key_names_the_reason_the_proxy_gave_without_echoing_the_key(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    path: str,
) -> None:
    passed_key: Final = "sk-" + "x" * 48
    echoed_key: Final = {"error": {**INVALID_KEY["error"], "param": f"Received API Key = {passed_key}"}}
    requests_mock.request(method, f"{BASE_URL}{path}", status_code=401, json=echoed_key)
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(command, secret_vault_factory(), sign_in, ["--api-key", passed_key])

    assert result.exit_code == 1
    assert "for the API key from --api-key or LITELLM_PROXY_API_KEY" in result.stderr
    assert "Authentication Error, Invalid API key provided" in result.stderr
    assert "token_not_found_in_db" in result.stderr
    assert passed_key not in result.output
    assert sign_in.calls == []


def test_a_long_401_body_is_cut_before_it_reaches_the_terminal(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    long_reason: Final = "Authentication Error, " + "the key was refused " * 500 + "END-OF-BODY"
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json={"error": {"message": long_reason}})
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], secret_vault_factory(), sign_in, ["--api-key", "sk-explicit"])

    assert result.exit_code == 1
    assert "The proxy said: " in result.stderr
    assert "Authentication Error, the key was refused" in result.stderr
    assert "END-OF-BODY" not in result.stderr
    assert len(result.stderr) < 2_000
    assert sign_in.calls == []


@pytest.mark.parametrize(
    "body, printed",
    [("a " * 249 + "xy", "a " * 249 + "xy\n"), ("a " * 249 + "xyz", "a " * 249 + "xy...\n")],
    ids=["at_the_limit", "one_past_the_limit"],
)
def test_a_401_reason_is_cut_only_past_the_limit_and_says_so(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], body: str, printed: str
) -> None:
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, text=body)

    result: Final = _lite(
        ["keys", "generate"], secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert f"The proxy said: {printed}" in result.stderr


def test_a_control_character_past_the_cut_still_hides_a_401_body(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, text="forbidden " * 60 + "\x1b[2J")

    result: Final = _lite(
        ["keys", "generate"], secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert "forbidden" not in result.stderr


_ROUTES_THAT_RAISE_EACH_401_ERROR_TYPE: Final = pytest.mark.parametrize(
    "command, method, route",
    [(["keys", "generate"], "POST", "/key/generate"), (["users", "list"], "GET", "/user/list")],
    ids=["http_error", "plain_string_error"],
)


@_ROUTES_THAT_RAISE_EACH_401_ERROR_TYPE
@pytest.mark.parametrize("character", ["\x00", "\x08", "\x0b", "\r", "\x1b", "\x1f", "\x7f", "\x9b", "\x9f"])
def test_terminal_control_characters_in_a_401_body_never_reach_the_terminal(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    route: str,
    character: str,
) -> None:
    requests_mock.register_uri(method, f"{BASE_URL}{route}", status_code=401, text=f"forbidden{character}[2Jnext")
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(command, secret_vault_factory(), sign_in, ["--api-key", "sk-explicit"])

    assert result.exit_code == 1
    assert "The proxy said: " in result.stderr
    assert character not in result.stderr
    assert "forbidden" not in result.stderr
    assert sign_in.calls == []


@_ROUTES_THAT_RAISE_EACH_401_ERROR_TYPE
def test_tabs_and_line_breaks_in_a_401_body_stay_readable(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], command: list[str], method: str, route: str
) -> None:
    requests_mock.register_uri(
        method, f"{BASE_URL}{route}", status_code=401, text="\x0c refused\tcolumn\r\nsecond line \x0c\r\n"
    )

    result: Final = _lite(
        command, secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert "The proxy said: refused\tcolumn\nsecond line" in result.stderr


def test_a_utf8_401_body_with_no_charset_prints_as_written(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    reason: Final = "the key\u2019s owner ~ caf\u00e9\u00a0\u65e5\u672c"
    requests_mock.post(
        f"{BASE_URL}/key/generate",
        status_code=401,
        content=reason.encode("utf-8"),
        headers={"Content-Type": "text/plain"},
    )

    result: Final = _lite(
        ["keys", "generate"], secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert reason in result.stderr


@pytest.mark.parametrize(
    "content, charset",
    [
        (b"forbidden \xff\xfe", "utf-8"),
        (b"forbidden \xff\xfe", "undefined"),
        (b"forbidden \xff\xfe", "idna"),
        (b"forbidden \xff\xfe", "bad\x00name"),
        ("forbidden caf\u00e9".encode("iso-8859-1"), "iso-8859-1"),
        ("forbidden \u2019".encode("windows-1252"), "windows-1252"),
        ("forbidden \u65e5\u672c".encode("shift_jis"), "shift_jis"),
        ("forbidden".encode("utf-16"), "utf-16"),
        (f"forbidden \x81sk-{FAKE_SECRET}".encode("latin-1"), "shift_jis"),
    ],
    ids=[
        "stray_bytes_in_utf8",
        "undefined_charset",
        "idna_charset",
        "nul_in_the_charset_name",
        "latin1",
        "windows_1252",
        "shift_jis",
        "utf16",
        "lead_byte_before_a_key",
    ],
)
def test_a_401_body_that_is_not_utf8_is_never_printed(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], content: bytes, charset: str
) -> None:
    requests_mock.post(
        f"{BASE_URL}/key/generate",
        status_code=401,
        content=content,
        headers={"Content-Type": f"text/plain; charset={charset}"},
    )

    result: Final = _lite(
        ["keys", "generate"], secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "The proxy said: " in result.stderr
    assert "forbidden" not in result.stderr
    assert "\ufffd" not in result.stderr
    assert FAKE_SECRET[-8:] not in result.stderr


@pytest.mark.parametrize(
    "command, method, route",
    [(["keys", "generate"], "POST", "/key/generate"), (["teams", "list"], "GET", "/team/list")],
    ids=["http_error", "fixed_text_error"],
)
@pytest.mark.parametrize("charset", ["undefined", "idna"])
def test_a_401_with_an_unusable_charset_still_gives_a_reason(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    route: str,
    charset: str,
) -> None:
    requests_mock.register_uri(
        method,
        f"{BASE_URL}{route}",
        status_code=401,
        content=b"refused",
        headers={"Content-Type": f"text/plain; charset={charset}"},
    )

    result: Final = _lite(
        command, secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "The proxy said: refused" in result.stderr


def test_a_401_body_stays_hidden_when_redaction_would_remove_its_control_character(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, text=f"forbidden Bearer\r{FAKE_SECRET}")

    result: Final = _lite(
        ["keys", "generate"], secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert "forbidden" not in result.stderr


@_ROUTES_THAT_RAISE_EACH_401_ERROR_TYPE
@pytest.mark.parametrize(
    "body",
    [
        f"forbidden sk-{FAKE_SECRET[:8]}\x07{FAKE_SECRET[8:]}",
        f"forbidden sk-{FAKE_SECRET[:24]}\x07{FAKE_SECRET[24:]}",
        f"forbidden Bearer {FAKE_SECRET[:24]}\x00{FAKE_SECRET[24:]}",
        f"forbidden Bearer\r{FAKE_SECRET}",
        f"forbidden Bearer\x07{FAKE_SECRET}",
        f"forbidden client_secret\r{FAKE_SECRET}",
        f"forbidden \x1b[31m{FAKE_SECRET}\x1b[0m",
    ],
    ids=[
        "key_split_near_its_start",
        "key_split_near_its_end",
        "bearer_token_split_near_its_end",
        "bearer_token_after_a_carriage_return",
        "bearer_token_after_a_bell",
        "named_secret_after_a_carriage_return",
        "value_inside_a_color_sequence",
    ],
)
def test_a_secret_beside_a_control_character_in_a_401_body_never_prints(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    route: str,
    body: str,
) -> None:
    requests_mock.register_uri(method, f"{BASE_URL}{route}", status_code=401, text=body)

    result: Final = _lite(
        command, secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert FAKE_SECRET[-8:] not in result.stderr


@_ROUTES_THAT_RAISE_EACH_401_ERROR_TYPE
@pytest.mark.parametrize("body", ["", "  \n", "\x1b\x07\r\x9b"], ids=["empty", "blank", "control_characters"])
def test_a_401_body_with_nothing_printable_still_gives_a_reason(
    requests_mock: Mocker,
    secret_vault_factory: type[FakeSecretVault],
    command: list[str],
    method: str,
    route: str,
    body: str,
) -> None:
    requests_mock.register_uri(method, f"{BASE_URL}{route}", status_code=401, text=body)

    result: Final = _lite(
        command, secret_vault_factory(), FakeBrowserSignIn(_credential()), ["--api-key", "sk-explicit"]
    )

    assert result.exit_code == 1
    assert result.stderr.partition("The proxy said: ")[2].strip()


def test_a_failed_sign_in_names_the_reason_and_points_at_lite_login(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    vault: Final = secret_vault_factory()
    sign_in: Final = FakeBrowserSignIn(PkceFailure("timed out waiting for the browser sign-in to finish"))

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "timed out waiting for the browser sign-in to finish" in result.stderr
    assert "Run `lite login --pkce` from a terminal on a machine with a browser" in result.stderr
    assert sign_in.calls == [BASE_URL]
    assert route.call_count == 1
    assert get_stored_api_key(BASE_URL, vault=vault) is None


@pytest.mark.parametrize(
    ("discovery_status", "advice"),
    [
        (404, "so it is likely older than v1.99.0. Upgrade it, run `lite login` if it uses SSO"),
        (503, "Run `lite login --pkce` from a terminal on a machine with a browser"),
    ],
    ids=["proxy_without_browser_sign_in", "proxy_erroring"],
)
def test_a_proxy_without_browser_sign_in_is_named_as_too_old_instead_of_pointing_at_lite_login_pkce(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], discovery_status: int, advice: str
) -> None:
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    requests_mock.get(f"{BASE_URL}/.well-known/litellm-cli-auth", status_code=discovery_status)

    sign_in_with_a_picked_browser: Final = PkceBrowserSignIn(
        find_browser=lambda _name: webbrowser.GenericBrowser("firefox"), environ={"BROWSER": "firefox"}
    )

    result: Final = CliRunner().invoke(
        cli,
        ["--base-url", BASE_URL, "keys", "generate"],
        obj={"secret_vault": secret_vault_factory(), "browser_sign_in": sign_in_with_a_picked_browser},
    )

    assert result.exit_code == 1
    assert advice in result.stderr


def test_a_signed_in_key_the_proxy_also_rejects_is_not_followed_by_another_sign_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], secret_vault_factory(), sign_in)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "refused `cli keys generate` with HTTP 401 again after the browser sign-in" in result.stderr
    assert REJECTED["error"]["message"] in result.stderr
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]


def _rejected_while_a_sibling_signs_in(vault: FakeSecretVault) -> _Respond:
    def respond(_request: "Request", context: _ResponseContext) -> dict[str, dict[str, str]]:
        save_token(_classic_login("sk-sibling"), vault=vault)
        context.status_code = 401
        return REJECTED

    return respond


def test_a_key_a_sibling_process_stored_meanwhile_is_used_before_any_browser(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    vault: Final = secret_vault_factory()
    save_token(_classic_login("sk-stale"), vault=vault)
    _key_check(requests_mock, 401)
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate",
        [{"json": _rejected_while_a_sibling_signs_in(vault)}, {"status_code": 200, "json": GENERATED}],
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert sign_in.calls == []
    assert _bearers(route) == ["Bearer sk-stale", "Bearer sk-sibling"]


def test_a_sibling_key_the_proxy_also_rejects_falls_through_to_one_sign_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    vault: Final = secret_vault_factory()
    save_token(_classic_login("sk-stale"), vault=vault)
    _key_check(requests_mock, 401)
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate",
        [
            {"json": _rejected_while_a_sibling_signs_in(vault)},
            {"status_code": 401, "json": REJECTED},
            {"status_code": 200, "json": GENERATED},
        ],
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], vault, sign_in)

    assert result.exit_code == 0, result.output
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == ["Bearer sk-stale", "Bearer sk-sibling", f"Bearer {SIGNED_IN_KEY}"]
    assert get_stored_api_key(BASE_URL, vault=vault) == SIGNED_IN_KEY


@pytest.mark.parametrize("key_check_status", [200, 404], ids=["virtual_key", "browser_login_without_a_key_row"])
def test_a_stored_login_the_proxy_accepts_but_a_command_refuses_reports_a_missing_role_without_a_browser(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], key_check_status: int
) -> None:
    vault: Final = secret_vault_factory()
    save_token(_classic_login("sk-member"), vault=vault)
    requests_mock.get(f"{BASE_URL}/v1/models", status_code=200, json={"data": []})
    route: Final = requests_mock.get(f"{BASE_URL}/credentials", status_code=401, json=REJECTED)
    key_check: Final = _key_check(requests_mock, key_check_status)
    sign_in: Final = FakeBrowserSignIn(_credential())
    writes_before: Final = list(vault.writes)

    result: Final = _lite(["credentials", "list"], vault, sign_in)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "accepts your stored login but refused `cli credentials list` with HTTP 401" in result.stderr
    assert "Set LITELLM_PROXY_API_KEY to a key that has it" in result.stderr
    assert REJECTED["error"]["message"] in result.stderr
    assert sign_in.calls == []
    assert route.call_count == 1
    assert _bearers(key_check) == ["Bearer sk-member"]
    assert vault.writes == writes_before
    assert "sk-member" not in result.output


class AnotherCommandHoldsTheSignInLock:
    def __init__(self, when_it_lets_go: Callable[[], None], lets_go: bool = True) -> None:
        self.when_it_lets_go = when_it_lets_go
        self.lets_go = lets_go
        self.attempts = 0
        self.held = False

    def __call__(self) -> "AnotherCommandHoldsTheSignInLock":
        return self

    def acquire(self, timeout: float) -> object:
        self.attempts += 1
        if self.attempts == 1 or not self.lets_go:
            raise Timeout("sign-in.lock")
        self.when_it_lets_go()
        self.held = True
        return self

    def release(self) -> object:
        self.held = False
        return None


class UnwritableLoginDirectory:
    def __call__(self) -> "UnwritableLoginDirectory":
        return self

    def acquire(self, timeout: float) -> object:
        raise PermissionError(13, "Permission denied", "/home/agent/.litellm")

    def release(self) -> object:
        raise AssertionError("released a sign-in lock it never held")


def _lite_with_lock(vault: object, sign_in: FakeBrowserSignIn, lock: object) -> Result:
    return CliRunner().invoke(
        cli,
        ["--base-url", BASE_URL, "keys", "generate"],
        obj={"secret_vault": vault, "browser_sign_in": sign_in, "sign_in_lock": lock},
    )


def test_a_command_that_waits_for_another_commands_sign_in_uses_its_login_instead_of_a_second_browser(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    vault: Final = secret_vault_factory()
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())
    other_command: Final = AnotherCommandHoldsTheSignInLock(
        lambda: save_token(_classic_login("sk-sibling"), vault=vault)
    )

    result: Final = _lite_with_lock(vault, sign_in, other_command)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert "Another lite command is waiting for a browser sign-in" in result.stderr
    assert sign_in.calls == []
    assert _bearers(route) == [None, "Bearer sk-sibling"]
    assert other_command.held is False


def test_a_command_that_waited_on_a_sign_in_that_ended_without_a_login_opens_no_second_browser(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    sign_in: Final = FakeBrowserSignIn(_credential())
    other_command: Final = AnotherCommandHoldsTheSignInLock(lambda: None)

    result: Final = _lite_with_lock(secret_vault_factory(), sign_in, other_command)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "so lite did not open a second one. Run the command again to sign in." in result.stderr
    assert sign_in.calls == []
    assert route.call_count == 1
    assert other_command.held is False


def test_a_command_stops_waiting_for_a_sign_in_another_command_never_finishes(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    sign_in: Final = FakeBrowserSignIn(_credential())
    other_command: Final = AnotherCommandHoldsTheSignInLock(lambda: None, lets_go=False)

    result: Final = _lite_with_lock(secret_vault_factory(), sign_in, other_command)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Another lite command has been waiting for a browser sign-in for over 6 minutes" in result.stderr
    assert sign_in.calls == []
    assert route.call_count == 1


def test_a_login_directory_lite_cannot_write_still_signs_in_and_finishes_the_command(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]
) -> None:
    route: Final = requests_mock.post(
        f"{BASE_URL}/key/generate", [{"status_code": 401, "json": REJECTED}, {"status_code": 200, "json": GENERATED}]
    )
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite_with_lock(secret_vault_factory(), sign_in, UnwritableLoginDirectory())

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == GENERATED
    assert sign_in.calls == [BASE_URL]
    assert _bearers(route) == [None, f"Bearer {SIGNED_IN_KEY}"]


@pytest.mark.parametrize(
    ("environ", "reason"),
    [
        ({"CI": "1"}, "the CI environment variable is set"),
        ({"SSH_CONNECTION": "203.0.113.7 52144 10.0.0.5 22"}, "this is an SSH session without a display"),
    ],
    ids=["ci", "ssh_without_a_display"],
)
def test_a_rejected_stored_login_fails_at_once_without_a_lock_where_no_browser_can_open(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], environ: dict[str, str], reason: str
) -> None:
    vault: Final = secret_vault_factory()
    save_token(_classic_login("sk-stale"), vault=vault)
    key_check: Final = _key_check(requests_mock, 401)
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    lock: Final = AnotherCommandHoldsTheSignInLock(lambda: None)

    result: Final = CliRunner().invoke(
        cli,
        ["--base-url", BASE_URL, "keys", "generate"],
        obj={"secret_vault": vault, "browser_sign_in": PkceBrowserSignIn(environ=environ), "sign_in_lock": lock},
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert reason in result.stderr
    assert "Run `lite login --pkce` from a terminal on a machine with a browser" in result.stderr
    assert _bearers(route) == ["Bearer sk-stale"]
    assert _bearers(key_check) == ["Bearer sk-stale"]
    assert lock.attempts == 0


@pytest.mark.parametrize(
    "environ",
    [{"CI": "1"}, {"SSH_CONNECTION": "203.0.113.7 52144 10.0.0.5 22"}],
    ids=["ci", "ssh_without_a_display"],
)
def test_a_stored_login_missing_a_role_is_reported_as_a_role_problem_where_no_browser_can_open(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], environ: dict[str, str]
) -> None:
    vault: Final = secret_vault_factory()
    save_token(_classic_login("sk-member"), vault=vault)
    _key_check(requests_mock, 200)
    requests_mock.post(f"{BASE_URL}/key/generate", status_code=401, json=REJECTED)
    lock: Final = AnotherCommandHoldsTheSignInLock(lambda: None)

    result: Final = CliRunner().invoke(
        cli,
        ["--base-url", BASE_URL, "keys", "generate"],
        obj={"secret_vault": vault, "browser_sign_in": PkceBrowserSignIn(environ=environ), "sign_in_lock": lock},
    )

    assert result.exit_code == 1
    assert "accepts your stored login but refused `cli keys generate` with HTTP 401" in result.stderr
    assert "Run `lite login --pkce`" not in result.stderr
    assert lock.attempts == 0


def test_help_never_signs_in(requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault]) -> None:
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate", "--help"], secret_vault_factory(), sign_in)

    assert result.exit_code == 0
    assert "Generate a new API key" in result.stdout
    assert sign_in.calls == []
    assert requests_mock.call_count == 0


@pytest.mark.parametrize("status", [403, 500])
def test_an_error_other_than_401_never_signs_in(
    requests_mock: Mocker, secret_vault_factory: type[FakeSecretVault], status: int
) -> None:
    route: Final = requests_mock.post(f"{BASE_URL}/key/generate", status_code=status, json={"error": "refused"})
    sign_in: Final = FakeBrowserSignIn(_credential())

    result: Final = _lite(["keys", "generate"], secret_vault_factory(), sign_in)

    assert result.exit_code == 1
    assert f"Error: HTTP {status}" in result.stderr
    assert sign_in.calls == []
    assert route.call_count == 1
