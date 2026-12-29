import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Final

import click
import pytest
import responses
from click.testing import CliRunner

from litellm.proxy.client.cli.commands.claude_subscription import (
    DEFAULT_MODELS,
    Gateway,
    SetupToken,
    connect_subscription,
    disconnect_subscription,
    hide_token,
    printed_token,
    reconnect_subscription,
    show_status,
)
from litellm.proxy.client.cli.main import cli
from litellm.proxy.client.credentials import CredentialsManagementClient
from litellm.proxy.client.models import ModelsManagementClient

PROXY: Final = "https://litellm.test"
NOW: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
TOKEN: Final = "sk-ant-oat" + "-example" * 6
OTHER_TOKEN: Final = "sk-ant-oat" + "-another" * 6


def _screen(token: str, *, newline: str = "\r\n") -> str:
    return (
        "\x1b[2J\x1b]0;Claude Code\x07\x1b[32mLong-lived authentication token created\x1b[39m"
        f"{newline}Your OAuth token (valid for 1 year):{newline}\x1b[33m{token}\x1b[39m{newline}"
        f"Store this token securely. You won't be able to see it again.{newline}"
    )


def _setup(captured: str | None = None, pasted: str = "") -> SetupToken:
    return SetupToken(sign_in=lambda: captured, paste=lambda: pasted, now=lambda: NOW)


def _never(message: str) -> Callable[[], str]:
    def fail() -> str:
        raise AssertionError(message)

    return fail


def _gateway(base_url: str = PROXY) -> Gateway:
    return Gateway(
        base_url,
        CredentialsManagementClient(base_url, "sk-test", strict_transport=True),
        ModelsManagementClient(base_url, "sk-test"),
    )


def _credential(
    name: str, auth_type: str = "claude_subscription", expires: datetime | None = None
) -> dict[str, object]:
    return {
        "credential_name": name,
        "credential_info": {"claude_subscription_expires_at": expires.isoformat()} if expires else {},
        "credential_values": {"anthropic_auth_type": auth_type, "api_key": "sk****le"},
    }


def _model(name: str, credential: str | None, model_id: str, upstream: str | None = None) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": f"anthropic/{upstream or name}", "litellm_credential_name": credential},
        "model_info": {"id": model_id},
    }


def _proxy(credentials: tuple[dict[str, object], ...] = (), models: tuple[dict[str, object], ...] = ()) -> None:
    responses.get(f"{PROXY}/credentials", json={"success": True, "credentials": list(credentials)})
    responses.get(f"{PROXY}/v1/model/info", json={"data": list(models)})
    wildcards: Final = [model for model in models if "*" in str(model["model_name"])]
    responses.get(f"{PROXY}/v2/model/info", json={"data": wildcards, "total_pages": 1})


def _writes() -> tuple[tuple[str, str, object], ...]:
    return tuple(
        (
            str(call.request.method),
            str(call.request.url).removeprefix(PROXY),
            json.loads(call.request.body) if call.request.body else None,
        )
        for call in responses.calls
        if call.request.method != "GET"
    )


@pytest.mark.parametrize(
    "output",
    (
        _screen(TOKEN),
        _screen(f"{TOKEN[:30]}\r\n{TOKEN[30:]}"),
        _screen(TOKEN) + _screen(TOKEN),
    ),
    ids=("plain", "wrapped", "redrawn"),
)
def test_the_printed_token_is_read_off_the_terminal(output: str) -> None:
    assert printed_token(output) == TOKEN


@pytest.mark.parametrize(
    "output",
    ("", "Sign in cancelled", _screen("sk-ant-oat-short"), _screen(TOKEN) + _screen(OTHER_TOKEN), TOKEN),
    ids=("empty", "cancelled", "too-short", "two-different-tokens", "without-the-closing-line"),
)
def test_an_unclear_screen_gives_no_token(output: str) -> None:
    assert printed_token(output) is None


@responses.activate
def test_connect_stores_the_token_once_and_adds_models_that_only_refer_to_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})
    setup: Final = SetupToken(sign_in=lambda: TOKEN, paste=_never("a captured token needs no paste"), now=lambda: NOW)

    connect_subscription(_gateway(), setup, "work", (), paste=False)

    credential, *models = _writes()
    ids: Final = [body["model_info"]["id"] for _, _, body in models if isinstance(body, dict)]
    assert len(set(ids)) == len(DEFAULT_MODELS)
    assert credential == (
        "POST",
        "/credentials",
        {
            "credential_name": "work",
            "credential_info": {
                "custom_llm_provider": "anthropic",
                "claude_subscription_expires_at": (NOW + timedelta(days=365)).isoformat(),
                "claude_subscription_model_ids": ids,
            },
            "credential_values": {"anthropic_auth_type": "claude_subscription", "api_key": TOKEN},
        },
    )
    assert [(body["model_name"], body["litellm_params"]) for _, _, body in models if isinstance(body, dict)] == [
        ("claude-subscription-haiku", {"model": "anthropic/claude-haiku-5-5", "litellm_credential_name": "work"}),
        ("claude-subscription-sonnet", {"model": "anthropic/claude-sonnet-5-6", "litellm_credential_name": "work"}),
        ("claude-subscription-opus", {"model": "anthropic/claude-opus-5-6", "litellm_credential_name": "work"}),
    ]
    printed: Final = capsys.readouterr().out
    assert "claude-subscription-sonnet (claude-sonnet-5-6)" in printed
    assert TOKEN not in printed


@responses.activate
@pytest.mark.parametrize("paste", (False, True), ids=("nothing-captured", "asked-to-paste"))
def test_connect_falls_back_to_a_pasted_token(paste: bool) -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})
    sign_in: Final = _never("--paste must not start a sign-in") if paste else lambda: None

    connect_subscription(
        _gateway(), SetupToken(sign_in=sign_in, paste=lambda: TOKEN, now=lambda: NOW), "work", ("m",), paste=paste
    )

    stored: Final = _writes()[0][2]
    assert isinstance(stored, dict) and stored["credential_values"]["api_key"] == TOKEN


@responses.activate
@pytest.mark.parametrize("pasted", ("", "sk-ant-api03-example-example-example", f"{TOKEN} extra"))
def test_connect_saves_nothing_without_a_setup_token(pasted: str) -> None:
    _proxy()

    with pytest.raises(click.ClickException) as error:
        connect_subscription(_gateway(), _setup(pasted=pasted), "work", (), paste=False)

    assert _writes() == ()
    assert not pasted or pasted not in error.value.message


@responses.activate
def test_a_second_account_joins_the_first() -> None:
    _proxy((_credential("first"),), tuple(_model(model, "first", model) for model in DEFAULT_MODELS))
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "second", (), paste=False)

    added: Final = [body for _, _, body in _writes()[1:] if isinstance(body, dict)]
    assert [body["model_name"] for body in added] == list(DEFAULT_MODELS)
    assert {body["litellm_params"]["litellm_credential_name"] for body in added} == {"second"}


@responses.activate
@pytest.mark.parametrize("taken", tuple(DEFAULT_MODELS))
def test_connect_never_joins_a_metered_group_by_default_or_signs_in_first(taken: str) -> None:
    _proxy(models=(_model(taken, None, "1"),))
    setup: Final = SetupToken(sign_in=_never("signed in"), paste=_never("asked to paste"), now=lambda: NOW)

    with pytest.raises(click.ClickException, match=f"{taken} on this proxy already uses another credential"):
        connect_subscription(_gateway(), setup, "work", (), paste=False)

    assert _writes() == ()


@responses.activate
def test_an_explicit_model_joins_a_metered_group() -> None:
    model: Final = "claude-sonnet-5-6"
    _proxy(models=(_model(model, None, "1"),))
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", (model,), paste=False)

    _, added = _writes()
    assert added == (
        "POST",
        "/model/new",
        {
            "model_name": model,
            "litellm_params": {"model": f"anthropic/{model}", "litellm_credential_name": "work"},
            "model_info": added[2]["model_info"],
        },
    )


@responses.activate
@pytest.mark.parametrize(
    ("asked", "public", "upstream"),
    (
        ("claude-fable-5", "claude-fable-5", "anthropic/claude-fable-5"),
        ("anthropic/claude-fable-5", "anthropic/claude-fable-5", "anthropic/claude-fable-5"),
        ("fast=claude-haiku-5-5", "fast", "anthropic/claude-haiku-5-5"),
        ("fast = anthropic/claude-haiku-5-5", "fast", "anthropic/claude-haiku-5-5"),
    ),
    ids=("bare", "provider-prefixed", "own-name", "own-name-prefixed"),
)
def test_a_chosen_model_keeps_its_public_name_and_reaches_anthropic_under_one_prefix(
    asked: str, public: str, upstream: str
) -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", (asked,), paste=False)

    added: Final = [body for _, _, body in _writes()[1:] if isinstance(body, dict)]
    assert [(body["model_name"], body["litellm_params"]["model"]) for body in added] == [(public, upstream)]


@responses.activate
@pytest.mark.parametrize("asked", ("", "=claude-haiku-5-5", "anthropic/", "fast=anthropic/"))
def test_a_model_option_naming_no_model_saves_nothing(asked: str) -> None:
    _proxy()
    setup: Final = SetupToken(sign_in=_never("signed in"), paste=_never("asked to paste"), now=lambda: NOW)

    with pytest.raises(click.ClickException, match="names no model"):
        connect_subscription(_gateway(), setup, "work", (asked,), paste=False)

    assert _writes() == ()


@responses.activate
def test_a_subscription_joins_a_metered_group_on_request_and_disconnect_leaves_the_metered_deployment() -> None:
    group: Final = "anthropic/claude-fable-5"
    metered: Final = _model(group, None, "metered")
    _proxy(models=(metered,))
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", (group,), paste=False)

    joined: Final = _writes()[1][2]
    assert isinstance(joined, dict)
    assert (joined["model_name"], joined["litellm_params"]) == (
        group,
        {"model": "anthropic/claude-fable-5", "litellm_credential_name": "work"},
    )
    mine: Final = str(joined["model_info"]["id"])
    responses.reset()
    _proxy((_credential("work"),), (metered, _model(group, "work", mine)))
    responses.post(f"{PROXY}/model/delete", json={"message": "deleted"})
    responses.delete(f"{PROXY}/credentials/work", json={"success": True})

    disconnect_subscription(_gateway(), "work")

    assert [(path, body) for _, path, body in _writes()] == [
        ("/model/delete", {"id": mine}),
        ("/credentials/work", None),
    ]


@responses.activate
@pytest.mark.parametrize(
    ("groups", "warned"),
    (
        (("anthropic/*",), True),
        (("*",), True),
        (("openai/*",), False),
        (("anthropic/*", "anthropic/claude-fable-5"), False),
    ),
    ids=("provider-wildcard", "catch-all", "other-provider", "already-served-by-name"),
)
def test_connect_says_when_a_chosen_name_leaves_a_metered_wildcard_group(
    groups: tuple[str, ...], warned: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    _proxy(models=tuple(_model(group, None, group) for group in groups))
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", ("anthropic/claude-fable-5",), paste=False)

    notice: Final = f"anthropic/claude-fable-5 was served by the {groups[0]} group. Requests for anthropic/claude-fable-5 now go only to work."
    assert (notice in capsys.readouterr().out) is warned


@responses.activate
@pytest.mark.parametrize(
    ("chosen", "public"),
    (("anthropic/claude-fable-5", "anthropic/claude-fable-5"), ("anthropic/fast=claude-fable-5", "anthropic/fast")),
    ids=("same-name", "chosen-name"),
)
def test_connect_sees_a_wildcard_group_the_proxy_lists_as_the_models_it_serves(
    chosen: str, public: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/v1/model/info` lists a wildcard group as one row per model it serves, all with the group's id."""
    responses.get(f"{PROXY}/credentials", json={"success": True, "credentials": []})
    responses.get(f"{PROXY}/v1/model/info", json={"data": [_model("anthropic/claude-fable-5", None, "wild")]})
    responses.get(
        f"{PROXY}/v2/model/info",
        json={"data": [_model("anthropic/*", None, "wild")], "total_pages": 1},
        match=[responses.matchers.query_param_matcher({"wildcard_only": "true", "page": "1", "size": "500"})],
    )
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", (chosen,), paste=False)

    assert f"{public} was served by the anthropic/* group. Requests for {public} now go only to work." in (
        capsys.readouterr().out
    )


@responses.activate
def test_a_default_connect_never_asks_for_wildcard_groups() -> None:
    responses.get(f"{PROXY}/credentials", json={"success": True, "credentials": []})
    responses.get(f"{PROXY}/v1/model/info", json={"data": []})
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    connect_subscription(_gateway(), _setup(TOKEN), "work", (), paste=False)

    assert not any("/v2/model/info" in str(call.request.url) for call in responses.calls)


@responses.activate
def test_connect_never_replaces_a_credential_or_starts_a_sign_in_for_one() -> None:
    _proxy((_credential("work", "api_key"),))
    setup: Final = SetupToken(sign_in=_never("signed in"), paste=_never("asked to paste"), now=lambda: NOW)

    with pytest.raises(click.ClickException, match="already exists"):
        connect_subscription(_gateway(), setup, "work", (), paste=False)

    assert _writes() == ()


@responses.activate
def test_a_non_admin_is_told_why_before_signing_in() -> None:
    responses.get(f"{PROXY}/credentials", status=403, json={"error": "no"})
    setup: Final = SetupToken(sign_in=_never("signed in"), paste=_never("asked to paste"), now=lambda: NOW)

    with pytest.raises(click.ClickException, match="proxy admin"):
        connect_subscription(_gateway(), setup, "work", (), paste=False)


@responses.activate
def test_a_model_failure_says_the_credential_is_saved_and_hides_the_token() -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", status=500, json={"error": TOKEN})

    with pytest.raises(click.ClickException, match="work is saved but not every model was added") as error:
        connect_subscription(_gateway(), _setup(TOKEN), "work", (), paste=False)

    assert TOKEN not in error.value.message


def test_the_relayed_screen_never_shows_the_token_however_it_arrives() -> None:
    screen: Final = _screen(f"{TOKEN[:30]}\r\n{TOKEN[30:]}").encode()
    hidden: Final = hide_token(screen)

    assert all(hide_token(screen[:end]) == hidden[:end] for end in range(len(screen) + 1))
    assert b"example" not in hidden and b"exam" not in hidden
    assert hidden.startswith(screen[: screen.index(TOKEN[:10].encode())]) and hidden.count(b"\x1b[39m") == 2
    assert hide_token(b"Open your browser") == b"Open your browser"


@responses.activate
@pytest.mark.parametrize(
    "act",
    (
        lambda gateway, setup: connect_subscription(gateway, setup, "work", (), paste=False),
        lambda gateway, setup: reconnect_subscription(gateway, setup, "work", paste=False),
    ),
    ids=("connect", "reconnect"),
)
@pytest.mark.parametrize(
    "base_url",
    (
        "http://litellm.test",
        "HTTP://10.0.0.5:4000",
        "http://localhost.litellm.test",
        "http://127.0.0.1@litellm.test",
        "ftp://localhost",
        "litellm.test",
        "http://[",
    ),
)
def test_a_token_is_never_made_for_or_sent_to_a_remote_proxy_without_https(
    base_url: str, act: Callable[[Gateway, SetupToken], None]
) -> None:
    fail: Final = _never("signed in")
    with pytest.raises(click.ClickException, match=r"unencrypted|not valid"):
        act(_gateway(base_url), SetupToken(sign_in=fail, paste=fail, now=lambda: NOW))
    assert len(responses.calls) == 0


@responses.activate
@pytest.mark.parametrize("base_url", ("http://localhost:4000", "http://127.0.0.1:4000", "http://[::1]:4000"))
def test_a_proxy_on_this_computer_can_use_plain_http(base_url: str) -> None:
    responses.get(f"{base_url}/credentials", json={"credentials": [_credential("work")]})
    responses.patch(f"{base_url}/credentials/work", json={"success": True})

    reconnect_subscription(_gateway(base_url), _setup(TOKEN), "work", paste=False)

    assert len(_writes()) == 1


@responses.activate
def test_a_redirect_never_carries_the_token_elsewhere() -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", status=307, headers={"Location": "http://elsewhere.test/credentials"})
    responses.post("http://elsewhere.test/credentials", json={})

    with pytest.raises(click.ClickException):
        connect_subscription(_gateway(), _setup(TOKEN), "work", (), paste=False)

    assert [call.request.url for call in responses.calls if call.request.method == "POST"] == [f"{PROXY}/credentials"]


@responses.activate
def test_a_rejected_upload_never_repeats_the_token_the_proxy_echoed() -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", status=500, json={"error": TOKEN})

    with pytest.raises(click.ClickException) as raised:
        connect_subscription(_gateway(), _setup(TOKEN), "work", (), paste=False)

    assert TOKEN not in raised.value.message and raised.value.__cause__ is None


@responses.activate
def test_reconnect_changes_only_the_token_and_expiry() -> None:
    _proxy((_credential("team/work"),))
    responses.patch(f"{PROXY}/credentials/team%2Fwork", json={"success": True})

    reconnect_subscription(_gateway(), _setup(OTHER_TOKEN), "team/work", paste=False)

    ((method, path, body),) = _writes()
    assert (method, path) == ("PATCH", "/credentials/team%2Fwork")
    assert isinstance(body, dict)
    assert body["credential_values"] == {"anthropic_auth_type": "claude_subscription", "api_key": OTHER_TOKEN}
    assert body["credential_info"]["claude_subscription_expires_at"] == (NOW + timedelta(days=365)).isoformat()


@responses.activate
def test_disconnect_removes_only_its_own_models_before_the_credential() -> None:
    _proxy(
        (_credential("work"), _credential("home")),
        (_model("a", "work", "1"), _model("a", "home", "2"), _model("a", None, "3")),
    )
    responses.post(f"{PROXY}/model/delete", json={})
    responses.delete(f"{PROXY}/credentials/work", json={"success": True})

    disconnect_subscription(_gateway(), "work")

    assert [(method, path) for method, path, _ in _writes()] == [
        ("POST", "/model/delete"),
        ("DELETE", "/credentials/work"),
    ]
    assert _writes()[0][2] == {"id": "1"}


@responses.activate
def test_disconnect_removes_a_model_this_worker_does_not_list_yet_and_skips_one_already_gone() -> None:
    credential: Final = {
        **_credential("work"),
        "credential_info": {"claude_subscription_model_ids": ["gone", "unlisted"]},
    }
    _proxy((credential,))
    responses.post(
        f"{PROXY}/model/delete",
        status=400,
        json={"error": "Model with id=gone not found in db"},
        match=[responses.matchers.json_params_matcher({"id": "gone"})],
    )
    responses.post(f"{PROXY}/model/delete", json={}, match=[responses.matchers.json_params_matcher({"id": "unlisted"})])
    responses.delete(f"{PROXY}/credentials/work", json={"success": True})

    disconnect_subscription(_gateway(), "work")

    assert [body or path for _, path, body in _writes()] == [
        {"id": "gone"},
        {"id": "unlisted"},
        "/credentials/work",
    ]


@responses.activate
def test_disconnect_leaves_a_recorded_model_that_no_longer_uses_the_credential() -> None:
    credential: Final = {
        **_credential("work"),
        "credential_info": {"claude_subscription_model_ids": ["1", "2", "3"]},
    }
    _proxy((credential,), (_model("a", "work", "1"), _model("a", "home", "2"), _model("a", None, "3")))
    responses.post(f"{PROXY}/model/delete", json={})
    responses.delete(f"{PROXY}/credentials/work", json={"success": True})

    disconnect_subscription(_gateway(), "work")

    assert [body or path for _, path, body in _writes()] == [{"id": "1"}, "/credentials/work"]


@responses.activate
def test_disconnect_deletes_nothing_when_a_config_file_model_uses_the_credential() -> None:
    in_config_file: Final = {**_model("config-haiku", "work", "2"), "model_info": {"id": "2", "db_model": False}}
    _proxy((_credential("work"),), (_model("a", "work", "1"), in_config_file))

    with pytest.raises(click.ClickException, match=re.escape("models in config.yaml use it: config-haiku")):
        disconnect_subscription(_gateway(), "work")

    assert _writes() == ()


@responses.activate
@pytest.mark.parametrize(
    "act",
    (
        lambda gateway: reconnect_subscription(gateway, _setup(TOKEN), "metered", paste=False),
        lambda gateway: disconnect_subscription(gateway, "metered"),
    ),
    ids=("reconnect", "disconnect"),
)
def test_other_credentials_are_out_of_reach(act: Callable[[Gateway], None]) -> None:
    _proxy((_credential("metered", "api_key"),), (_model("a", "metered", "1"),))

    with pytest.raises(click.ClickException, match="No Claude subscription called metered"):
        act(_gateway())

    assert _writes() == ()


@responses.activate
def test_status_lists_each_subscription_with_its_models_and_expiry(capsys: pytest.CaptureFixture[str]) -> None:
    _proxy(
        (
            _credential("current", expires=NOW + timedelta(days=30)),
            _credential("old", expires=NOW),
            _credential("by-hand"),
            _credential("metered", "api_key"),
        ),
        (_model("b", "current", "1"), _model("a", "current", "2", upstream="claude-opus-5-6")),
    )

    show_status(_gateway(), NOW)

    assert capsys.readouterr().out.splitlines() == [
        "current: expires by 2030-01-31, models: a (claude-opus-5-6), b",
        "old: expired, run `lite claude reconnect old`, models: none",
        "by-hand: expiry unknown, models: none",
    ]


@responses.activate
def test_the_command_line_reaches_the_subscription_commands_and_hides_a_pasted_token() -> None:
    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    result: Final = CliRunner().invoke(
        cli,
        ["--base-url", PROXY, "--api-key", "sk-test", "claude", "connect", "work", "--paste", "--model", "m"],
        input=f"{TOKEN}\n",
    )

    assert result.exit_code == 0, result.output
    assert "Connected work. Models: m" in result.output
    assert TOKEN not in result.output


@pytest.mark.parametrize(
    ("arguments", "forwarded"),
    (
        (("--resume",), ["--resume"]),
        (("-p", "status"), ["-p", "status"]),
        (("--", "connect"), ["connect"]),
        (("explain", "connect"), ["explain", "connect"]),
        ((), []),
    ),
)
def test_every_other_claude_argument_still_reaches_claude(
    arguments: tuple[str, ...], forwarded: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: Final[list[tuple[str, list[str]]]] = []
    monkeypatch.setattr(
        "litellm.proxy.client.cli.commands.agents._launch",
        lambda _ctx, binary, args, **_options: launched.append((binary, args)),
    )

    result: Final = CliRunner().invoke(cli, ["--base-url", PROXY, "--api-key", "sk-test", "claude", *arguments])

    assert result.exit_code == 0, result.output
    assert launched == [("claude", forwarded)]


def test_the_lite_shell_runs_a_subscription_command_instead_of_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shell calls `main` on the command, which invokes it directly rather than through the parent group."""
    from litellm.proxy.client.cli.main import cli

    monkeypatch.setenv("LITELLM_PROXY_URL", "http://gateway.example.com")
    with pytest.raises(click.ClickException, match="would send your Claude token unencrypted"):
        cli.commands["claude"].main(
            ["connect", "work", "--paste"],
            prog_name="claude",
            standalone_mode=False,
            obj={"base_url": "http://gateway.example.com", "api_key": "sk-test"},
        )


@responses.activate
def test_two_models_under_one_name_stop_before_the_sign_in() -> None:
    _proxy()
    setup: Final = SetupToken(sign_in=_never("signed in"), paste=_never("asked to paste"), now=lambda: NOW)

    with pytest.raises(click.ClickException, match="share a name"):
        connect_subscription(_gateway(), setup, "work", ("fast=claude-haiku-5-5", "fast=claude-opus-5-6"), paste=False)

    assert _writes() == ()


@responses.activate
def test_a_name_typed_with_spaces_is_the_name_the_proxy_saves_on_the_credential_and_its_models() -> None:
    from click.testing import CliRunner

    from litellm.proxy.client.cli.commands.claude_subscription import claude_subscription_group

    _proxy()
    responses.post(f"{PROXY}/credentials", json={"success": True})
    responses.post(f"{PROXY}/model/new", json={"model_id": "new"})

    result: Final = CliRunner().invoke(
        claude_subscription_group,
        ["connect", " work ", "--paste", "--model", "claude-fable-5"],
        input=f"{TOKEN}\n",
        obj={"base_url": PROXY, "api_key": "sk-test"},
    )

    assert result.exit_code == 0, result.output
    (_, _, credential), (_, _, model) = _writes()
    assert (credential["credential_name"], model["litellm_params"]["litellm_credential_name"]) == ("work", "work")
