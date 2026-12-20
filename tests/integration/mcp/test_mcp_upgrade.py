import json
import os
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario, list_value, object_value
from integration._support.database import scratch_database
from integration._support.mcp import (
    EntryPoint,
    JsonRpcFailure,
    McpCaller,
    McpPeer,
    ScriptedTool,
    echo_tool,
    mcp_peer,
    openapi_peer,
    register_mcp,
    scripted_peer,
    tool_calls,
)
from integration._support.mcp_grants import SUBJECTS, Caller, create_toolset, grant
from integration._support.mcp_release import CouldNotCheck, installed_release, released_proxy
from integration._support.ports import allocate_port
from integration._support.process import MIGRATE_DEPLOY, owned_proxy
from integration._support.wire import Reply
from pydantic import JsonValue, TypeAdapter

from tests.integration.mcp.last_release import INTENDED, KNOWN_BUGS, judge
from tests.unit.proxy.mcp_server.auth.last_release import access_rule as recorded_rule
from tests.unit.proxy.mcp_server.auth.last_release.record import VERSION

ANSWER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
RELEASE_PYTHON: Final = Path(os.environ.get("MCP_LAST_RELEASE_PYTHON", ""))
NUMBERS: Final = MappingProxyType({"a": 2, "b": 3})
SENT_BY_CALLER: Final = " ".join(("Bearer", "sent-by-caller"))
NOTHING: Final[Mapping[str, str]] = MappingProxyType({})
TRANSPORT_HEADERS: Final = frozenset(
    {"host", "content-length", "user-agent", "accept", "accept-encoding", "connection", "content-type"}
)


@dataclass(frozen=True, slots=True)
class Peers:
    math: McpPeer
    notes: McpPeer
    ledger: McpPeer
    pets: McpPeer
    down: McpPeer


@dataclass(frozen=True, slots=True)
class World:
    """``callers`` maps a caller's name to the headers it sends, so the questions need no key."""

    gateway: Gateway
    peers: Peers
    callers: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True, slots=True)
class Question:
    name: str
    ask: Callable[[World], httpx.Response]


SetUp: TypeAlias = Callable[[Scenario, Peers], Mapping[str, Mapping[str, str]]]


@contextmanager
def _peers() -> Iterator[Peers]:
    refuse: Final = ScriptedTool("refuse", lambda params: JsonRpcFailure({"code": -32050, "message": "ledger closed"}))
    crash: Final = ScriptedTool("crash", lambda params: Reply(status=500, body=b"ledger crashed"))
    with (
        mcp_peer() as math,
        mcp_peer("sse") as notes,
        scripted_peer(echo_tool("ping"), refuse, crash) as ledger,
        openapi_peer() as pets,
    ):
        down: Final = McpPeer(f"http://127.0.0.1:{allocate_port()}/mcp", ledger.calls)
        yield Peers(math, notes, ledger, pets, down)


def _server(scenario: Scenario, name: str, peer: McpPeer, fields: Mapping[str, JsonValue] = NOTHING) -> str:
    return register_mcp(scenario, peer, name, server_id=f"srv-{name}", **fields)


def _granting(*servers: str) -> JsonValue:
    return {"mcp_servers": list(servers)}


def _sent(key: str) -> Mapping[str, str]:
    return {"x-litellm-api-key": key}


def _sent_by(caller: Caller) -> Mapping[str, str]:
    return {**_sent(caller.key), **caller.headers}


def _everyone(scenario: Scenario, peers: Peers) -> Mapping[str, Mapping[str, str]]:
    ledger: Final = peers.ledger
    math: Final = _server(scenario, "math", peers.math, {"mcp_access_groups": ["science"]})
    notes: Final = _server(scenario, "notes", peers.notes)
    reachable: Final = (
        math,
        notes,
        _server(scenario, "pets", peers.pets),
        _server(
            scenario, "bearer", ledger, {"auth_type": "bearer_token", "credentials": {"auth_value": "stored-bearer"}}
        ),
        _server(scenario, "apikey", ledger, {"auth_type": "api_key", "credentials": {"auth_value": "stored-key"}}),
        _server(scenario, "tenant", ledger, {"extra_headers": ["x-tenant"], "static_headers": {"x-region": "north"}}),
        _server(
            scenario, "trimmed", ledger, {"allowed_tools": ["ping"], "tool_name_to_display_name": {"ping": "knock"}}
        ),
    )
    own: Final = _server(scenario, "own", ledger, {"auth_type": "api_key", "is_byok": True})
    delegated: Final = _server(
        scenario,
        "delegated",
        ledger,
        {
            "auth_type": "oauth2",
            "authorization_url": "https://idp.example.invalid/authorize",
            "token_url": "https://idp.example.invalid/token",
        },
    )
    _server(scenario, "open", ledger, {"allow_all_keys": True})
    _server(scenario, "withheld", ledger)
    down: Final = _server(scenario, "down", peers.down)
    toolset: Final = create_toolset(scenario, ((math, "add"), (notes, "multiply")), toolset_name="arithmetic")

    with_credential: Final = _sent(scenario.key(user_id=scenario.user(), object_permission=_granting(own)))
    stored: Final = scenario.gateway.client.post(
        f"/v1/mcp/server/{own}/user-credential", json={"credential": "own-key"}, headers=with_credential
    )
    assert stored.status_code in (200, 201), stored.text
    blocked: Final = scenario.key(object_permission=_granting(math))
    scenario.gateway.post("/key/block", {"key": blocked})
    narrowed: Final = scenario.team(object_permission=_granting(math, notes))
    in_narrowed: Final = scenario.key(team_id=narrowed, object_permission=_granting(math, notes))
    scenario.gateway.post("/team/update", {"team_id": narrowed, "object_permission": _granting(math)})
    adders: Final = scenario.team(
        object_permission={"mcp_servers": [math, notes], "mcp_tool_permissions": {math: ["add"]}}
    )
    in_adders: Final = scenario.key(
        team_id=adders,
        object_permission={"mcp_servers": [math], "mcp_tool_permissions": {math: ["add", "multiply"]}},
    )
    return {
        **{
            f"{subject}-limited": _sent_by(
                grant(scenario, subject, (math,), (math, notes), access_group="science", allowed_tools={math: ("add",)})
            )
            for subject in SUBJECTS
            if subject != "org"
        },
        "key-and-team": _sent(in_adders),
        "team-narrowed-later": _sent(in_narrowed),
        "server-by-name": _sent(scenario.key(object_permission=_granting("math", "from_config"))),
        "named-toolset": _sent(scenario.key(object_permission={"mcp_toolsets": [toolset]})),
        "no-grant": _sent(scenario.key()),
        "opted-out": _sent(scenario.key(object_permission=_granting("no-mcp-servers"))),
        "bearer-header": {"Authorization": f"Bearer {scenario.key(object_permission=_granting(math))}"},
        "blocked": _sent(blocked),
        "unknown-key": _sent(f"{scenario.key()}-absent"),
        "anonymous": {},
        "everything": _sent(scenario.key(object_permission=_granting(*reachable))),
        "own-credential": with_credential,
        "without-own-credential": _sent(scenario.key(user_id=scenario.user(), object_permission=_granting(own))),
        "oauth-user": _sent(scenario.key(user_id=scenario.user(), object_permission=_granting(delegated))),
        "half-broken": _sent(scenario.key(object_permission=_granting(math, down))),
        "admin": _sent(scenario.gateway.key),
    }


def _organizations(scenario: Scenario, peers: Peers) -> Mapping[str, Mapping[str, str]]:
    math: Final = _server(scenario, "math", peers.math)
    notes: Final = _server(scenario, "notes", peers.notes)
    return {"org-limited": _sent_by(grant(scenario, "org", (math,), (math, notes)))}


def _asks(
    caller: str,
    does: str,
    method: str,
    params: Mapping[str, JsonValue],
    entry: EntryPoint,
    alias: str | None,
    sending: Mapping[str, str],
) -> Question:
    door: Final = {"mcp": "", "root": " at /mcp/", "sse": " over SSE"}.get(entry, f" at /{alias}/mcp")
    extra: Final = "".join(f" with {name}: {value}" for name, value in sending.items())
    return Question(
        f"{caller} {does}{door}{extra}",
        lambda world: McpCaller(world.gateway, None, entry, alias, {**world.callers[caller], **sending}).rpc(
            method, params
        ),
    )


def _lists(
    caller: str, entry: EntryPoint = "mcp", alias: str | None = None, sending: Mapping[str, str] = NOTHING
) -> Question:
    return _asks(caller, "lists", "tools/list", {}, entry, alias, sending)


def _calls(
    caller: str,
    tool: str,
    entry: EntryPoint = "mcp",
    alias: str | None = None,
    sending: Mapping[str, str] = NOTHING,
    arguments: Mapping[str, JsonValue] = NUMBERS,
) -> Question:
    params: Final = {"name": tool, "arguments": dict(arguments)}
    return _asks(caller, f"calls {tool}", "tools/call", params, entry, alias, sending)


def _rest_lists(caller: str, params: Mapping[str, str] = NOTHING) -> Question:
    return Question(
        f"{caller} lists over REST {dict(params)}",
        lambda world: world.gateway.client.get("/mcp-rest/tools/list", headers=world.callers[caller], params=params),
    )


def _rest_calls(caller: str, body: Mapping[str, JsonValue]) -> Question:
    return Question(
        f"{caller} calls over REST {dict(body)}",
        lambda world: world.gateway.client.post(
            "/mcp-rest/tools/call", headers=world.callers[caller], json={"arguments": dict(NUMBERS), **body}
        ),
    )


def _reads(path: str) -> Question:
    return Question(f"anyone reads {path}", lambda world: world.gateway.client.get(path))


LIMITED: Final = (
    *(f"{subject}-limited" for subject in SUBJECTS if subject != "org"),
    *("key-and-team", "team-narrowed-later", "server-by-name", "named-toolset", "no-grant", "opted-out"),
    *("bearer-header", "blocked", "unknown-key", "anonymous"),
)
EVERYONE: Final = (
    *(_lists(caller) for caller in LIMITED),
    *(_calls(caller, "math-multiply") for caller in LIMITED),
    _lists("everything"),
    _lists("everything", "root"),
    _lists("everything", "sse"),
    _lists("everything", "server_mcp", "math"),
    _lists("everything", "server_mcp", "withheld"),
    _lists("everything", "server_mcp", "absent"),
    _lists("everything", sending={"x-mcp-servers": "notes,math"}),
    _lists("everything", sending={"x-mcp-servers": "science"}),
    _lists("everything", sending={"x-mcp-servers": "withheld"}),
    _lists("named-toolset", "server_mcp", "toolset/arithmetic"),
    _lists("admin"),
    _lists("half-broken"),
    _lists("without-own-credential"),
    _lists("oauth-user"),
    _lists("oauth-user", "server_mcp", "delegated"),
    _lists("anonymous", "server_mcp", "delegated"),
    _lists("anonymous", "sse"),
    _calls("everything", "notes-add"),
    _calls("everything", "notes-add", "root"),
    _calls("everything", "notes-add", "sse"),
    _calls("everything", "math-add", "server_mcp", "math"),
    _calls("everything", "add", "server_mcp", "math"),
    _calls("everything", "add"),
    _calls("everything", "withheld-ping"),
    _calls("everything", "math-absent"),
    _calls("everything", "absent-ping"),
    _calls("everything", "math-add", arguments={"a": "two"}),
    _calls("everything", "math-fail"),
    _calls("everything", "pets-getpet", arguments={"petId": "7"}),
    _calls("everything", "pets-createpet", arguments={"body": {"name": "rex"}}),
    _calls("everything", "knock"),
    _calls("everything", "trimmed-ping"),
    _calls("everything", "trimmed-refuse"),
    _calls("everything", "bearer-refuse"),
    _calls("everything", "bearer-crash"),
    _calls("everything", "bearer-ping"),
    _calls("everything", "bearer-ping", sending={"x-mcp-bearer-authorization": SENT_BY_CALLER}),
    _calls("everything", "bearer-ping", sending={"x-mcp-auth": SENT_BY_CALLER}),
    _calls("everything", "apikey-ping"),
    _calls("everything", "tenant-ping", sending={"x-tenant": "blue", "x-unlisted": "dropped"}),
    _calls("own-credential", "own-ping"),
    _calls("without-own-credential", "own-ping"),
    _calls("oauth-user", "delegated-ping"),
    _calls("half-broken", "down-ping"),
    _calls("server-by-name", "from_config-ping"),
    _rest_lists("everything"),
    _rest_lists("everything", {"server_id": "srv-math"}),
    _rest_lists("everything", {"server_id": "srv-withheld"}),
    _rest_lists("everything", {"server_id": "srv-absent"}),
    _rest_lists("named-toolset", {"toolset_name": "arithmetic"}),
    _rest_lists("unknown-key"),
    _rest_calls("everything", {"server_id": "srv-math", "name": "add"}),
    _rest_calls("everything", {"name": "math-add"}),
    _rest_calls("everything", {"server_id": "srv-withheld", "name": "ping"}),
    _rest_calls("everything", {"server_id": "srv-math", "name": "absent"}),
    _rest_calls("everything", {"server_id": "srv-bearer", "name": "refuse"}),
    _rest_calls("without-own-credential", {"server_id": "srv-own", "name": "ping"}),
    _rest_calls("anonymous", {"server_id": "srv-math", "name": "add"}),
    _reads("/.well-known/oauth-protected-resource/mcp/delegated"),
    _reads("/.well-known/oauth-authorization-server/mcp/delegated"),
)
ORGANIZATIONS: Final = (
    _lists("org-limited"),
    _calls("org-limited", "math-multiply"),
    _calls("org-limited", "notes-add"),
    _rest_lists("org-limited", {"server_id": "srv-notes"}),
)


# If these fail on the release itself, its answers say nothing about the upgrade.
ANSWERED_BY_EVERY_UPSTREAM: Final = frozenset(
    {"everything calls math-add at /math/mcp", "everything calls notes-add", "everything calls bearer-ping"}
)
ANSWERED_IN_AN_ORGANIZATION: Final = frozenset({"org-limited calls math-multiply"})


def _succeeded(answer: JsonValue) -> bool:
    return '"isError": false' in json.dumps(answer)


def _reached_upstream(peer: McpPeer) -> JsonValue:
    return [
        {
            "params": object_value(call["body"])["params"],
            "headers": {
                name: value for name, value in object_value(call["headers"]).items() if name not in TRANSPORT_HEADERS
            },
        }
        for call in tool_calls(peer.drain())
    ]


def _body(response: httpx.Response, address: str) -> JsonValue:
    events: Final = tuple(line[5:] for line in response.text.splitlines() if line.startswith("data:"))
    text: Final = (events[-1] if events else response.text).replace(address, "<gateway>")
    try:
        body: Final = ANSWER.validate_json(text)
    except ValueError:
        return text
    if not (isinstance(body, dict) and "tools" in body):
        return body
    # REST walks a set of servers, so the order of its tools changes from one process to the next
    return {**body, "tools": sorted(list_value(body["tools"]), key=json.dumps)}


def _answer(world: World, question: Question) -> JsonValue:
    world.peers.ledger.drain()
    address: Final = str(world.gateway.client.base_url).rstrip("/")
    try:
        response: Final = question.ask(world)
    except httpx.TransportError as error:
        raise AssertionError(f"{question.name}: {error!r}") from error
    return {
        "status": response.status_code,
        "www-authenticate": response.headers.get("www-authenticate", "").replace(address, "<gateway>"),
        "body": _body(response, address),
        "reached upstream": _reached_upstream(world.peers.ledger),
    }


def _config(directory: Path, peers: Peers) -> Path:
    path: Final = directory / "upgrade.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "store_model_in_db": True,
                },
                "mcp_servers": {"from_config": {"url": peers.ledger.url, "transport": "http"}},
            }
        )
    )
    return path


def _settings(gateway: Gateway, database: str) -> Mapping[str, str]:
    return {
        **{name: os.environ[name] for name in ("HOME", "INTEGRATION_RUN_ID", "LITELLM_LICENSE") if name in os.environ},
        "DATABASE_URL": database,
        "LITELLM_MASTER_KEY": gateway.key,
        "LITELLM_SALT_KEY": uuid.uuid4().hex,
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }


def _replayed(
    gateway: Gateway,
    directory: Path,
    set_up: SetUp,
    questions: tuple[Question, ...],
) -> Iterator[tuple[str, JsonValue, JsonValue]]:
    with scratch_database("upgrade") as database, _peers() as peers:
        settings: Final = _settings(gateway, database)
        config: Final = _config(directory, peers)
        with released_proxy(RELEASE_PYTHON, directory, settings, config) as released:
            world: Final = World(released, peers, set_up(Scenario(released, ExitStack()), peers))
            then: Final = tuple(_answer(world, question) for question in questions)
        harness: Final = {name: os.environ[name] for name in ("PATH", "PYTHONPATH", "INTEGRATION_RESULTS_DIR")}
        with owned_proxy(
            gateway,
            directory,
            settings,
            config=config,
            database_setup=MIGRATE_DEPLOY,
            inherited={**harness, **settings},
        ) as current:
            after: Final = replace(world, gateway=current)
            for question, answered in zip(questions, then, strict=True):
                yield question.name, answered, _answer(after, question)


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("set_up", "questions", "works", "count", "licensed"),
    (
        pytest.param(_everyone, EVERYONE, ANSWERED_BY_EVERY_UPSTREAM, 96, True, id="everyone"),
        pytest.param(
            _organizations,
            ORGANIZATIONS,
            ANSWERED_IN_AN_ORGANIZATION,
            4,
            bool(os.environ.get("LITELLM_LICENSE")),
            id="organizations",
        ),
    ),
)
def test_answers_survive_the_upgrade_from_the_last_release(
    gateway: Gateway,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    set_up: SetUp,
    questions: tuple[Question, ...],
    works: frozenset[str],
    count: int,
    licensed: bool,
) -> None:
    assert licensed, "organizations are enterprise-only: this case needs LITELLM_LICENSE (CI forwards it)"
    declared: Final = INTENDED + KNOWN_BUGS
    answers: Final = tuple(_replayed(gateway, tmp_path, set_up, questions))
    working: Final = frozenset(name for name, then, _ in answers if _succeeded(then))
    assert works <= working, f"could not check: on {VERSION} itself these failed: {sorted(works - working)}"
    problems: Final = tuple(
        problem for name, then, now in answers if (problem := judge(name, then, now, declared)) is not None
    )
    compared: Final = len(frozenset(name for name, _, _ in answers))
    record_property("questions compared with the last release", compared)
    assert not problems, "\n\n".join((f"{len(problems)} problems in {compared} answers", *problems))
    assert compared == count


def test_the_recorded_rule_is_the_one_the_release_ships() -> None:
    shipped: Final = installed_release(RELEASE_PYTHON) / "litellm/proxy/mcp_server/auth/access_rule.py"
    if not shipped.exists():
        pytest.skip(f"not compared: this release has no rule file (litellm {VERSION})")
    assert Path(recorded_rule.__file__).read_text() == shipped.read_text()


CHECKOUT: Final = {"PYTHONPATH": str(Path(__file__).resolve().parents[3])}


@pytest.mark.parametrize(
    ("python", "leaked", "reason"),
    (
        pytest.param(Path(""), NOTHING, "names no interpreter", id="missing interpreter"),
        pytest.param(Path(sys.executable), NOTHING, "which is outside", id="this checkout"),
        pytest.param(RELEASE_PYTHON, CHECKOUT, "which is outside", id="checkout on the path"),
        pytest.param(RELEASE_PYTHON, NOTHING, "exited with 1 before it was ready", id="will not boot"),
    ),
)
def test_a_release_that_cannot_be_asked_is_reported_as_not_checked(
    gateway: Gateway, tmp_path: Path, python: Path, leaked: Mapping[str, str], reason: str
) -> None:
    settings: Final = {**_settings(gateway, "postgresql://127.0.0.1:1/absent"), **leaked}
    with (
        pytest.raises(CouldNotCheck, match=f"could not check against litellm.*{reason}"),
        released_proxy(python, tmp_path, settings, tmp_path / "absent.yaml"),
    ):
        pytest.fail("the proxy served")
