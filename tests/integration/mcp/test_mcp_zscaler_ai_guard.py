import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, gateway_from_environment
from integration._support.mcp import EntryPoint, McpCaller, McpPeer, mcp_peer, register_mcp, tool_calls
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

MODES: Final = ("pre_mcp_call", "during_mcp_call", "post_mcp_call")
POLICY_ID: Final = 27
TEAM_POLICY_ID: Final = 91
BLOCKED_DESCRIPTION: Final = "Multiply two integers"
MISSING_POLICY_ARGUMENT: Final = 37
MISSING_POLICY_POST_RESULT: Final = 139


def _verdict(request: Request) -> Reply:
    payload: Final = json.loads(request.body)
    content: Final = payload["content"]
    if payload["direction"] == "IN" and content.startswith("{"):
        argument: Final = json.loads(content.splitlines()[0])["arguments"].get("b")
        if argument == MISSING_POLICY_ARGUMENT:
            return Reply(body=b'{"statusCode":404,"errorMsg":"Policy not found"}')
        block = BLOCKED_DESCRIPTION in content or argument == 23
    else:
        numbers: Final = [int(part) for part in content.split() if part.isdecimal()]
        if MISSING_POLICY_POST_RESULT in numbers:
            return Reply(body=b'{"statusCode":404,"errorMsg":"Policy not found"}')
        block = any(number % 2 == 1 for number in numbers)
    return Reply(body=json.dumps({"statusCode": 200, "action": "BLOCK" if block else "ALLOW"}).encode())


def _config(url: str, root: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["guardrails"] = [
        {
            "guardrail_name": f"zscaler-{mode}",
            "litellm_params": {
                "guardrail": "zscaler_ai_guard",
                "mode": mode,
                "api_base": url,
                "api_key": "synthetic-zscaler-mcp-key",
                "policy_id": POLICY_ID,
            },
        }
        for mode in MODES
    ]
    path: Final = root / "zscaler-mcp.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    zscaler: Wire
    peer: McpPeer
    scenario: Scenario
    alias: str
    server_id: str

    def caller(self, entry: EntryPoint, mode: str | None) -> McpCaller:
        key: Final = self.scenario.key(
            object_permission={"mcp_servers": [self.server_id]},
            guardrails=[f"zscaler-{mode}"] if mode else [],
        )
        return McpCaller(self.proxy, key, entry, self.alias)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    root: Final = tmp_path_factory.mktemp("zscaler-mcp")
    alias: Final = "zscalermcp" + uuid.uuid4().hex[:8]
    with (
        gateway_from_environment() as gateway,
        wire_server(_verdict) as zscaler,
        mcp_peer() as peer,
        owned_proxy_process(gateway, root, {}, config=_config(zscaler.url, root), workers=2) as owned,
        owned.gateway.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias)
        yield Rig(owned.gateway, zscaler, peer, scenario, alias, server_id)


def test_zscaler_mcp_modes_are_loaded_and_available_to_the_admin_ui(rig: Rig) -> None:
    listed: Final = rig.proxy.request("GET", "/v2/guardrails/list")
    settings: Final = rig.proxy.request("GET", "/guardrails/ui/add_guardrail_settings")

    assert listed.status_code == 200, listed.text
    assert settings.status_code == 200, settings.text
    assert {item["guardrail_name"]: item["litellm_params"]["mode"] for item in listed.json()["guardrails"]} == {
        f"zscaler-{mode}": mode for mode in MODES
    }, listed.text
    assert set(settings.json()["supported_modes_by_provider"]["zscaler_ai_guard"]) >= {
        "pre_call",
        "post_call",
        *MODES,
    }, settings.text


@pytest.mark.parametrize("entry", ("mcp", "rest"))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("blocked", (False, True))
def test_zscaler_scans_mcp_calls_and_applies_the_verdict(rig: Rig, entry: EntryPoint, mode: str, blocked: bool) -> None:
    arguments: Final = {"a": 20 + 4 * MODES.index(mode) + 2 * (entry == "rest"), "b": 23 if blocked else 22}
    expected_result: Final = str(sum(arguments.values()))
    caller: Final = rig.caller(entry, mode)

    outcome: Final = caller.call(f"{rig.alias}-add", arguments, server_id=rig.server_id)

    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    requests: Final = [
        payload
        for payload in recorded
        if payload["direction"] != "IN" or json.loads(payload["content"].splitlines()[0])["arguments"] != {}
    ]
    assert len(requests) == 1, (outcome.raw, recorded)
    payload: Final = requests[0]
    assert payload["policyId"] == POLICY_ID, payload
    if mode == "post_mcp_call":
        assert payload["direction"] == "OUT" and expected_result in payload["content"].split(), payload
    else:
        assert payload["direction"] == "IN", payload
        assert json.loads(payload["content"].splitlines()[0]) == {"name": "add", "arguments": arguments}, payload
        if mode == "during_mcp_call":
            assert len(payload["content"].splitlines()) == 1, payload
    upstream_calls: Final = tuple(
        call for call in tool_calls(rig.peer.drain()) if call["body"]["params"]["arguments"] == arguments
    )
    if blocked:
        assert outcome.error is not None and "Content blocked by Zscaler AI Guard" in outcome.raw, outcome.raw
        assert outcome.text != expected_result, outcome.raw
        if mode == "pre_mcp_call":
            assert upstream_calls == (), upstream_calls
        elif mode == "post_mcp_call":
            assert len(upstream_calls) == 1, upstream_calls
    else:
        assert outcome.ok and outcome.text == expected_result, outcome.raw
        assert len(upstream_calls) == 1, upstream_calls


def test_zscaler_does_not_scan_a_tool_call_when_the_key_does_not_select_it(rig: Rig) -> None:
    caller: Final = rig.caller("rest", None)

    arguments: Final = {"a": 60, "b": 23}
    outcome: Final = caller.call(f"{rig.alias}-add", arguments, server_id=rig.server_id)

    assert outcome.ok and outcome.text == "83", outcome.raw
    assert rig.zscaler.drain() == ()


def test_zscaler_blocks_tool_descriptions_during_tools_list(rig: Rig) -> None:
    caller: Final = rig.caller("mcp", "pre_mcp_call")

    outcome: Final = caller.list_tools()
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    multiply: Final = [
        payload for payload in recorded if json.loads(payload["content"].splitlines()[0])["name"] == "multiply"
    ]

    assert outcome.ok and f"{rig.alias}-add" in outcome.tools, (outcome.raw, recorded)
    assert f"{rig.alias}-multiply" not in outcome.tools, (outcome.raw, recorded)
    assert len(multiply) == 1 and BLOCKED_DESCRIPTION in multiply[0]["content"], multiply


@pytest.mark.parametrize("mode", MODES)
def test_zscaler_uses_team_policy_for_mcp_call(rig: Rig, mode: str) -> None:
    team: Final = rig.scenario.team(
        metadata={"zguard_policy_id": TEAM_POLICY_ID},
        object_permission={"mcp_servers": [rig.server_id]},
    )
    key: Final = rig.scenario.key(
        team_id=team,
        object_permission={"mcp_servers": [rig.server_id]},
        guardrails=[f"zscaler-{mode}"],
    )
    caller: Final = McpCaller(rig.proxy, key, "mcp", rig.alias)

    arguments: Final = {"a": 60 + 2 * MODES.index(mode), "b": 22}
    expected_result: Final = str(sum(arguments.values()))
    outcome: Final = caller.call(f"{rig.alias}-add", arguments, server_id=rig.server_id)
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]

    assert outcome.ok, outcome.raw
    calls: Final = [
        payload
        for payload in recorded
        if (
            payload["direction"] == "OUT" and expected_result in payload["content"].split()
            if mode == "post_mcp_call"
            else payload["direction"] == "IN"
            and json.loads(payload["content"].splitlines()[0])["arguments"] == arguments
        )
    ]
    assert len(calls) == 1 and calls[0]["policyId"] == TEAM_POLICY_ID, recorded


@pytest.mark.parametrize("mode", MODES)
def test_zscaler_withholds_mcp_result_on_vendor_policy_error(rig: Rig, mode: str) -> None:
    arguments: Final = {"a": 100 + MODES.index(mode), "b": MISSING_POLICY_ARGUMENT}
    expected_result: Final = str(sum(arguments.values()))
    caller: Final = rig.caller("mcp", mode)

    outcome: Final = caller.call(f"{rig.alias}-add", arguments, server_id=rig.server_id)
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    upstream: Final = tuple(
        call for call in tool_calls(rig.peer.drain()) if call["body"]["params"]["arguments"] == arguments
    )

    assert outcome.status == 200 and not outcome.ok, outcome.raw
    assert "Policy not found" in outcome.raw and outcome.text != expected_result, outcome.raw
    if mode == "post_mcp_call":
        assert len(upstream) == 1, upstream
        assert any(
            payload["direction"] == "OUT" and expected_result in payload["content"].split() for payload in recorded
        ), recorded
    else:
        assert any(
            payload["direction"] == "IN" and json.loads(payload["content"].splitlines()[0])["arguments"] == arguments
            for payload in recorded
        ), recorded
        if mode == "pre_mcp_call":
            assert upstream == (), upstream
