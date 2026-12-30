import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, gateway_from_environment
from integration._support.mcp import (
    EntryPoint,
    JsonRpc,
    McpCaller,
    McpPeer,
    ScriptedTool,
    register_mcp,
    scripted_peer,
    tool_calls,
)
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

MODES: Final = ("pre_mcp_call", "during_mcp_call", "post_mcp_call")
POLICY_ID: Final = 27
TEAM_POLICY_ID: Final = 91
BLOCKED_DESCRIPTION: Final = "Blocked tool description"
BLOCKED_INPUT: Final = "block-input"
BLOCKED_NUMBER: Final = 4111111111111111
MISSING_POLICY_INPUT: Final = "missing-policy"
ECHO_DESCRIPTION: Final = "Echo a string"


def _verdict(request: Request) -> Reply:
    payload: Final = json.loads(request.body)
    content: Final = payload["content"]
    if MISSING_POLICY_INPUT in content:
        return Reply(body=b'{"statusCode":404,"errorMsg":"Policy not found"}')
    block: Final = BLOCKED_DESCRIPTION in content or BLOCKED_INPUT in content or str(BLOCKED_NUMBER) in content
    return Reply(body=json.dumps({"statusCode": 200, "action": "BLOCK" if block else "ALLOW"}).encode())


def _echo(params: JsonRpc) -> JsonRpc:
    return {"content": [{"type": "text", "text": params["arguments"]["text"]}]}


def _accept_number(_: JsonRpc) -> JsonRpc:
    return {"content": [{"type": "text", "text": "Number accepted"}]}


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
        scripted_peer(
            ScriptedTool("echo", _echo, ECHO_DESCRIPTION),
            ScriptedTool("hidden", _echo, BLOCKED_DESCRIPTION),
            ScriptedTool("number", _accept_number, "Accept an integer"),
        ) as peer,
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
    marker: Final = f"{BLOCKED_INPUT if blocked else 'allow-input'}-{mode}-{entry}"
    arguments: Final = {"text": marker}
    caller: Final = rig.caller(entry, mode)

    outcome: Final = caller.call(f"{rig.alias}-echo", arguments, server_id=rig.server_id)

    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    requests: Final = [payload for payload in recorded if marker in payload["content"]]
    assert len(requests) == 1, (outcome.raw, recorded)
    payload: Final = requests[0]
    assert payload["policyId"] == POLICY_ID, payload
    assert payload["direction"] == ("OUT" if mode == "post_mcp_call" else "IN"), payload
    upstream_calls: Final = tuple(
        call for call in tool_calls(rig.peer.drain()) if call["body"]["params"]["arguments"] == arguments
    )
    if blocked:
        assert outcome.error is not None and "Content blocked by Zscaler AI Guard" in outcome.raw, outcome.raw
        assert outcome.text != marker, outcome.raw
        if mode == "pre_mcp_call":
            assert upstream_calls == (), upstream_calls
        elif mode == "post_mcp_call":
            assert len(upstream_calls) == 1, upstream_calls
    else:
        assert outcome.ok and outcome.text == marker, outcome.raw
        assert len(upstream_calls) == 1, upstream_calls


@pytest.mark.parametrize("mode", ("pre_mcp_call", "during_mcp_call"))
def test_zscaler_blocks_numeric_only_mcp_arguments(rig: Rig, mode: str) -> None:
    caller: Final = rig.caller("mcp", mode)

    outcome: Final = caller.call(f"{rig.alias}-number", {"number": BLOCKED_NUMBER}, server_id=rig.server_id)
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    scans: Final = [payload for payload in recorded if str(BLOCKED_NUMBER) in payload["content"]]

    assert len(scans) == 1 and scans[0]["direction"] == "IN", (outcome.raw, recorded)
    assert not outcome.ok and "Content blocked by Zscaler AI Guard" in outcome.raw, outcome.raw


def test_zscaler_does_not_scan_a_tool_call_when_the_key_does_not_select_it(rig: Rig) -> None:
    caller: Final = rig.caller("rest", None)

    arguments: Final = {"text": f"{BLOCKED_INPUT}-unselected"}
    outcome: Final = caller.call(f"{rig.alias}-echo", arguments, server_id=rig.server_id)

    assert outcome.ok and outcome.text == arguments["text"], outcome.raw
    assert rig.zscaler.drain() == ()


def test_zscaler_blocks_tool_descriptions_during_tools_list(rig: Rig) -> None:
    caller: Final = rig.caller("mcp", "pre_mcp_call")

    outcome: Final = caller.list_tools()
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    blocked_scans: Final = [payload for payload in recorded if BLOCKED_DESCRIPTION in payload["content"]]

    assert outcome.ok and f"{rig.alias}-echo" in outcome.tools, (outcome.raw, recorded)
    assert f"{rig.alias}-hidden" not in outcome.tools, (outcome.raw, recorded)
    assert len(blocked_scans) == 1 and blocked_scans[0]["direction"] == "IN", recorded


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

    marker: Final = f"team-policy-{mode}"
    outcome: Final = caller.call(f"{rig.alias}-echo", {"text": marker}, server_id=rig.server_id)
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]

    assert outcome.ok, outcome.raw
    direction: Final = "OUT" if mode == "post_mcp_call" else "IN"
    calls: Final = [
        payload for payload in recorded if payload["direction"] == direction and marker in payload["content"]
    ]
    assert len(calls) == 1 and calls[0]["policyId"] == TEAM_POLICY_ID, recorded


@pytest.mark.parametrize("mode", MODES)
def test_zscaler_withholds_mcp_result_on_vendor_policy_error(rig: Rig, mode: str) -> None:
    marker: Final = f"{MISSING_POLICY_INPUT}-{mode}"
    arguments: Final = {"text": marker}
    caller: Final = rig.caller("mcp", mode)

    outcome: Final = caller.call(f"{rig.alias}-echo", arguments, server_id=rig.server_id)
    recorded: Final = [json.loads(request.body) for request in rig.zscaler.drain()]
    upstream: Final = tuple(
        call for call in tool_calls(rig.peer.drain()) if call["body"]["params"]["arguments"] == arguments
    )

    assert outcome.status == 200 and not outcome.ok, outcome.raw
    assert "Policy not found" in outcome.raw and outcome.text != marker, outcome.raw
    requests: Final = [payload for payload in recorded if marker in payload["content"]]
    assert len(requests) == 1, recorded
    assert requests[0]["direction"] == ("OUT" if mode == "post_mcp_call" else "IN"), recorded
    if mode == "post_mcp_call":
        assert len(upstream) == 1, upstream
    elif mode == "pre_mcp_call":
        assert upstream == (), upstream
