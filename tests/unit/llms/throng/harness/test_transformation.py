"""Throng harness transforms. No subprocess or live endpoint."""

from pathlib import Path

import pytest

from litellm import Harness, agent_capabilities, sandbox
from litellm.harness.context import SessionContext
from litellm.harness.endpoint import ModelEndpoint
from litellm.harness.errors import CapabilityUnsupported
from litellm.harness.sandbox.local import filtered_environ
from litellm.harness.types import Text
from litellm.llms.base_llm.harness.transformation import HarnessTurnError
from litellm.llms.throng.harness.transformation import ThrongHarnessConfig
from litellm.utils import ProviderConfigManager


@pytest.fixture
def ctx(tmp_path: Path) -> SessionContext:
    endpoint = ModelEndpoint(Harness.THRONG, "openai/demo", None)
    endpoint.port = 8123
    return SessionContext(
        harness=Harness.THRONG,
        sandbox=sandbox.local(str(tmp_path)),
        model="openai/demo",
        endpoint=endpoint,
        permissions="read-only",
        session_id="test",
    )


def test_registered_for_planning_only(ctx: SessionContext):
    config = ProviderConfigManager.get_provider_harness_config(Harness.THRONG)
    assert isinstance(config, ThrongHarnessConfig)
    assert agent_capabilities(Harness.THRONG).permission_modes == {"read-only"}
    ctx.max_turns = 1
    with pytest.raises(CapabilityUnsupported, match="max_turns"):
        config.validate_environment(ctx)


def test_routing_and_stdin(ctx: SessionContext):
    config = ThrongHarnessConfig()
    setup = config.transform_session_setup(ctx, "/private")
    assert ctx.endpoint is not None
    assert setup.env["THRONG_SESSION_KEY"] == ctx.endpoint.token
    assert setup.env["THRONG_CONFIG"] == "/private/config.toml"
    assert b"http://127.0.0.1:8123/v1" in setup.files["config.toml"]
    assert ctx.endpoint.token.encode() not in setup.files["config.toml"]
    prompt = "--yes\n$(echo unsafe)"
    request = config.transform_turn_request(ctx, setup, "/private", prompt, None)
    assert request.stdin == prompt
    assert prompt not in " ".join(request.argv)
    assert ctx.endpoint.token not in " ".join(request.argv)
    assert request.argv[-2:] == ("-p", "-")
    assert request.argv[request.argv.index("--mode") + 1] == "plan"
    assert "--resume" not in request.argv
    followup = config.transform_turn_request(ctx, setup, "/private", prompt, "session-1")
    assert followup.argv[followup.argv.index("--resume") + 1] == "session-1"


def test_preserves_host_home_for_secret_file_protection(ctx: SessionContext):
    config = ThrongHarnessConfig()
    setup = config.transform_session_setup(ctx, "/private")
    request = config.transform_turn_request(ctx, setup, "/private", "Plan", None)
    host_home = {
        "HOME": "/host/home",
        "XDG_CONFIG_HOME": "/host/config",
        "XDG_DATA_HOME": "/host/share",
    }
    child_env = filtered_environ(
        {**host_home, "THRONG_CONFIG": "/host/throng.toml", "THRONG_HOME": "/host/throng"},
        request.env,
    )

    assert {key: child_env[key] for key in host_home} == host_home
    assert child_env["THRONG_CONFIG"] == "/private/config.toml"
    assert child_env["THRONG_HOME"] == "/private/data"


def test_only_completed_result_is_emitted(ctx: SessionContext):
    config = ThrongHarnessConfig()
    state = config.create_stream_state()
    assert not config.transform_stream_line({"type": "session.turn", "text": "private"}, state)
    result = {"type": "result", "exit_code": 0, "session": "one", "outcome": {"text": "plan", "stopped": None}}
    assert config.transform_stream_line(result, state) == [Text(delta="plan")]
    assert config.get_native_session_id(state) == "one"
    assert config.transform_turn_response(ctx, state, 0, ()).final_text == "plan"
    with pytest.raises(HarnessTurnError, match="config.toml"):
        config.transform_turn_response(ctx, state, 78, ())


@pytest.mark.parametrize("outcome", [None, {}, {"text": " "}, {"text": "partial", "stopped": "budget"}])
def test_incomplete_results_are_errors(ctx: SessionContext, outcome: object):
    config = ThrongHarnessConfig()
    state = config.create_stream_state()
    assert not config.transform_stream_line(
        {"type": "result", "exit_code": 0, "session": "one", "outcome": outcome}, state
    )
    with pytest.raises(HarnessTurnError, match="complete plan"):
        config.transform_turn_response(ctx, state, 0, ("private",))
