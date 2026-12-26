from typing import Final

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.types.guardrails import GuardrailEventHooks, Mode


def test_custom_guardrail_with_mode_default_list(monkeypatch):
    """Test Mode with default as a list of modes (e.g. default: ["pre_call", "post_call"])"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ],
        event_hook=Mode(
            tags={"test_tag": "logging_only"},
            default=["pre_call", "post_call"],
        ),
        default_on=True,
    )

    # No tag match → default fires for pre_call
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.pre_call,
        )
        is True
    )

    # No tag match → default fires for post_call
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.post_call,
        )
        is True
    )

    # No tag match → logging_only NOT in default list, should not fire
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.logging_only,
        )
        is False
    )

    # Tag matches → only logging_only should fire
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.logging_only,
        )
        is True
    )

    # Tag matches → pre_call should NOT fire (tag says logging_only)
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.pre_call,
        )
        is False
    )

    # Tag matches → post_call should NOT fire (tag says logging_only)
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.post_call,
        )
        is False
    )


def test_custom_guardrail_with_mode_no_default(monkeypatch):
    """Test Mode with no default — guardrail only fires when tag matches"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.logging_only,
        ],
        event_hook=Mode(
            tags={"test_tag": "logging_only"},
        ),
        default_on=True,
    )

    # No tag, no default → nothing fires
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.pre_call,
        )
        is False
    )

    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.logging_only,
        )
        is False
    )

    # Tag matches → only logging_only fires
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.logging_only,
        )
        is True
    )


def test_custom_guardrail_with_mode_tag_value_list(monkeypatch):
    """Test Mode with tag value as a list of modes (e.g. tags: {"tag": ["pre_call", "post_call"]})"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ],
        event_hook=Mode(
            tags={"test_tag": ["pre_call", "post_call"]},
            default="logging_only",
        ),
        default_on=True,
    )

    # Tag matches → pre_call should fire (in tag's list)
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.pre_call,
        )
        is True
    )

    # Tag matches → post_call should fire (in tag's list)
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.post_call,
        )
        is True
    )

    # Tag matches, its list has no logging_only, so the default still fires for logging_only
    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.logging_only,
        )
        is True
    )

    # No tag match → default fires for logging_only
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.logging_only,
        )
        is True
    )

    # No tag match → pre_call should NOT fire (not in default)
    assert (
        cg.should_run_guardrail(
            data={"messages": [{"role": "user", "content": "test"}]},
            event_type=GuardrailEventHooks.pre_call,
        )
        is False
    )


def test_custom_guardrail_with_mode(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.premium_user", True
    )  # Set premium_user to True
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.logging_only,
        ],
        event_hook=Mode(
            tags={"test_tag": "pre_call"},
            default="logging_only",
        ),
        default_on=True,
    )

    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test_message"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.pre_call,
        )
        is True
    )

    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test_message"}],
            },
            event_type=GuardrailEventHooks.pre_call,
        )
        is False
    )

    assert (
        cg.should_run_guardrail(
            data={
                "messages": [{"role": "user", "content": "test_message"}],
                "litellm_metadata": {"tags": ["test_tag"]},
            },
            event_type=GuardrailEventHooks.logging_only,
        )
        is True
    )


@pytest.mark.parametrize("caller_tags,runs_pre_call", [((), True), (("test_tag",), False)])
def test_custom_guardrail_mode_ignores_baggage_mapped_tags_the_caller_did_not_send(
    monkeypatch, caller_tags, runs_pre_call
):
    from types import SimpleNamespace
    from typing import cast

    from fastapi import Request

    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
        event_hook=Mode(tags={"test_tag": "logging_only"}, default="pre_call"),
        default_on=True,
    )
    request = cast(Request, SimpleNamespace(state=SimpleNamespace(litellm_baggage_mapped_tags=("test_tag",))))
    data = {"messages": [{"role": "user", "content": "test"}], "metadata": {"tags": []}}
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, data)
    data["metadata"]["caller_tags"] = caller_tags
    assert cg.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call) is runs_pre_call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_tags,deployment_tags,runs_post_call",
    [
        (["policy:sensitive"], ["usecase:dev"], True),
        ([], ["policy:sensitive", "usecase:dev"], True),
        (["policy:sensitive", "usecase:dev"], [], True),
        ([], ["usecase:dev"], False),
        ([], [], True),
    ],
)
async def test_baggage_never_changes_the_guardrail_mode_key_team_and_deployment_tags_select(
    monkeypatch, team_tags, deployment_tags, runs_post_call
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import litellm
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.post_call, GuardrailEventHooks.logging_only],
        event_hook=Mode(tags={"policy:sensitive": "post_call", "usecase:dev": "logging_only"}, default="post_call"),
        default_on=True,
    )
    router = litellm.Router(
        model_list=[{"model_name": "gpt-4", "litellm_params": {"model": "gpt-4o", "tags": deployment_tags}}]
    )

    async def runs_post_call_guardrail(baggage_tags: tuple[str, ...]) -> bool:
        request = MagicMock()
        request.url.path = "/chat/completions"
        request.method = "POST"
        request.query_params = {}
        request.headers = {"Content-Type": "application/json"}
        request.client.host = "127.0.0.1"
        request.state = SimpleNamespace(litellm_baggage_mapped_tags=baggage_tags)
        data = await add_litellm_data_to_request(
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "test"}]},
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", team_metadata={"tags": team_tags}),
            proxy_config=MagicMock(),
            general_settings={},
        )
        await router.acompletion(**data, mock_response="hi")
        return cg.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call)

    assert await runs_post_call_guardrail(()) is runs_post_call
    assert await runs_post_call_guardrail(("usecase:dev",)) is runs_post_call


@pytest.mark.parametrize(("tag", "runs"), [("prod", True), ("dev", False)])
def test_server_listed_tag_mode_guardrail_follows_the_request_tags(
    monkeypatch: pytest.MonkeyPatch, tag: str, runs: bool
) -> None:
    from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.post_mcp_call],
        event_hook=Mode(tags={"prod": "pre_mcp_call"}, default="post_mcp_call"),
    )
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: ["test_guardrail"], "metadata": {"tags": [tag]}}

    assert cg.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_mcp_call) is runs
    assert cg.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_mcp_call) is not runs


@pytest.mark.parametrize(("tag", "runs"), [("prod", True), ("dev", False)])
def test_server_listed_panw_tag_mode_follows_the_request_tags_on_mapped_mcp_events(
    monkeypatch: pytest.MonkeyPatch, tag: str, runs: bool
) -> None:
    from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
    from litellm.proxy.guardrails.guardrail_hooks.panw_prisma_airs import PanwPrismaAirsHandler

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    handler: Final = PanwPrismaAirsHandler(
        guardrail_name="panw",
        api_key="test_api_key",
        api_base="https://test.panw.com/api",
        profile_name="test_profile",
        event_hook=Mode(tags={"prod": "pre_call"}, default="post_call"),
    )
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: ["panw"], "metadata": {"tags": [tag]}}

    assert handler.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is runs


def _logging_payload(**litellm_params: object) -> dict[str, object]:
    return {"litellm_params": get_litellm_params(**litellm_params)}


@pytest.mark.parametrize(
    ("mode", "litellm_params", "runs"),
    [
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}), {"metadata": {"tags": ["test_tag"]}}, True, id="tag_in_metadata"
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}),
            {"litellm_metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_in_litellm_metadata",
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}),
            {"metadata": {"user_id": "caller"}, "litellm_metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_in_litellm_metadata_beside_caller_metadata",
        ),
        pytest.param(
            Mode(tags={"User-Agent: test-agent": "logging_only"}),
            {"proxy_server_request": {"headers": {"user-agent": "test-agent/1.0"}}},
            True,
            id="user_agent_tag",
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}), {"metadata": {"tags": ["other_tag"]}}, False, id="other_tag"
        ),
        pytest.param(Mode(tags={"test_tag": "logging_only"}), {}, False, id="untagged_without_default"),
        pytest.param(Mode(tags={"test_tag": "pre_call"}, default="logging_only"), {}, True, id="untagged_with_default"),
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}, default="logging_only"),
            {"metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_mapped_to_pre_call_keeps_the_default",
        ),
        pytest.param(
            Mode(tags={"test_tag": ["pre_call", "post_call"]}, default=["logging_only"]),
            {"metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_mapped_to_a_list_without_logging_only_keeps_the_default",
        ),
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}),
            {"metadata": {"tags": ["test_tag"]}},
            False,
            id="tag_mapped_to_pre_call_without_default",
        ),
        pytest.param(
            Mode(tags={"test_tag": ["pre_call", "logging_only"]}, default="logging_only"),
            {"metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_mapped_to_a_list_holding_logging_only",
        ),
        pytest.param(
            Mode(tags={"test_tag": ["pre_call", "logging_only"]}, default="pre_call"),
            {"metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_mapped_to_a_list_holding_logging_only_beside_a_pre_call_default",
        ),
        pytest.param(
            Mode(tags={"test_tag": ["pre_call", "logging_only"]}),
            {"metadata": {"tags": ["test_tag"]}},
            True,
            id="tag_mapped_to_a_list_holding_logging_only_without_default",
        ),
    ],
)
def test_logging_only_tag_mode_follows_the_tags_of_the_logged_request(
    monkeypatch: pytest.MonkeyPatch, mode: Mode, litellm_params: dict[str, object], runs: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ],
        event_hook=mode,
        default_on=True,
    )
    logged: Final = _logging_payload(**litellm_params)

    assert cg.should_run_guardrail(data=logged, event_type=GuardrailEventHooks.logging_only) is runs


@pytest.mark.parametrize(
    ("mode", "tags", "runs"),
    [
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}, default="logging_only"), [["x"]], True, id="list_tag_keeps_the_default"
        ),
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}, default="logging_only"),
            [{"a": 1}],
            True,
            id="dict_tag_keeps_the_default",
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}), [["test_tag"]], False, id="list_holding_a_mode_tag_selects_no_mode"
        ),
        pytest.param(
            Mode(tags={"1": "logging_only", "True": "logging_only", "None": "logging_only"}),
            [1, True, None],
            False,
            id="number_bool_and_null_tags_select_no_mode",
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}),
            [["x"], "test_tag"],
            True,
            id="string_tag_after_a_list_tag_selects_its_mode",
        ),
        pytest.param(
            Mode(tags={"test_tag": "logging_only"}),
            ["test_tag", {"a": 1}],
            True,
            id="string_tag_before_a_dict_tag_selects_its_mode",
        ),
    ],
)
def test_logging_only_tag_mode_never_matches_a_logged_tag_that_is_not_a_string(
    monkeypatch: pytest.MonkeyPatch, mode: Mode, tags: list[object], runs: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
        event_hook=mode,
        default_on=True,
    )
    logged: Final = _logging_payload(metadata={"tags": tags})

    assert cg.should_run_guardrail(data=logged, event_type=GuardrailEventHooks.logging_only) is runs


@pytest.mark.parametrize("sent_tags", [[], [["x"]]], ids=["no_other_tag", "beside_a_tag_that_is_not_a_string"])
@pytest.mark.parametrize(
    ("stamped_slot", "beside"),
    [
        pytest.param("metadata", {}, id="stamped_metadata"),
        pytest.param("litellm_metadata", {}, id="stamped_litellm_metadata"),
        pytest.param(
            "metadata",
            {"litellm_metadata": {"user_api_key_team_id": "team"}},
            id="stamped_metadata_beside_unstamped_litellm_metadata",
        ),
        pytest.param(
            "litellm_metadata",
            {"metadata": {"user_id": "caller"}},
            id="stamped_litellm_metadata_beside_caller_metadata",
        ),
    ],
)
@pytest.mark.parametrize(
    ("mode", "caller_tags", "runs_logging_only"),
    [
        pytest.param(Mode(tags={"test_tag": "logging_only"}), (), False, id="baggage_only_selects_no_mode"),
        pytest.param(Mode(tags={"test_tag": "logging_only"}), ("test_tag",), True, id="caller_sent_selects_the_mode"),
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}, default="logging_only"), (), True, id="baggage_only_keeps_the_default"
        ),
        pytest.param(
            Mode(tags={"test_tag": "pre_call"}, default="logging_only"),
            ("test_tag",),
            True,
            id="caller_sent_keeps_the_default",
        ),
    ],
)
def test_logging_only_tag_mode_ignores_logged_baggage_mapped_tags_the_caller_did_not_send(
    monkeypatch: pytest.MonkeyPatch,
    sent_tags: list[object],
    stamped_slot: str,
    beside: dict[str, object],
    mode: Mode,
    caller_tags: tuple[str, ...],
    runs_logging_only: bool,
) -> None:
    from types import SimpleNamespace
    from typing import cast

    from fastapi import Request

    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
        event_hook=mode,
        default_on=True,
    )
    request: Final = cast(Request, SimpleNamespace(state=SimpleNamespace(litellm_baggage_mapped_tags=("test_tag",))))
    data: Final = {
        "messages": [{"role": "user", "content": "test"}],
        stamped_slot: {"tags": [*sent_tags], "caller_tags": caller_tags},
    }
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, data)
    logged: Final = _logging_payload(**{**beside, stamped_slot: data[stamped_slot]})

    assert cg.should_run_guardrail(data=logged, event_type=GuardrailEventHooks.logging_only) is runs_logging_only


@pytest.mark.parametrize(("tags", "runs"), [(["test_tag"], True), ([], False)], ids=["tagged", "untagged"])
def test_logging_only_tag_mode_follows_the_logged_tags_when_default_on_is_false(
    monkeypatch: pytest.MonkeyPatch, tags: list[str], runs: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.logging_only],
        event_hook=Mode(tags={"test_tag": "logging_only"}),
        default_on=False,
    )
    logged: Final = _logging_payload(metadata={"tags": tags})

    assert cg.should_run_guardrail(data=logged, event_type=GuardrailEventHooks.logging_only) is runs


def test_request_path_tag_mode_reads_the_request_tags_when_the_request_carries_litellm_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cg: Final = CustomGuardrail(
        guardrail_name="test_guardrail",
        supported_event_hooks=[GuardrailEventHooks.pre_call],
        event_hook=Mode(tags={"test_tag": "pre_call"}),
        default_on=True,
    )
    data: Final = {"metadata": {"tags": ["test_tag"]}, **_logging_payload()}

    assert cg.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call) is True
