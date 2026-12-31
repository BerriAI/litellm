from collections.abc import Callable, Mapping, Sequence
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.container_endpoints.ownership import (
    assert_user_can_access_container,
    record_container_owners_from_responses_response,
    refuse_code_interpreter_containers_the_key_may_not_use,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router import Router
from tests.unit.proxy.container_owner_store import ContainerOwners

OWNER: Final = UserAPIKeyAuth(api_key="key-a", user_id="user-a")
OTHER: Final = UserAPIKeyAuth(api_key="key-b", user_id="user-b")
ADMIN: Final = UserAPIKeyAuth(api_key="key-admin", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
CONTAINER: Final = "cntr_owned_by_a"


def _refused(container_id: str = CONTAINER) -> tuple[int, str]:
    return (
        403,
        f"This key cannot use container '{container_id}'. Only its owner (the user, or the team when the container "
        "is shared, that created it through this proxy) or a proxy admin can use it.",
    )


def _code_interpreter(container: object) -> dict[str, object]:
    return {"type": "code_interpreter", "container": container}


def _carrying(tool: Mapping[str, object], slot: str) -> dict[str, object]:
    if slot == "tools":
        return {"input": "run it", "tools": [tool]}
    return {"input": [{"type": "configuration_update", "tools": {slot: [{"definition": tool}]}}]}


def _naming(container: object, placement: str = "tools", model: str | None = "gpt-4o") -> dict[str, object]:
    carrier, _, slot = placement.rpartition(".")
    turn: Final = _carrying(_code_interpreter(container), slot)
    carried: Final = {"input": "run it", "extra_body": turn} if carrier == "extra_body" else turn
    return carried if model is None else {**carried, "model": model}


def _router(*upstream_models: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "container-model",
                "litellm_params": {
                    "model": upstream_model,
                    "api_key": "provider-key",
                    "api_base": "https://provider.example",
                    "api_version": "2025-04-01-preview",
                },
            }
            for upstream_model in upstream_models
        ],
    )


async def _refusal(
    data: Mapping[str, object],
    caller: UserAPIKeyAuth,
    llm_router: Router | None = None,
    top_level_tools_sandboxed: bool = False,
) -> tuple[int, object] | None:
    try:
        await refuse_code_interpreter_containers_the_key_may_not_use(
            data, caller, llm_router, top_level_tools_sandboxed
        )
    except HTTPException as refusal:
        return refusal.status_code, refusal.detail
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placement", ["tools", "add", "replace", "extra_body.tools", "extra_body.add", "extra_body.replace"]
)
async def test_only_the_owner_may_name_a_container_wherever_the_turn_names_it(
    container_owners: ContainerOwners, placement: str
) -> None:
    await container_owners.record(CONTAINER, OWNER)

    assert await _refusal(_naming(CONTAINER, placement), OTHER) == _refused()
    assert await _refusal(_naming(CONTAINER, placement), OWNER) is None


@pytest.mark.asyncio
async def test_one_foreign_container_refuses_a_turn_that_also_names_an_owned_one(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    await container_owners.record("cntr_owned_by_b", OTHER)
    turn: Final = {
        "model": "gpt-4o",
        "tools": [_code_interpreter("cntr_owned_by_b"), _code_interpreter(CONTAINER)],
    }

    assert await _refusal(turn, OTHER) == _refused()
    assert await _refusal({**turn, "tools": [_code_interpreter("cntr_owned_by_b")]}, OTHER) is None


@pytest.mark.asyncio
async def test_a_container_the_proxy_never_recorded_is_refused_for_a_key_and_open_to_an_admin(
    container_owners: ContainerOwners,
) -> None:
    assert await _refusal(_naming("cntr_untracked"), OWNER) == _refused("cntr_untracked")
    assert await _refusal(_naming("cntr_untracked"), ADMIN) is None
    assert container_owners.table.lookups == ["container:openai:cntr_untracked"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "container",
    [{"type": "auto"}, {"type": "auto", "file_ids": ["file-1"]}, 7, None],
    ids=["auto", "auto-with-files", "number", "none"],
)
async def test_a_turn_that_names_no_existing_container_is_admitted_without_a_lookup(
    container_owners: ContainerOwners, container: object
) -> None:
    assert await _refusal(_naming(container), OTHER) is None
    assert await _refusal({"model": "gpt-4o", "tools": [{"type": "function", "container": CONTAINER}]}, OTHER) is None
    assert container_owners.table.lookups == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_models", "recorded_under", "admitted"),
    [
        (("azure/gpt-5",), "azure", True),
        (("openai/gpt-5",), "azure", False),
        (("openai/gpt-5", "azure/gpt-5"), "azure", True),
        (("gpt-5",), "openai", True),
        (("gpt-5",), "azure", False),
    ],
    ids=[
        "azure-deployment",
        "only-openai-deployment",
        "openai-and-azure-deployments",
        "undeclared-provider-is-openai",
        "undeclared-provider-is-not-azure",
    ],
)
async def test_a_raw_container_id_is_checked_under_the_providers_the_model_routes_to(
    container_owners: ContainerOwners, upstream_models: Sequence[str], recorded_under: str, admitted: bool
) -> None:
    await container_owners.record(CONTAINER, OWNER, recorded_under)

    assert await _refusal(_naming(CONTAINER, model="container-model"), OWNER, _router(*upstream_models)) == (
        None if admitted else _refused()
    )
    assert await _refusal(_naming(CONTAINER, model="container-model"), OTHER, _router(*upstream_models)) == _refused()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "recorded_under", "admitted"),
    [
        ("azure/gpt-5", "azure", True),
        ("gpt-5", "azure", False),
        (None, "openai", True),
        ("unrouted-model", "openai", True),
        ("hosted_vllm/qwen-3", "openai", True),
        ("hosted_vllm/qwen-3", "azure", False),
    ],
    ids=[
        "declared-azure",
        "undeclared-is-not-azure",
        "no-model-is-openai",
        "unrouted-model-is-openai",
        "declared-hosted-vllm-still-checks-openai",
        "declared-hosted-vllm-is-not-azure",
    ],
)
async def test_a_model_the_router_cannot_route_is_checked_under_the_provider_it_declares(
    container_owners: ContainerOwners, model: str | None, recorded_under: str, admitted: bool
) -> None:
    await container_owners.record(CONTAINER, OWNER, recorded_under)
    llm_router: Final = _router("azure/gpt-5") if model == "unrouted-model" else None

    assert await _refusal(_naming(CONTAINER, model=model), OWNER, llm_router) == (None if admitted else _refused())


@pytest.mark.asyncio
async def test_a_litellm_encoded_container_id_is_checked_as_the_container_it_wraps(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record("cntr_native", OWNER, "azure")
    encoded: Final = ResponsesAPIRequestUtils.build_container_id("azure", "deployment-1", "cntr_native")

    assert await _refusal(_naming(encoded), OWNER) is None
    assert await _refusal(_naming(encoded), OTHER) == _refused(encoded)


@pytest.mark.asyncio
async def test_a_container_made_through_the_container_routes_stays_usable_on_another_openai_compatible_provider(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    vllm_router: Final = _router("hosted_vllm/qwen-3")

    assert await _refusal(_naming(CONTAINER, model="container-model"), OWNER, vllm_router) is None
    assert await _refusal(_naming(CONTAINER, model="container-model"), OTHER, vllm_router) == _refused()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "recorder"),
    [
        (OWNER, ADMIN),
        (
            UserAPIKeyAuth(api_key="key-team", team_id="team-1"),
            UserAPIKeyAuth(api_key="key-teammate", user_id="teammate", team_id="team-1"),
        ),
    ],
    ids=["admin-recorded-it", "teammate-recorded-it"],
)
async def test_the_owner_keeps_its_container_after_another_permitted_caller_records_a_response_naming_it(
    container_owners: ContainerOwners, owner: UserAPIKeyAuth, recorder: UserAPIKeyAuth
) -> None:
    await container_owners.record(CONTAINER, owner)
    await record_container_owners_from_responses_response(
        response={"output": [{"type": "code_interpreter_call", "container_id": CONTAINER}]},
        user_api_key_dict=recorder,
    )

    assert await _refusal(_naming(CONTAINER), owner) is None
    assert await assert_user_can_access_container(CONTAINER, owner, "openai") == (CONTAINER, "openai")
    assert await _refusal(_naming(CONTAINER), OTHER) == _refused()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-5", "container-model"])
async def test_sandboxed_top_level_tools_skip_only_the_top_level_containers(
    container_owners: ContainerOwners, model: str
) -> None:
    llm_router: Final = _router("openai/gpt-5")

    assert await _refusal(_naming("cntr_sandbox", model=model), OTHER, llm_router, True) is None
    assert await _refusal(_naming("cntr_sandbox", model=model), OTHER, llm_router, False) == _refused("cntr_sandbox")
    for placement in ("add", "extra_body.tools", "extra_body.add"):
        assert await _refusal(_naming("cntr_sandbox", placement, model), OTHER, llm_router, True) == _refused(
            "cntr_sandbox"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_shape",
    [
        {"fallbacks": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)], "tool_choice": "required"}]},
        {"fallbacks": [{"model": "gpt-4o", "extra_body": {"tools": [_code_interpreter(CONTAINER)]}}]},
        {"fallbacks": [{"model": "gpt-4o", **_naming(CONTAINER, "add", model=None)}]},
        {"fallbacks": [{"model": "gpt-4o", "extra_body": _naming(CONTAINER, "replace", model=None)}]},
        {"context_window_fallbacks": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)]}]},
        {"content_policy_fallbacks": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)]}]},
        {"fallbacks": [{"gpt-4o": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)]}]}]},
        {"router_settings_override": {"fallbacks": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)]}]}},
    ],
    ids=[
        "fallback-tools",
        "fallback-extra-body-tools",
        "fallback-configuration-update",
        "fallback-extra-body-configuration-update",
        "context-window-fallback",
        "content-policy-fallback",
        "keyed-fallback",
        "router-settings-override-fallback",
    ],
)
async def test_a_container_named_in_a_request_fallback_is_checked_like_the_request_itself(
    container_owners: ContainerOwners, request_shape: Mapping[str, object]
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    turn: Final = {"model": "gpt-4o", "input": "run it", **request_shape}

    assert await _refusal(turn, OTHER) == _refused()
    assert await _refusal(turn, OWNER) is None


@pytest.mark.asyncio
async def test_a_sandbox_replaces_a_fallbacks_top_level_tools_but_not_its_extra_body_tools(
    container_owners: ContainerOwners,
) -> None:
    sandboxed: Final = {
        "model": "gpt-4o",
        "fallbacks": [{"model": "gpt-4o", "tools": [_code_interpreter(CONTAINER)]}],
    }
    unsandboxed: Final = {
        "model": "gpt-4o",
        "fallbacks": [{"model": "gpt-4o", "extra_body": {"tools": [_code_interpreter(CONTAINER)]}}],
    }

    assert await _refusal(sandboxed, OTHER, None, True) is None
    assert await _refusal(sandboxed, OTHER, None, False) == _refused()
    assert await _refusal(unsandboxed, OTHER, None, True) == _refused()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallbacks", "admitted"),
    [
        ([], False),
        (["azure-model"], True),
        ([{"model": "azure-model", "temperature": 1}], True),
        ([{"model": "azure/gpt-5"}], True),
        ([{"openai-model": ["azure-model"]}], True),
    ],
    ids=["no-fallback", "named-fallback", "dict-fallback", "declared-fallback", "keyed-fallback"],
)
async def test_a_container_is_checked_under_the_providers_of_every_fallback_model(
    container_owners: ContainerOwners, fallbacks: Sequence[object], admitted: bool
) -> None:
    await container_owners.record(CONTAINER, OWNER, "azure")
    llm_router: Final = Router(
        model_list=[
            {"model_name": "openai-model", "litellm_params": {"model": "openai/gpt-5", "api_key": "provider-key"}},
            {
                "model_name": "azure-model",
                "litellm_params": {
                    "model": "azure/gpt-5",
                    "api_key": "provider-key",
                    "api_base": "https://provider.example",
                    "api_version": "2025-04-01-preview",
                },
            },
        ]
    )
    turn: Final = {**_naming(CONTAINER, model="openai-model"), "fallbacks": list(fallbacks)}

    assert await _refusal(turn, OWNER, llm_router) == (None if admitted else _refused())
    assert await _refusal(turn, OTHER, llm_router) == _refused()


def _replaying(container_id: str) -> dict[str, object]:
    return {
        "input": [
            {
                "type": "code_interpreter_call",
                "id": "ci_replayed",
                "container_id": container_id,
                "code": "print(1)",
                "status": "completed",
                "outputs": [],
            },
            {"role": "user", "content": "write a file"},
        ],
        "tools": [_code_interpreter({"type": "auto"})],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [False, True], ids=["no-sandbox", "sandbox-for-every-provider"])
@pytest.mark.parametrize(
    "carry",
    [
        lambda replay: replay,
        lambda replay: {"input": "run it", "extra_body": replay},
        lambda replay: {"input": "run it", "fallbacks": [{"model": "gpt-4o", **replay}]},
        lambda replay: {"input": "run it", "fallbacks": [{"model": "gpt-4o", "extra_body": replay}]},
    ],
    ids=["input", "extra-body-input", "fallback-input", "fallback-extra-body-input"],
)
async def test_a_replayed_code_interpreter_call_names_the_container_it_ran_in(
    container_owners: ContainerOwners, carry: Callable[[dict[str, object]], dict[str, object]], sandboxed: bool
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    turn: Final = {"model": "gpt-4o", **carry(_replaying(CONTAINER))}

    assert await _refusal(turn, OTHER, None, sandboxed) == _refused()
    assert await _refusal(turn, OWNER, None, sandboxed) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wildcard_group", "wildcard_params", "model"),
    [
        ("*", {"model": "azure/*"}, "gpt-5"),
        ("corp/*", {"model": "azure/*"}, "corp/gpt-5"),
        ("corp/*", {"model": "*", "custom_llm_provider": "azure"}, "corp/gpt-5"),
    ],
    ids=["catch-all-to-azure", "prefix-to-azure", "prefix-to-a-declared-azure-provider"],
)
async def test_a_container_is_checked_under_the_provider_a_wildcard_route_sends_the_model_to(
    container_owners: ContainerOwners, wildcard_group: str, wildcard_params: Mapping[str, str], model: str
) -> None:
    await container_owners.record(CONTAINER, OWNER, "azure")
    llm_router: Final = Router(
        model_list=[
            {
                "model_name": wildcard_group,
                "litellm_params": {
                    **wildcard_params,
                    "api_key": "provider-key",
                    "api_base": "https://provider.example",
                    "api_version": "2025-04-01-preview",
                },
            }
        ]
    )

    assert await _refusal(_naming(CONTAINER, model=model), OWNER, llm_router) is None
    assert await _refusal(_naming(CONTAINER, model=model), OTHER, llm_router) == _refused()


@pytest.mark.asyncio
async def test_a_refusal_reads_the_same_for_a_foreign_and_an_untracked_container(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record(CONTAINER, OWNER)

    foreign: Final = await _refusal(_naming(CONTAINER), OTHER)
    untracked: Final = await _refusal(_naming("cntr_untracked"), OTHER)

    assert foreign == _refused(CONTAINER)
    assert untracked == _refused("cntr_untracked")


def _shell_naming(container_id: str) -> dict[str, object]:
    return {"type": "shell", "environment": {"type": "container_reference", "container_id": container_id}}


def _replayed_shell_call(container_id: str) -> dict[str, object]:
    return {
        "type": "shell_call",
        "id": "sh_replayed",
        "call_id": "call_replayed",
        "action": {"commands": ["ls /mnt/data"]},
        "environment": {"type": "container_reference", "container_id": container_id},
        "status": "completed",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [False, True], ids=["no-sandbox", "sandbox-for-every-provider"])
@pytest.mark.parametrize(
    "request_shape",
    [
        {"tools": [_shell_naming(CONTAINER)]},
        {"extra_body": {"tools": [_shell_naming(CONTAINER)]}},
        {"input": [{"type": "configuration_update", "tools": {"add": [{"definition": _shell_naming(CONTAINER)}]}}]},
        {"fallbacks": [{"model": "gpt-4o", "tools": [_shell_naming(CONTAINER)]}]},
        {"input": [_replayed_shell_call(CONTAINER), {"role": "user", "content": "write a file"}]},
        {"extra_body": {"input": [_replayed_shell_call(CONTAINER)]}},
    ],
    ids=[
        "shell-tool",
        "extra-body-shell-tool",
        "configuration-update-shell-tool",
        "fallback-shell-tool",
        "replayed-shell-call",
        "extra-body-replayed-shell-call",
    ],
)
async def test_a_shell_tool_or_call_naming_a_container_is_checked_like_code_interpreter(
    container_owners: ContainerOwners, request_shape: Mapping[str, object], sandboxed: bool
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    turn: Final = {"model": "gpt-4o", "input": "run it", **request_shape}

    assert await _refusal(turn, OTHER, None, sandboxed) == _refused()
    assert await _refusal(turn, OWNER, None, sandboxed) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environment",
    [{"type": "container_auto"}, {"type": "local"}, None, {"type": "container_reference"}],
    ids=["auto", "local", "none", "reference-without-an-id"],
)
async def test_a_shell_tool_that_names_no_existing_container_is_admitted_without_a_lookup(
    container_owners: ContainerOwners, environment: object
) -> None:
    assert await _refusal({"model": "gpt-4o", "tools": [{"type": "shell", "environment": environment}]}, OTHER) is None
    assert container_owners.table.lookups == []


@pytest.mark.asyncio
async def test_without_a_database_a_key_may_name_any_container_as_it_could_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)

    assert await _refusal(_naming("cntr_untracked"), OTHER) is None
    assert await _refusal({"model": "gpt-4o", "tools": [_shell_naming("cntr_untracked")]}, OTHER) is None


@pytest.mark.asyncio
async def test_the_container_routes_still_admit_only_the_owner_and_an_admin(container_owners: ContainerOwners) -> None:
    await container_owners.record(CONTAINER, OWNER)

    assert await assert_user_can_access_container(CONTAINER, OWNER, "openai") == (CONTAINER, "openai")
    assert await assert_user_can_access_container("cntr_untracked", ADMIN, "openai") == ("cntr_untracked", "openai")
    with pytest.raises(HTTPException) as refused:
        await assert_user_can_access_container(CONTAINER, OTHER, "openai")
    assert refused.value.status_code == 403
