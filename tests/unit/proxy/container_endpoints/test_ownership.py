from collections.abc import Mapping, Sequence
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.container_endpoints.ownership import (
    CodeInterpreterSandbox,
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
FORBIDDEN: Final = (403, "Forbidden")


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
    sandbox: CodeInterpreterSandbox | None = None,
) -> tuple[int, object] | None:
    try:
        await refuse_code_interpreter_containers_the_key_may_not_use(data, caller, llm_router, sandbox)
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

    assert await _refusal(_naming(CONTAINER, placement), OTHER) == FORBIDDEN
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

    assert await _refusal(turn, OTHER) == FORBIDDEN
    assert await _refusal({**turn, "tools": [_code_interpreter("cntr_owned_by_b")]}, OTHER) is None


@pytest.mark.asyncio
async def test_a_container_the_proxy_never_recorded_is_refused_for_a_key_and_open_to_an_admin(
    container_owners: ContainerOwners,
) -> None:
    assert await _refusal(_naming("cntr_untracked"), OWNER) == FORBIDDEN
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
        None if admitted else FORBIDDEN
    )
    assert await _refusal(_naming(CONTAINER, model="container-model"), OTHER, _router(*upstream_models)) == FORBIDDEN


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

    assert await _refusal(_naming(CONTAINER, model=model), OWNER, llm_router) == (None if admitted else FORBIDDEN)


@pytest.mark.asyncio
async def test_a_litellm_encoded_container_id_is_checked_as_the_container_it_wraps(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record("cntr_native", OWNER, "azure")
    encoded: Final = ResponsesAPIRequestUtils.build_container_id("azure", "deployment-1", "cntr_native")

    assert await _refusal(_naming(encoded), OWNER) is None
    assert await _refusal(_naming(encoded), OTHER) == FORBIDDEN


@pytest.mark.asyncio
async def test_a_container_made_through_the_container_routes_stays_usable_on_another_openai_compatible_provider(
    container_owners: ContainerOwners,
) -> None:
    await container_owners.record(CONTAINER, OWNER)
    vllm_router: Final = _router("hosted_vllm/qwen-3")

    assert await _refusal(_naming(CONTAINER, model="container-model"), OWNER, vllm_router) is None
    assert await _refusal(_naming(CONTAINER, model="container-model"), OTHER, vllm_router) == FORBIDDEN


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
    assert await _refusal(_naming(CONTAINER), OTHER) == FORBIDDEN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sandboxed_providers", "upstream_models", "skipped"),
    [
        (None, (), True),
        (None, ("openai/gpt-5",), True),
        (frozenset({"openai"}), ("openai/gpt-5",), True),
        (frozenset({"openai", "azure"}), ("openai/gpt-5", "azure/gpt-5"), True),
        (frozenset({"azure"}), ("openai/gpt-5",), False),
        (frozenset({"openai"}), ("openai/gpt-5", "azure/gpt-5"), False),
        (frozenset({"openai"}), ("gpt-5",), False),
        (frozenset({"openai"}), (), False),
    ],
    ids=[
        "every-provider-without-a-router",
        "every-provider",
        "the-routed-provider",
        "both-routed-providers",
        "another-provider",
        "one-of-two-routed-providers",
        "an-undeclared-provider",
        "nothing-routes",
    ],
)
async def test_a_sandbox_that_replaces_every_routed_top_level_tool_skips_only_those_tools(
    container_owners: ContainerOwners,
    sandboxed_providers: frozenset[str] | None,
    upstream_models: Sequence[str],
    skipped: bool,
) -> None:
    sandbox: Final = CodeInterpreterSandbox(providers=sandboxed_providers)
    llm_router: Final = _router(*upstream_models) if upstream_models else None
    model: Final = "container-model" if upstream_models else "gpt-5"

    assert await _refusal(_naming("cntr_sandbox", model=model), OTHER, llm_router, sandbox) == (
        None if skipped else FORBIDDEN
    )
    for placement in ("add", "extra_body.tools", "extra_body.add"):
        assert await _refusal(_naming("cntr_sandbox", placement, model), OTHER, llm_router, sandbox) == FORBIDDEN


@pytest.mark.asyncio
async def test_the_container_routes_still_admit_only_the_owner_and_an_admin(container_owners: ContainerOwners) -> None:
    await container_owners.record(CONTAINER, OWNER)

    assert await assert_user_can_access_container(CONTAINER, OWNER, "openai") == (CONTAINER, "openai")
    assert await assert_user_can_access_container("cntr_untracked", ADMIN, "openai") == ("cntr_untracked", "openai")
    with pytest.raises(HTTPException) as refused:
        await assert_user_can_access_container(CONTAINER, OTHER, "openai")
    assert refused.value.status_code == 403
