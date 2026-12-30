import functools
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm import Router
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.router_settings_fallbacks import (
    reject_unsafe_router_settings_fallbacks,
    router_settings_fallback_refusal,
    router_settings_for_caller,
)

CALLER_HOST: Final = "http://caller-chosen.invalid/v1"


def _router(opted_in: tuple[str, ...] = ()) -> Router:
    return Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "admin-pinned"}},
            {
                "model_name": "openai-fallback",
                "litellm_params": {
                    "model": "openai/gpt-5.4-nano",
                    "api_key": "admin-pinned",
                    "configurable_clientside_auth_params": list(opted_in),
                },
            },
            {
                "model_name": "bedrock-fallback",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-haiku-5-5",
                    "aws_region_name": "us-east-1",
                },
            },
        ]
    )


def _internal_user(team_id: str | None = None) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="internal-user", team_id=team_id)


def _proxy_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")


UNSAFE_TARGETS: Final = (
    {"model": "openai-fallback", "api_base": CALLER_HOST},
    {"model": "openai-fallback", "base_url": CALLER_HOST},
    {"model": "bedrock-fallback", "aws_region_name": "eu-west-1"},
    {"model": "bedrock-fallback", "aws_access_key_id": None, "aws_secret_access_key": None},
    {"model": "bedrock-fallback", "aws_role_name": "caller-chosen-role"},
    {"model": "openai-fallback", "litellm_credential_name": "admin-stored", "api_base": CALLER_HOST},
    {"model": "openai-fallback", "litellm_credential_name": "admin-stored"},
    {"model": "openai-fallback", "fallbacks": [{"model": "openai-fallback", "api_base": CALLER_HOST}]},
    {"model": "openai-fallback", "extra_body": {"fallbacks": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}},
    "openai/" + CALLER_HOST,
)
SAFE_TARGETS: Final = (
    "openai-fallback",
    {"model": "openai-fallback", "temperature": 0.1},
    {"model": "openai-fallback", "aws_region_name": "eu-west-1"},
)


@pytest.mark.parametrize("field", ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"))
@pytest.mark.parametrize("unsafe", UNSAFE_TARGETS)
def test_a_non_admin_caller_never_gets_a_fallback_target_its_request_body_could_not_carry(
    field: str, unsafe: str | dict[str, object]
) -> None:
    settings: Final = {"num_retries": 1, field: [{"primary": [unsafe, *SAFE_TARGETS]}]}

    kept: Final = router_settings_for_caller(settings, _internal_user(), {}, _router())

    assert kept == {"num_retries": 1, field: [{"primary": list(SAFE_TARGETS)}]}


def test_a_target_hidden_in_a_second_key_of_one_entry_is_skipped() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    settings: Final = {"fallbacks": [{"primary": [unsafe], "decoy": ["openai-fallback"]}]}

    kept: Final = router_settings_for_caller(settings, _internal_user(), {}, _router())

    assert kept == {"fallbacks": [{"primary": [], "decoy": ["openai-fallback"]}]}


def test_a_proxy_admin_caller_keeps_every_saved_fallback_target() -> None:
    settings: Final = {"fallbacks": [{"primary": list(UNSAFE_TARGETS)}]}

    assert router_settings_for_caller(settings, _proxy_admin(), {}, _router()) is settings


def test_the_proxy_wide_client_side_credential_opt_in_keeps_the_target() -> None:
    settings: Final = {"fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}]}

    kept: Final = router_settings_for_caller(
        settings, _internal_user(), {"allow_client_side_credentials": True}, _router()
    )

    assert kept == settings


def test_a_deployment_opt_in_keeps_only_the_field_it_names() -> None:
    allowed: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    refused: Final = {"model": "openai-fallback", "api_base": CALLER_HOST, "litellm_credential_name": "admin-stored"}
    settings: Final = {"fallbacks": [{"primary": [allowed, refused]}]}

    kept: Final = router_settings_for_caller(settings, _internal_user(), {}, _router(opted_in=("api_base",)))

    assert kept == {"fallbacks": [{"primary": [allowed]}]}


def test_settings_without_fallback_targets_come_back_unchanged() -> None:
    settings: Final = {"model_group_alias": {"a": "b"}, "num_retries": 2}

    assert router_settings_for_caller(settings, _internal_user(), {}, _router()) is settings


def test_a_null_fallback_field_stays_while_an_unsafe_target_beside_it_is_skipped() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    settings: Final = {"fallbacks": None, "context_window_fallbacks": [{"primary": ["openai-fallback", unsafe]}]}

    kept: Final = router_settings_for_caller(settings, _internal_user(), {}, _router())

    assert kept == {"fallbacks": None, "context_window_fallbacks": [{"primary": ["openai-fallback"]}]}


def test_a_target_with_a_non_string_key_is_refused_as_malformed() -> None:
    refusal: Final = router_settings_fallback_refusal(
        {"fallbacks": [{"primary": [{1: "openai-fallback"}]}]},
        actor=_internal_user(),
        team_id=None,
        general_settings={},
        llm_router=_router(),
    )

    assert refusal is not None
    assert "must be a JSON object with string keys" in refusal


def test_fallback_nesting_past_the_validation_depth_is_refused() -> None:
    nested: Final = functools.reduce(
        lambda inner, level: [{f"level-{level}": inner}],
        range(2 * litellm.ROUTER_MAX_FALLBACKS + 2),
        ["openai-fallback"],
    )

    refusal: Final = router_settings_fallback_refusal(
        {"fallbacks": nested}, actor=_internal_user(), team_id=None, general_settings={}, llm_router=_router()
    )

    assert refusal is not None
    assert "fallback nesting exceeds the allowed validation depth" in refusal


@pytest.mark.parametrize("unsafe", UNSAFE_TARGETS)
@pytest.mark.parametrize("actor", (_internal_user("team-a"), None))
def test_a_non_admin_key_or_team_write_with_an_unsafe_fallback_target_is_refused(
    unsafe: str | dict[str, object], actor: UserAPIKeyAuth | None
) -> None:
    with pytest.raises(HTTPException) as refused:
        reject_unsafe_router_settings_fallbacks(
            {"fallbacks": [{"primary": ["openai-fallback", unsafe]}]},
            actor=actor,
            team_id="team-a",
            general_settings={},
            llm_router=_router(),
        )

    assert refused.value.status_code == 400
    assert "router_settings.fallbacks" in str(refused.value.detail)


def test_the_write_refusal_names_the_field_the_target_sets() -> None:
    with pytest.raises(HTTPException) as refused:
        reject_unsafe_router_settings_fallbacks(
            {
                "content_policy_fallbacks": [
                    {"primary": [{"model": "bedrock-fallback", "aws_role_name": "caller-role"}]}
                ]
            },
            actor=_internal_user(),
            team_id=None,
            general_settings={},
            llm_router=_router(),
        )

    assert "router_settings.content_policy_fallbacks" in str(refused.value.detail)
    assert "aws_role_name" in str(refused.value.detail)


@pytest.mark.parametrize(
    ("actor", "settings"),
    (
        (_proxy_admin(), {"fallbacks": [{"primary": list(UNSAFE_TARGETS)}]}),
        (_internal_user(), {"fallbacks": [{"primary": list(SAFE_TARGETS)}]}),
        (_internal_user(), None),
    ),
)
def test_a_proxy_admin_write_or_a_safe_target_is_accepted(
    actor: UserAPIKeyAuth, settings: dict[str, object] | None
) -> None:
    assert (
        router_settings_fallback_refusal(settings, actor=actor, team_id=None, general_settings={}, llm_router=_router())
        is None
    )
