import functools
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm import Router
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.router_utils.fallback_event_handlers import get_fallback_model_group
from litellm.proxy.auth.router_settings_fallbacks import (
    reject_unsafe_router_settings_fallbacks,
    router_settings_fallback_refusal,
    router_settings_with_safe_fallbacks,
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


def _screened(
    settings: dict[str, object],
    router: Router,
    general_settings: dict[str, object] | None = None,
    *,
    proxy_admin: bool = False,
):
    return router_settings_with_safe_fallbacks(
        settings,
        team_id=None,
        admits_stored_credential_name=proxy_admin,
        general_settings=general_settings or {},
        llm_router=router,
    )


def _refusal(settings: object, stored: object = None, *, proxy_admin: bool = False) -> str | None:
    stored_row: Final = None if stored is None else LiteLLM_VerificationToken.model_construct(router_settings=stored)
    return router_settings_fallback_refusal(
        settings,
        stored_row=stored_row,
        team_id=None,
        admits_stored_credential_name=proxy_admin,
        general_settings={},
        llm_router=_router(),
    )


OPENAI_ONLY: Final = {"model": "openai-fallback"}
BEDROCK_ONLY: Final = {"model": "bedrock-fallback"}
UNSAFE_TARGETS: Final = (
    ({"model": "openai-fallback", "api_base": CALLER_HOST}, OPENAI_ONLY),
    ({"model": "openai-fallback", "base_url": CALLER_HOST}, OPENAI_ONLY),
    ({"model": "bedrock-fallback", "aws_region_name": "eu-west-1"}, BEDROCK_ONLY),
    ({"model": "bedrock-fallback", "aws_access_key_id": None, "aws_secret_access_key": None}, BEDROCK_ONLY),
    ({"model": "bedrock-fallback", "aws_role_name": "caller-chosen-role"}, BEDROCK_ONLY),
    ({"model": "openai-fallback", "litellm_credential_name": "admin-stored", "api_base": CALLER_HOST}, OPENAI_ONLY),
    ({"model": "openai-fallback", "litellm_credential_name": "admin-stored"}, OPENAI_ONLY),
    ({"model": "openai-fallback", "fallbacks": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}, OPENAI_ONLY),
    (
        {
            "model": "openai-fallback",
            "extra_body": {"fallbacks": [{"model": "openai-fallback", "api_base": CALLER_HOST}]},
        },
        OPENAI_ONLY,
    ),
    ({"model": "openai-fallback", "temperature": 0.1, "api_base": CALLER_HOST}, {**OPENAI_ONLY, "temperature": 0.1}),
    ("openai/" + CALLER_HOST, None),
)
SAFE_TARGETS: Final = (
    "openai-fallback",
    {"model": "openai-fallback", "temperature": 0.1},
    {"model": "openai-fallback", "aws_region_name": "eu-west-1"},
)


@pytest.mark.parametrize("field", ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"))
@pytest.mark.parametrize(("unsafe", "kept_as"), UNSAFE_TARGETS)
def test_a_saved_fallback_target_loses_the_fields_a_request_body_could_not_carry(
    field: str, unsafe: str | dict[str, object], kept_as: dict[str, object] | None
) -> None:
    settings: Final = {"num_retries": 1, field: [{"primary": [unsafe, *SAFE_TARGETS]}]}

    kept: Final = _screened(settings, _router())

    expected_targets: Final = [*([] if kept_as is None else [kept_as]), *SAFE_TARGETS]
    assert kept == {"num_retries": 1, field: [{"primary": expected_targets}]}


def test_a_target_hidden_in_a_second_key_of_one_entry_loses_its_unsafe_field() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    settings: Final = {"fallbacks": [{"primary": [unsafe], "decoy": ["openai-fallback"]}]}

    assert _screened(settings, _router()) == {"fallbacks": [{"primary": [OPENAI_ONLY], "decoy": ["openai-fallback"]}]}


def test_the_proxy_wide_client_side_credential_opt_in_keeps_the_target() -> None:
    settings: Final = {"fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}]}

    assert _screened(settings, _router(), {"allow_client_side_credentials": True}) == settings


def test_a_deployment_opt_in_keeps_only_the_field_it_names() -> None:
    allowed: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    mixed: Final = {"model": "openai-fallback", "api_base": CALLER_HOST, "litellm_credential_name": "admin-stored"}
    settings: Final = {"fallbacks": [{"primary": [allowed, mixed]}]}

    kept: Final = _screened(settings, _router(opted_in=("api_base",)))

    assert kept == {"fallbacks": [{"primary": [allowed, allowed]}]}


def test_each_router_gets_its_own_verdict_for_the_same_saved_settings() -> None:
    settings: Final = {"fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}]}

    without_opt_in: Final = _screened(settings, _router())
    with_opt_in: Final = _screened(settings, _router(opted_in=("api_base",)))
    without_opt_in_again: Final = _screened(settings, _router())

    assert without_opt_in == {"fallbacks": [{"primary": [OPENAI_ONLY]}]}
    assert with_opt_in == settings
    assert without_opt_in_again == without_opt_in


def test_a_repeated_call_returns_lists_the_caller_can_change_without_touching_the_next_answer() -> None:
    router: Final = _router()
    settings: Final = {"fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}]}

    first: Final = _screened(settings, router)
    first["fallbacks"].append({"primary": ["changed-by-the-caller"]})  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]  # the test mutates the returned list on purpose

    assert _screened(settings, router) == {"fallbacks": [{"primary": [OPENAI_ONLY]}]}


def test_settings_without_fallback_targets_come_back_unchanged() -> None:
    settings: Final = {"model_group_alias": {"a": "b"}, "num_retries": 2}

    assert _screened(settings, _router()) is settings


def test_a_null_fallback_field_stays_while_an_unsafe_target_beside_it_is_trimmed() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    settings: Final = {"fallbacks": None, "context_window_fallbacks": [{"primary": ["openai-fallback", unsafe]}]}

    assert _screened(settings, _router()) == {
        "fallbacks": None,
        "context_window_fallbacks": [{"primary": ["openai-fallback", OPENAI_ONLY]}],
    }


def test_a_target_with_a_non_string_key_is_refused_as_malformed() -> None:
    refusal: Final = _refusal({"fallbacks": [{"primary": [{1: "openai-fallback"}]}]})

    assert refusal is not None
    assert "must be a JSON object with string keys" in refusal


def test_fallback_nesting_past_the_validation_depth_is_refused() -> None:
    nested: Final = functools.reduce(
        lambda inner, level: [{f"level-{level}": inner}],
        range(2 * litellm.ROUTER_MAX_FALLBACKS + 2),
        ["openai-fallback"],
    )

    refusal: Final = _refusal({"fallbacks": nested})

    assert refusal is not None
    assert "fallback nesting exceeds the allowed validation depth" in refusal


@pytest.mark.parametrize(("unsafe", "kept_as"), UNSAFE_TARGETS)
def test_a_key_or_team_write_with_an_unsafe_fallback_target_is_refused(
    unsafe: str | dict[str, object], kept_as: dict[str, object] | None
) -> None:
    with pytest.raises(HTTPException) as refused:
        reject_unsafe_router_settings_fallbacks(
            {"fallbacks": [{"primary": ["openai-fallback", unsafe]}]},
            team_id="team-a",
            admits_stored_credential_name=False,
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
            team_id=None,
            admits_stored_credential_name=False,
            general_settings={},
            llm_router=_router(),
        )

    assert "router_settings.content_policy_fallbacks" in str(refused.value.detail)
    assert "aws_role_name" in str(refused.value.detail)


def test_an_update_that_sends_back_an_already_saved_target_is_accepted() -> None:
    target: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    saved: Final = {"fallbacks": [{"primary": [target]}]}
    saved_as_json: Final = (
        '{"fallbacks": [{"primary": [{"api_base": "' + CALLER_HOST + '", "model": "openai-fallback"}]}]}'
    )

    assert _refusal({**saved, "num_retries": 3}, stored=saved) is None
    assert _refusal({**saved, "num_retries": 3}, stored=saved_as_json) is None


def test_an_update_that_adds_a_new_unsafe_target_beside_a_saved_one_is_refused() -> None:
    target: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    added: Final = {"model": "bedrock-fallback", "aws_role_name": "caller-role"}

    refusal: Final = _refusal(
        {"fallbacks": [{"primary": [target, added]}]}, stored={"fallbacks": [{"primary": [target]}]}
    )

    assert refusal is not None
    assert "aws_role_name" in refusal


@pytest.mark.parametrize("settings", ({"fallbacks": [{"primary": list(SAFE_TARGETS)}]}, None))
def test_a_safe_target_or_no_settings_is_accepted(settings: dict[str, object] | None) -> None:
    assert _refusal(settings) is None


def test_a_target_list_beside_a_model_field_in_one_entry_still_loses_its_unsafe_field() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}
    entry: Final = {"primary": [unsafe], "model": "openai-fallback"}

    kept: Final = _screened({"fallbacks": [entry]}, _router())
    chain_for_primary, _ = get_fallback_model_group(kept["fallbacks"], "primary")  # pyright: ignore[reportArgumentType]  # saved settings are untyped JSON

    assert chain_for_primary == [OPENAI_ONLY]
    assert _refusal({"fallbacks": [entry]}) is not None


def test_a_repeated_call_keeps_each_entry_s_primary_models_in_their_saved_order() -> None:
    router: Final = _router()
    settings: Final = {
        "fallbacks": [{"primary": ["openai-fallback"], "bedrock-fallback": ["openai-fallback"]}],
        "context_window_fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}],
    }

    first: Final = _screened(settings, router)
    cached: Final = _screened(settings, router)

    for screened in (first, cached):
        assert list(screened) == ["fallbacks", "context_window_fallbacks"]
        assert get_fallback_model_group(screened["fallbacks"], "primary") == (["openai-fallback"], None)  # pyright: ignore[reportArgumentType]  # saved settings are untyped JSON


def test_a_primary_whose_every_target_is_dropped_falls_through_to_the_generic_chain() -> None:
    settings: Final = {"fallbacks": [{"primary": ["openai/" + CALLER_HOST]}, {"*": ["openai-fallback"]}]}

    kept: Final = _screened(settings, _router())
    chain_for_primary, _ = get_fallback_model_group(kept["fallbacks"], "primary")  # pyright: ignore[reportArgumentType]  # saved settings are untyped JSON

    assert chain_for_primary == ["openai-fallback"]


def test_the_write_refusal_points_to_a_model_list_deployment() -> None:
    refusal: Final = _refusal({"fallbacks": [{"primary": [{"model": "openai-fallback", "api_base": CALLER_HOST}]}]})

    assert refusal is not None
    assert "add a model_list deployment that sets it" in refusal


def test_a_stored_credential_name_follows_the_request_body_rule_for_proxy_admins() -> None:
    by_name: Final = {"model": "openai-fallback", "litellm_credential_name": "admin-stored"}
    with_api_base: Final = {**by_name, "api_base": CALLER_HOST}
    settings: Final = {"fallbacks": [{"primary": [by_name]}]}

    assert _refusal(settings, proxy_admin=True) is None
    assert _refusal(settings) is not None
    assert _refusal({"fallbacks": [{"primary": [with_api_base]}]}, proxy_admin=True) is not None
    assert _screened(settings, _router(), proxy_admin=True) == settings
    assert _screened(settings, _router()) == {"fallbacks": [{"primary": [OPENAI_ONLY]}]}


def test_a_direct_target_keeps_a_list_param_that_looks_like_a_url() -> None:
    settings: Final = {"fallbacks": [{"model": "openai-fallback", "stop": ["https://"]}]}

    assert _screened(settings, _router()) == settings
    assert _refusal(settings) is None


def test_a_target_list_after_a_model_field_is_no_chain_the_router_reads() -> None:
    unsafe: Final = {"model": "openai-fallback", "api_base": CALLER_HOST}

    kept: Final = _screened({"fallbacks": [{"model": "openai-fallback", "primary": [unsafe]}]}, _router())

    assert get_fallback_model_group(kept["fallbacks"], "primary") == (None, None)  # pyright: ignore[reportArgumentType]  # saved settings are untyped JSON
