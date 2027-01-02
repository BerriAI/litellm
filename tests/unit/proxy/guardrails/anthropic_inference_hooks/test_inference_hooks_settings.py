import base64
import logging
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.anthropic_inference_hooks.settings import parse_inference_hooks_settings
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.types.guardrails import GuardrailEventHooks

_SECRET: Final = "whsec_c3ludGhldGljLWtleS0x"
_PREVIOUS: Final = "whsec_c3ludGhldGljLWtleS0w"


def _content_filter(name: str) -> ContentFilterGuardrail:
    return ContentFilterGuardrail(guardrail_name=name, event_hook=GuardrailEventHooks.pre_call)


def test_no_setting_means_no_route() -> None:
    assert parse_inference_hooks_settings(None, ()) is None


def test_only_the_signing_secret_is_required() -> None:
    settings: Final = parse_inference_hooks_settings({"signing_secret": _SECRET}, ())
    assert settings is not None
    assert (settings.signing_secrets, settings.guardrails, settings.block_on_redaction) == ((_SECRET,), (), True)


def test_the_previous_secret_is_accepted_beside_the_current_one() -> None:
    settings: Final = parse_inference_hooks_settings(
        {"signing_secret": _SECRET, "previous_signing_secret": _PREVIOUS}, ()
    )
    assert settings is not None
    assert settings.signing_secrets == (_SECRET, _PREVIOUS)


@pytest.mark.parametrize(
    "setting",
    [
        {},
        {"signing_secret": None},
        {"signing_secret": ""},
        {"signing_secret": "whsec_"},
        {"signing_secret": "whsec_not-standard_base64"},
        {"signing_secret": "whsec_YQ=="},
        {"signing_secret": "whsec_" + base64.b64encode(b"13 bytes long").decode()},
        {"signing_secret": _SECRET, "previous_signing_secret": "whsec_"},
        {"signing_secret": _SECRET, "max_request_size_mb": 0},
        {"signing_secret": _SECRET, "guardrail": ["typo"]},
    ],
)
@pytest.mark.parametrize("fail_on_invalid_guardrail", [True, False])
def test_an_unusable_setting_stops_startup(setting: dict[str, object], fail_on_invalid_guardrail: bool) -> None:
    with pytest.raises(ValidationError):
        parse_inference_hooks_settings(setting, (), fail_on_invalid_guardrail=fail_on_invalid_guardrail)


def test_a_rejected_secret_is_not_printed() -> None:
    with pytest.raises(ValidationError) as raised:
        parse_inference_hooks_settings({"signing_secret": "whsec_bad-synthetic_value"}, ())
    assert "bad-synthetic_value" not in str(raised.value)
    settings: Final = parse_inference_hooks_settings({"signing_secret": _SECRET}, ())
    assert _SECRET not in repr(settings)


def test_a_key_of_112_bits_is_long_enough() -> None:
    secret: Final = "whsec_" + base64.b64encode(b"14 bytes long.").decode()
    settings: Final = parse_inference_hooks_settings({"signing_secret": secret}, ())
    assert settings is not None and settings.signing_secrets == (secret,)


@pytest.mark.parametrize(("listed", "warned"), [([], True), (["loaded"], False)])
def test_a_route_that_would_check_nothing_starts_with_a_warning(
    caplog: pytest.LogCaptureFixture, listed: list[str], warned: bool
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        settings: Final = parse_inference_hooks_settings(
            {"signing_secret": _SECRET, "guardrails": listed}, (_content_filter("loaded"),)
        )
    assert settings is not None
    assert ("no guardrail" in caplog.text) is warned, caplog.text


def test_a_listed_guardrail_that_is_loaded_starts() -> None:
    settings: Final = parse_inference_hooks_settings(
        {"signing_secret": _SECRET, "guardrails": ["loaded"]}, (_content_filter("loaded"),)
    )
    assert settings is not None and settings.guardrails == ("loaded",)


_HOOKS_ONLY: Final = CustomGuardrail(
    guardrail_name="hooks-only", event_hook=GuardrailEventHooks.pre_call, default_on=True
)


class _UnlicensedGuardrail(CustomGuardrail):
    def should_run_guardrail(self, data: object, event_type: GuardrailEventHooks) -> bool:
        raise RuntimeError("tag modes need a license.")


_UNLICENSED: Final = _UnlicensedGuardrail(
    guardrail_name="unlicensed", event_hook=GuardrailEventHooks.pre_call, default_on=True
)
_GUARDRAIL_PROBLEMS: Final = pytest.mark.parametrize(
    ("listed", "active", "problems"),
    [
        (["gone", "loaded", "missing"], (_content_filter("loaded"),), ("'gone' is not", "'missing' is not")),
        (["hooks-only"], (_HOOKS_ONLY,), ("'hooks-only' (CustomGuardrail) has no apply_guardrail",)),
        ([], (_HOOKS_ONLY,), ("'hooks-only' (CustomGuardrail) has no apply_guardrail",)),
        ([], (_UNLICENSED, _HOOKS_ONLY), ("'unlicensed'", "tag modes need a license", "'hooks-only'")),
    ],
    ids=[
        "not_loaded",
        "listed_with_llm_call_hooks_only",
        "default_on_with_llm_call_hooks_only",
        "default_on_with_a_failing_run_check",
    ],
)


@_GUARDRAIL_PROBLEMS
def test_a_guardrail_that_cannot_check_a_prompt_is_logged_and_the_proxy_starts(
    caplog: pytest.LogCaptureFixture, listed: list[str], active: tuple[CustomGuardrail, ...], problems: tuple[str, ...]
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        settings: Final = parse_inference_hooks_settings({"signing_secret": _SECRET, "guardrails": listed}, active)
    assert settings is not None and list(settings.guardrails) == listed
    (logged,) = caplog.records
    assert logged.levelno == logging.ERROR
    for part in (*problems, "503", "general_settings.fail_startup_on_invalid_guardrail"):
        assert part in logged.getMessage()


@_GUARDRAIL_PROBLEMS
def test_a_guardrail_that_cannot_check_a_prompt_stops_startup_when_invalid_guardrails_do(
    listed: list[str], active: tuple[CustomGuardrail, ...], problems: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match=r"general_settings\.fail_startup_on_invalid_guardrail is true") as raised:
        parse_inference_hooks_settings(
            {"signing_secret": _SECRET, "guardrails": listed}, active, fail_on_invalid_guardrail=True
        )
    for problem in problems:
        assert problem in str(raised.value)
