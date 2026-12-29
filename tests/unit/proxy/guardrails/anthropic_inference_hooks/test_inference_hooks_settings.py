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
def test_an_unusable_setting_stops_startup(setting: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        parse_inference_hooks_settings(setting, ())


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


def test_every_listed_guardrail_that_is_not_loaded_is_named() -> None:
    with pytest.raises(ValueError, match=r"'gone' is not a guardrail.*'missing' is not a guardrail"):
        parse_inference_hooks_settings(
            {"signing_secret": _SECRET, "guardrails": ["gone", "loaded", "missing"]}, (_content_filter("loaded"),)
        )


@pytest.mark.parametrize(("listed", "default_on"), [(["hooks-only"], False), ([], True)])
def test_a_guardrail_that_only_has_llm_call_hooks_stops_startup(listed: list[str], default_on: bool) -> None:
    hooks_only: Final = CustomGuardrail(
        guardrail_name="hooks-only", event_hook=GuardrailEventHooks.pre_call, default_on=default_on
    )
    with pytest.raises(ValueError, match=r"'hooks-only' .* has no apply_guardrail"):
        parse_inference_hooks_settings({"signing_secret": _SECRET, "guardrails": listed}, (hooks_only,))
