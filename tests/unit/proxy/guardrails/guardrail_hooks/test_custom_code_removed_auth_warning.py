import logging

import pytest

from litellm._logging import verbose_proxy_logger
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import (
    CustomCodeCompilationError,
    CustomCodeGuardrail,
)


@pytest.mark.parametrize(
    "code",
    [
        (
            "def apply_guardrail(inputs, request_data, input_type):\n"
            '    auth = request_data["metadata"].get("user_api_key_auth")\n'
            "    return allow()\n"
        ),
        (
            "def apply_guardrail(inputs, request_data, input_type):\n"
            '    auth = request_data["metadata"]["user_api_key_auth"]\n'
            "    return allow()\n"
        ),
        (
            "def apply_guardrail(inputs, request_data, input_type):\n"
            '    if "user_api_key_auth" in request_data["metadata"]:\n'
            '        return block("present")\n'
            "    return allow()\n"
        ),
    ],
)
def test_compile_warns_when_custom_code_references_user_api_key_auth(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="legacy-auth-rule")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, f"expected 1 warning, got {warnings}"
    assert "legacy-auth-rule" in warnings[0]
    assert "user_api_key_auth" in warnings[0]
    assert guardrail.guardrail_name == "legacy-auth-rule"


@pytest.mark.parametrize(
    "code",
    [
        (
            "def apply_guardrail(inputs, request_data, input_type):\n"
            "    # user_api_key_auth is no longer used here\n"
            '    uid = request_data["user_id"]\n'
            "    return allow()\n"
        ),
        (
            "def apply_guardrail(inputs, request_data, input_type):\n"
            '    """Migrated off user_api_key_auth to flat keys."""\n'
            '    alias = request_data["metadata"].get("user_api_key_alias")\n'
            "    return allow()\n"
        ),
        ("def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"),
    ],
)
def test_compile_does_not_warn_for_comments_docstrings_or_normal_code(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="clean-rule")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == []
    assert guardrail.guardrail_name == "clean-rule"


def test_failed_compile_does_not_emit_removed_auth_warning(caplog: pytest.LogCaptureFixture) -> None:
    bad_code = 'def not_apply_guardrail():\n    return "user_api_key_auth"\n'
    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        with pytest.raises(CustomCodeCompilationError):
            CustomCodeGuardrail(custom_code=bad_code, guardrail_name="broken-rule")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == []
