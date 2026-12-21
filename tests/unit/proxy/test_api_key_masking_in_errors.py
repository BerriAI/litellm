"""
Tests that secrets are masked in error responses.

When an invalid or malformed API key is sent (e.g., with a leading space or wrong prefix), the error response must NOT
return the key in plain text. Instead, it should show only the first 4 and last 4 characters with **** in the middle.
"""

from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.presidio import _OPTIONAL_PresidioPIIMasking
from litellm.proxy.management_endpoints.key_management_endpoints import _common_key_generation_helper

_TEXT_WITH_A_SECRET: Final = "Please use this key: my-secret-value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key, masked", [("bad-prefix-1234567890abcdef", "bad-****cdef"), (" sk-abc123def456", " sk-****f456"), ("short", "****")]
)
async def test_creating_a_key_with_an_invalid_format_masks_it(key: str, masked: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _common_key_generation_helper(
            data=GenerateKeyRequest(key=key),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="hashed"),
            litellm_changed_by=None,
            team_table=None,
        )

    error: Final = exc_info.value.detail["error"]
    assert key not in error
    assert error.endswith(f"Received: {masked}")


def _unreachable_presidio() -> _OPTIONAL_PresidioPIIMasking:
    return _OPTIONAL_PresidioPIIMasking(
        presidio_analyzer_api_base="http://127.0.0.1:9", presidio_anonymizer_api_base="http://127.0.0.1:9"
    )


@pytest.mark.asyncio
async def test_a_failed_presidio_analysis_does_not_leak_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    presidio: Final = _unreachable_presidio()

    def fail(text: str, **_kwargs: object) -> None:
        raise RuntimeError(f"could not analyze {text}")

    monkeypatch.setattr(presidio, "_get_presidio_analyze_request_payload", fail)
    with pytest.raises(Exception, match="Presidio PII analysis failed") as exc_info:
        await presidio.analyze_text(text=_TEXT_WITH_A_SECRET, presidio_config=None, request_data={})

    assert "my-secret-value" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_a_failed_presidio_anonymization_does_not_leak_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    presidio: Final = _unreachable_presidio()

    async def fail(text: str, _results: object) -> None:
        raise RuntimeError(f"could not anonymize {text}")

    monkeypatch.setattr(presidio, "_post_presidio_anonymize", fail)
    with pytest.raises(Exception, match="Presidio PII anonymization failed") as exc_info:
        await presidio.anonymize_text(
            text=_TEXT_WITH_A_SECRET,
            analyze_results=[{"entity_type": "PASSWORD", "start": 21, "end": 36, "score": 1.0}],
            output_parse_pii=False,
            masked_entity_count={},
        )

    assert "my-secret-value" not in str(exc_info.value)
