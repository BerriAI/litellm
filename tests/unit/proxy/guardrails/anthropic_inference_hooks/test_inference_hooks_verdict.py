from typing import Final

import pytest

from litellm.proxy.guardrails.anthropic_inference_hooks.scan import (
    Blocked,
    Failed,
    GuardrailRun,
    Outcome,
    Passed,
    Redacted,
)
from litellm.proxy.guardrails.anthropic_inference_hooks.verdict import Findings, decide, denial, findings_of

_PASSED: Final = Passed("clean")
_BLOCKED: Final = Blocked("blocker")
_REDACTED: Final = Redacted("masker", ("EMAIL", "US_SSN"))
_FAILED: Final = Failed("judge", "Timeout")


def _found(*outcomes: Outcome) -> Findings:
    return findings_of(tuple(map(GuardrailRun, outcomes)))


@pytest.mark.parametrize(
    ("outcomes", "strict", "lenient"),
    [
        ((), "allow", "allow"),
        ((_PASSED,), "allow", "allow"),
        ((_PASSED, _BLOCKED), "deny", "deny"),
        ((_PASSED, _REDACTED), "deny", "allow"),
        ((_PASSED, _FAILED), "error", "error"),
        ((_FAILED, _BLOCKED), "deny", "deny"),
        ((_FAILED, _REDACTED), "deny", "error"),
    ],
)
def test_the_verdict_of_several_guardrails(outcomes: tuple[Outcome, ...], strict: str, lenient: str) -> None:
    findings: Final = _found(*outcomes)
    assert (decide(findings, block_on_redaction=True), decide(findings, block_on_redaction=False)) == (strict, lenient)


def test_a_block_names_every_guardrail_that_blocked() -> None:
    reason: Final = denial(_found(_BLOCKED, _REDACTED, Blocked("second")), "ref-1").deny_reason
    assert reason is not None
    assert "'blocker'" in reason and "'second'" in reason


def test_a_redaction_names_the_guardrail_and_the_kinds_of_data() -> None:
    reason: Final = denial(_found(_REDACTED, Redacted("other", ())), "ref-1").deny_reason
    assert reason is not None
    assert "'masker' found EMAIL, US_SSN" in reason and "'other' found sensitive data" in reason


def test_a_long_reason_is_cut_to_what_anthropic_shows() -> None:
    reason: Final = denial(_found(Blocked("n" * 900)), "ref-1").deny_reason
    assert reason is not None and len(reason) == 500


@pytest.mark.parametrize("reference_id", ["0198c1f2-6c1e-7d63-9a44-0f2b6b1f6a11", "a" * 50, "A.z_9:/-"])
def test_a_reference_id_anthropic_accepts_is_returned(reference_id: str) -> None:
    assert denial(_found(_BLOCKED), reference_id).reference_id == reference_id


@pytest.mark.parametrize("reference_id", ["", "a" * 51, "alice@example.com", "id\n"])
def test_a_reference_id_anthropic_would_drop_is_left_out(reference_id: str) -> None:
    assert denial(_found(_BLOCKED), reference_id).reference_id is None
