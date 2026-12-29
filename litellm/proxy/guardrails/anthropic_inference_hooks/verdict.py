import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from litellm.proxy.guardrails.anthropic_inference_hooks.scan import Blocked, Failed, GuardrailRun, Redacted
from litellm.types.proxy.guardrails.anthropic_inference_hooks import InferenceHookVerdict

MAX_DENY_REASON_CHARACTERS: Final = 500
_REFERENCE_ID: Final = re.compile(r"[A-Za-z0-9._:/-]{1,50}")


@dataclass(frozen=True, slots=True)
class Findings:
    blocked: tuple[Blocked, ...] = ()
    redacted: tuple[Redacted, ...] = ()
    failed: tuple[Failed, ...] = ()


def findings_of(runs: Sequence[GuardrailRun]) -> Findings:
    outcomes: Final = tuple(run.outcome for run in runs)
    return Findings(
        blocked=tuple(outcome for outcome in outcomes if isinstance(outcome, Blocked)),
        redacted=tuple(outcome for outcome in outcomes if isinstance(outcome, Redacted)),
        failed=tuple(outcome for outcome in outcomes if isinstance(outcome, Failed)),
    )


def _deny_reason(findings: Findings) -> str | None:
    if findings.blocked:
        names: Final = ", ".join(f"'{outcome.guardrail}'" for outcome in findings.blocked)
        return f"Blocked by your organization's content policy (guardrail {names})."
    if findings.redacted:
        found: Final = "; ".join(
            f"guardrail '{outcome.guardrail}' found {', '.join(outcome.kinds) or 'sensitive data'}"
            for outcome in findings.redacted
        )
        return f"This contains data your organization's policy does not allow: {found}. Remove it and try again."
    return None


def decide(findings: Findings, *, block_on_redaction: bool) -> Literal["allow", "deny", "error"]:
    if findings.blocked or (findings.redacted and block_on_redaction):
        return "deny"
    return "error" if findings.failed else "allow"


def denial(findings: Findings, reference_id: str | None) -> InferenceHookVerdict:
    reason: Final = _deny_reason(findings)
    return InferenceHookVerdict(
        action="deny",
        deny_reason=None if reason is None else reason[:MAX_DENY_REASON_CHARACTERS],
        reference_id=reference_id if reference_id and _REFERENCE_ID.fullmatch(reference_id) else None,
    )


ALLOWED: Final = InferenceHookVerdict(action="allow")
