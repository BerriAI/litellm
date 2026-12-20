import hashlib
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isclose
from typing import Annotated, Final, TypeAlias

from pydantic import AfterValidator, TypeAdapter, ValidationError

from litellm.constants import EMAIL_BUDGET_ALERT_TTL
from litellm.litellm_core_utils.core_helpers import as_object_list


def recipient_digest(recipient: str) -> str:
    return hashlib.sha256(recipient.encode()).hexdigest()


def organization_threshold_ttl(reset_at: datetime | None) -> int:
    if reset_at is None:
        return 100 * 365 * 24 * 60 * 60
    return max(0, int(reset_at.timestamp() - time.time())) + EMAIL_BUDGET_ALERT_TTL


def organization_email_key(organization_id: str | None, reset_at: datetime | None, percentage: str, digest: str) -> str:
    period: Final = reset_at.isoformat() if reset_at else "lifetime"
    return f"email_budget_alerts:max_budget_alert:{percentage}:organization:{organization_id}:{period}:{digest}"


def parse_budget_alert_recipients(raw: object) -> list[str]:
    if isinstance(raw, str):
        return [email.strip() for email in raw.split(",") if email.strip()]
    emails: Final = as_object_list(raw)
    if emails is not None:
        return [email.strip() for email in emails if isinstance(email, str) and email.strip()]
    return []


MAX_BUDGET_ALERT_EMAILS: Final = "max_budget_alert_emails"
_RECIPIENT_MAP: Final = TypeAdapter(Mapping[str, str | Sequence[str]])
_PERCENTAGES: Final = frozenset(str(pct) for pct in range(1, 101))


def organization_reached_threshold(spend: float, threshold: float) -> bool:
    return spend >= threshold or isclose(spend, threshold, rel_tol=1e-12)


def _threshold_recipients(pct: str, value: str | Sequence[str]) -> Sequence[str]:
    if pct not in _PERCENTAGES:
        raise ValueError(f"{MAX_BUDGET_ALERT_EMAILS} threshold {pct!r} must be a whole number from 1 to 100")
    recipients: Final = parse_budget_alert_recipients(value)
    if not recipients:
        raise ValueError(f"{MAX_BUDGET_ALERT_EMAILS} threshold {pct} needs at least one recipient email")
    return recipients


def parse_threshold_emails(raw: object) -> Mapping[str, Sequence[str]]:
    if raw is None:
        return {}
    try:
        mapping: Final = _RECIPIENT_MAP.validate_python(raw)
    except ValidationError as exc:
        raise ValueError(
            f"{MAX_BUDGET_ALERT_EMAILS} must map a whole-number percentage (1 to 100) to a list of recipient emails"
        ) from exc
    return {pct: _threshold_recipients(pct, value) for pct, value in mapping.items()}


def _validate_threshold_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    parse_threshold_emails(metadata.get(MAX_BUDGET_ALERT_EMAILS))
    return metadata


OrganizationBudgetMetadata: TypeAlias = Annotated[dict[str, object], AfterValidator(_validate_threshold_metadata)]
