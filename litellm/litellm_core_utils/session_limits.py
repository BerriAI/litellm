import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

SESSION_BUDGET_SETTLEMENT_KEY: Final = "_litellm_session_budget_settlement"


@dataclass(frozen=True, slots=True)
class SessionBudgetSettlement:
    cache_key: str


def session_budget_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    """Read session fields from either logging bucket, favoring the proxy-stamped one."""
    metadata: Final = as_str_mapping(params.get("metadata")) or {}
    litellm_metadata: Final = as_str_mapping(params.get("litellm_metadata")) or {}
    if not litellm_metadata:
        return metadata
    if not metadata:
        return litellm_metadata
    if isinstance(metadata.get("user_api_key_auth"), UserAPIKeyAuth):
        return {**litellm_metadata, **metadata}
    return {**metadata, **litellm_metadata}


def session_limit_cache_key(namespace: str, session_id: str, counter: str, auth: UserAPIKeyAuth | None) -> str:
    if auth is None:
        return f"{{{namespace}:{session_id}}}:{counter}"
    customer: Final = auth.customer_hierarchy
    owner: Final = (
        auth.api_key,
        auth.user_id,
        auth.team_id,
        auth.org_id,
        auth.agent_id,
        customer.customer_org_id if customer is not None else None,
        customer.customer_team_id if customer is not None else None,
        customer.customer_member_id if customer is not None else None,
    )
    if all(value is None for value in owner):
        return f"{{{namespace}:{session_id}}}:{counter}"
    digest: Final = hashlib.sha256(json.dumps((owner, session_id)).encode("utf-8")).hexdigest()
    return f"{{scoped_{namespace}:{digest}}}:{counter}"


def snapshot_session_budget_counter(metadata: Mapping[str, object]) -> str | None:
    session_id: Final = metadata.get("session_id")
    auth: Final = metadata.get("user_api_key_auth")
    if session_id is None or not isinstance(auth, UserAPIKeyAuth):
        return None
    return session_limit_cache_key("session_budget", str(session_id), "spend", auth)
