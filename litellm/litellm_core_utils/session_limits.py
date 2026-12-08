import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.verification_token import legacy_virtual_key_id
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

SESSION_BUDGET_SETTLEMENT_KEY: Final = "_litellm_session_budget_settlement"


@dataclass(frozen=True, slots=True)
class SessionBudgetSettlement:
    cache_key: str


def session_limit_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    """Use the proxy-stamped bucket, or the passthrough merge order before stamping."""
    metadata: Final = as_str_mapping(params.get("metadata")) or {}
    litellm_metadata: Final = as_str_mapping(params.get("litellm_metadata")) or {}
    if not litellm_metadata:
        return metadata
    if not metadata:
        return litellm_metadata
    if isinstance(litellm_metadata.get("user_api_key_auth"), UserAPIKeyAuth) and not isinstance(
        metadata.get("user_api_key_auth"), UserAPIKeyAuth
    ):
        preferred, fallback = litellm_metadata, metadata
    else:
        preferred, fallback = metadata, litellm_metadata
    preferred_session: Final = preferred.get("session_id")
    session_id: Final = preferred_session if preferred_session is not None else fallback.get("session_id")
    return {**fallback, **preferred, "session_id": session_id}


def session_limit_cache_key(namespace: str, session_id: str, counter: str, auth: UserAPIKeyAuth | None) -> str:
    if auth is None:
        return f"{{{namespace}:{session_id}}}:{counter}"
    customer: Final = auth.customer_hierarchy
    key_id: Final = auth.key_id or (
        legacy_virtual_key_id(auth.token) if auth.via_virtual_key and auth.token is not None else None
    )
    owner: Final = (
        f"key:{key_id}" if key_id is not None else auth.api_key,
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
    settlement: Final = metadata.get(SESSION_BUDGET_SETTLEMENT_KEY)
    if isinstance(settlement, SessionBudgetSettlement):
        return settlement.cache_key
    session_id: Final = metadata.get("session_id")
    auth: Final = metadata.get("user_api_key_auth")
    if session_id is None or not isinstance(auth, UserAPIKeyAuth):
        return None
    return session_limit_cache_key("session_budget", str(session_id), "spend", auth)
