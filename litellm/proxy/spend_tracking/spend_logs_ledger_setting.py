from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyIds

_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _written_in(settings: Mapping[str, object]) -> bool | None:
    written: Final = settings.get("use_spend_logs_ledger")
    return written if isinstance(written, bool) else None


def _fields(value: object) -> Mapping[str, object]:
    try:
        return _FIELDS.validate_python(value)
    except ValidationError:
        return {}


def _customer_usage_attribution(row_kwargs: object) -> CustomerUsageAttribution | None:
    row: Final = _fields(row_kwargs)
    litellm_params: Final = _fields(row.get("litellm_params"))
    buckets: Final = (
        _fields(litellm_params.get("litellm_metadata")),
        _fields(row.get("litellm_metadata")),
        _fields(litellm_params.get("metadata")),
    )
    serialized: Final = next(
        (bucket[CUSTOMER_USAGE_METADATA_KEY] for bucket in buckets if bucket.get(CUSTOMER_USAGE_METADATA_KEY)), None
    )
    if not isinstance(serialized, str):
        return None
    try:
        return CustomerUsageAttribution.model_validate_json(serialized)
    except ValidationError:
        return None


def charged_customer_hierarchy(
    row_kwargs: object, hierarchy: CustomerHierarchyIds | None
) -> CustomerHierarchyIds | None:
    """The customer rows a request's spend is charged to: the hierarchy auth stamped, else the customer usage
    attribution of the key or the request."""
    if hierarchy is not None:
        return hierarchy
    attribution: Final = _customer_usage_attribution(row_kwargs)
    if attribution is None:
        return None
    return CustomerHierarchyIds(
        customer_org_id=attribution.customer_org_id,
        customer_team_id=attribution.customer_team_id,
        customer_member_id=attribution.customer_member_id,
    )


def request_uses_spend_logs_ledger(
    settings: Mapping[str, object], charged_customers: CustomerHierarchyIds | None
) -> bool:
    """`use_spend_logs_ledger: true` stores a delivery for every request. Unset or false, only a request charged
    to a customer organization stores one, and every other request uses the spend queues."""
    return _written_in(settings) is True or charged_customers is not None


def spend_logs_ledger_drains(settings: Mapping[str, object], *, stored_a_delivery: bool) -> bool:
    """Stored deliveries are applied once `use_spend_logs_ledger` is true or this process has stored one, so a
    deployment that never uses the ledger never queries the delivery table."""
    return _written_in(settings) is True or stored_a_delivery


__all__ = ["charged_customer_hierarchy", "request_uses_spend_logs_ledger", "spend_logs_ledger_drains"]
