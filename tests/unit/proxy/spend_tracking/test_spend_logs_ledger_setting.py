from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import (
    charged_customer_hierarchy,
    request_uses_spend_logs_ledger,
    spend_logs_ledger_drains,
)
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyIds

_CUSTOMER: Final = CustomerHierarchyIds(
    customer_org_id="org-1", customer_team_id="team-1", customer_member_id="member-1"
)
_STAMP: Final = CustomerUsageAttribution(
    customer_org_id="org-1", customer_team_id="team-1", customer_member_id="member-1"
).model_dump_json()
_PLAIN_METADATA: Final[Mapping[str, object]] = {"user_api_key": "key", "user_api_key_user_id": "user"}


@pytest.mark.parametrize(
    ("settings", "customer", "on_ledger"),
    [
        ({}, None, False),
        ({}, _CUSTOMER, True),
        ({"use_spend_logs_ledger": None}, None, False),
        ({"use_spend_logs_ledger": None}, _CUSTOMER, True),
        ({"use_spend_logs_ledger": True}, None, True),
        ({"use_spend_logs_ledger": True}, _CUSTOMER, True),
        ({"use_spend_logs_ledger": False}, None, False),
        ({"use_spend_logs_ledger": False}, _CUSTOMER, True),
    ],
)
def test_only_customer_requests_use_the_ledger_unless_the_setting_is_true(
    settings: Mapping[str, object], customer: CustomerHierarchyIds | None, on_ledger: bool
) -> None:
    assert request_uses_spend_logs_ledger(settings, customer) is on_ledger


@pytest.mark.parametrize(
    ("settings", "stored_a_delivery", "drains"),
    [
        ({}, False, False),
        ({"use_spend_logs_ledger": None}, False, False),
        ({"use_spend_logs_ledger": False}, False, False),
        ({}, True, True),
        ({"use_spend_logs_ledger": False}, True, True),
        ({"use_spend_logs_ledger": True}, False, True),
    ],
)
def test_stored_deliveries_are_applied_only_once_the_ledger_is_in_use(
    settings: Mapping[str, object], stored_a_delivery: bool, drains: bool
) -> None:
    assert spend_logs_ledger_drains(settings, stored_a_delivery=stored_a_delivery) is drains


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_a_customer_usage_request_is_charged_to_its_attribution(bucket: str) -> None:
    request: Final = {"litellm_params": {bucket: {CUSTOMER_USAGE_METADATA_KEY: _STAMP}}}
    stamped_by_auth: Final = CustomerHierarchyIds(customer_org_id="org-2")

    assert charged_customer_hierarchy(request, None) == _CUSTOMER
    assert charged_customer_hierarchy(request, stamped_by_auth) is stamped_by_auth
    assert charged_customer_hierarchy({"litellm_params": {bucket: {}}}, None) is None
    assert charged_customer_hierarchy({"litellm_params": {bucket: {CUSTOMER_USAGE_METADATA_KEY: "{"}}}, None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "metadata", "on_ledger", "queue_customer"),
    [
        ({}, _PLAIN_METADATA, False, None),
        ({}, {**_PLAIN_METADATA, CUSTOMER_USAGE_METADATA_KEY: _STAMP}, True, None),
        ({"use_spend_logs_ledger": True}, _PLAIN_METADATA, True, None),
        ({"use_spend_logs_ledger": False}, _PLAIN_METADATA, False, None),
        ({"use_spend_logs_ledger": False}, {**_PLAIN_METADATA, CUSTOMER_USAGE_METADATA_KEY: _STAMP}, True, None),
    ],
)
async def test_a_request_is_charged_by_exactly_one_of_the_ledger_and_the_spend_queues(
    monkeypatch: pytest.MonkeyPatch,
    settings: Mapping[str, object],
    metadata: Mapping[str, object],
    on_ledger: bool,
    queue_customer: CustomerHierarchyIds | None,
) -> None:
    from litellm.proxy import proxy_server

    prisma: Final = MagicMock()
    prisma.spend_log_transactions = []
    prisma.get_request_status.return_value = "success"
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", dict(settings))
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(proxy_server, "accounting_window_keys", AsyncMock(return_value=()))
    monkeypatch.setattr(proxy_server, "customer_accounting_counters", AsyncMock(return_value=()))
    writer: Final = DBSpendUpdateWriter()
    queue_charge: Final = AsyncMock()
    writer._batch_database_updates = queue_charge  # pyright: ignore[reportPrivateUsage]  # the queue charge is the observed seam
    now: Final = datetime(2026, 11, 2, tzinfo=timezone.utc)
    kwargs: Final = {
        "model": "ledger-test",
        "call_type": "acompletion",
        "litellm_call_id": "request-1",
        "litellm_params": {"metadata": dict(metadata)},
    }

    await writer.update_database(
        token="key",
        user_id="user",
        team_id=None,
        org_id=None,
        end_user_id=None,
        kwargs=kwargs,
        completion_response=None,
        start_time=now,
        end_time=now,
        response_cost=0.25,
    )
    await drain_logging_tasks()

    (row,) = prisma.spend_log_transactions
    assert ("accounting_delivery_id" in row, queue_charge.await_count) == ((True, 0) if on_ledger else (False, 1))
    assert kwargs["accounting_ledger"] is on_ledger
    assert writer.stored_a_delivery is on_ledger
    if not on_ledger:
        assert queue_charge.await_args.kwargs["customer_hierarchy"] == queue_customer
