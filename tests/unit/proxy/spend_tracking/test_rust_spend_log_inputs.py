from typing import Final

import pytest

from litellm.integrations.custom_logger_v2.field_sources import HookArgs
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.db.db_spend_update_writer import SUCCESS_LOG_WRITES_THE_SPEND_ROW_KEY
from litellm.proxy.spend_tracking.rust_spend_log_inputs import spend_log_failure_input


@pytest.mark.parametrize(
    ("success_log_writes_the_row", "cost_left_for_the_failure", "writes_a_failure_row"),
    [(True, 0.0, False), (True, 0.25, True), (False, 0.0, True)],
)
def test_a_rejected_call_the_success_log_bills_writes_no_zero_cost_failure_row(
    success_log_writes_the_row: bool, cost_left_for_the_failure: float, writes_a_failure_row: bool
) -> None:
    request: Final = {
        "model": "gpt-4",
        "litellm_call_id": "rejected-call",
        "metadata": {},
        "standard_logging_object": {
            "id": "chatcmpl-rejected",
            "cost_finalized": True,
            "response_cost": cost_left_for_the_failure,
        },
        **({SUCCESS_LOG_WRITES_THE_SPEND_ROW_KEY: True} if success_log_writes_the_row else {}),
    }
    call: Final = spend_log_failure_input(
        HookArgs(
            auth=UserAPIKeyAuth(api_key="rejected-key", request_route="/v1/chat/completions"),
            request=request,
            result=ProxyException(message="too large", type="bad_request_error", param=None, code=400),
        )
    )
    assert call is not None
    assert (call.document["track"], len(call.rows)) == (writes_a_failure_row, int(writes_a_failure_row)), (
        "spend rows are first write wins per request id, so a $0 failure row would hide the cost the success log bills"
    )
