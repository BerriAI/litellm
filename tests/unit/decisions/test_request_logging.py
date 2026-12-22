import json
from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.decisions.call import get_decisions_provider_config, supported_decisions_providers
from litellm.decisions.request_logging import log_caller_request
from litellm.litellm_core_utils.litellm_logging import Logging


@pytest.mark.parametrize("provider", supported_decisions_providers())
def test_every_provider_request_field_is_logged_with_the_caller_request(provider: str) -> None:
    provider_fields: Final = {
        name: f"{name}-value" for name in get_decisions_provider_config("", provider).provider_request_fields
    }
    logging_obj: Final = Logging(
        model="caller-model",
        messages="placeholder",
        stream=False,
        call_type="asystemone",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="provider-fields",
        function_id="provider-fields",
    )

    log_caller_request({"litellm_logging_obj": logging_obj, **provider_fields}, {"state": "review", "questions": None})

    (message,) = logging_obj.model_call_details["messages"]
    assert json.loads(message["content"]) == {"state": "review", **provider_fields}
