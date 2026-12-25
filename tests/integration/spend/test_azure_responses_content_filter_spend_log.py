import json
from typing import Final

import pytest
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

ROW_SECONDS: Final = 70
AZURE_CONTENT_FILTER_MESSAGE: Final = (
    "The response was filtered due to the prompt triggering Azure OpenAI's content management policy. "
    "Please modify your prompt and retry. To learn more about our content filtering policies please read "
    "our documentation: https://go.microsoft.com/fwlink/?linkid=2198766"
)


def _azure_content_filter_reply(request: Request) -> Reply:
    assert "/openai/responses" in request.target or "/openai/v1/responses" in request.target, request.target
    payload: Final[dict[str, JsonValue]] = {
        "error": {
            "message": AZURE_CONTENT_FILTER_MESSAGE,
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "content_filter",
            "status": 400,
            "innererror": {
                "code": "ContentFiltered",
                "content_filter_result": {
                    "hate": {"filtered": False, "severity": "safe"},
                    "jailbreak": {"filtered": True, "detected": True},
                },
            },
            "content_filters": [
                {
                    "filtered": True,
                    "content_filter_results": {
                        "jailbreak": {"filtered": True, "detected": True},
                    },
                }
            ],
        }
    }
    return Reply(
        status=400,
        body=json.dumps(payload).encode(),
        headers={"apim-request-id": "azure-req-cf-12042"},
    )


def _spend_log_error_information(call_id: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            "SELECT status, metadata->'error_information' AS info FROM \"LiteLLM_SpendLogs\" WHERE request_id=%s",
            (call_id,),
        ),
        lambda values: len(values) == 1,
        seconds=ROW_SECONDS,
    )
    assert rows[0]["status"] == "failure", rows
    return object_value(rows[0]["info"])


@pytest.mark.parametrize("stream", [False, True])
def test_azure_responses_content_filter_details_persisted_in_spend_logs(gateway: Gateway, stream: bool) -> None:
    with wire_server(_azure_content_filter_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="azure/gpt-4.1-mini",
            api_base=wire.url,
            api_key="synthetic-key",
            api_version="2025-04-01-preview",
        )
        key: Final = scenario.key(models=[model])
        response: Final = gateway.request(
            "POST",
            "/v1/responses",
            {"model": model, "input": "trigger azure content filter", "stream": stream},
            key=key,
        )
        assert response.status_code == 400, response.text

        body: Final = JSON_OBJECT.validate_json(response.content)
        client_error: Final = object_value(body["error"])
        client_provider_fields: Final = object_value(client_error["provider_specific_fields"])
        assert client_provider_fields["innererror"] == {
            "code": "ContentFiltered",
            "content_filter_result": {
                "hate": {"filtered": False, "severity": "safe"},
                "jailbreak": {"filtered": True, "detected": True},
            },
        }, client_provider_fields
        azure_error: Final = object_value(client_provider_fields["azure_error"])
        assert azure_error["content_filters"] == [
            {
                "filtered": True,
                "content_filter_results": {
                    "jailbreak": {"filtered": True, "detected": True},
                },
            }
        ], azure_error

        call_id: Final = response.headers["x-litellm-call-id"]
        error_info: Final = _spend_log_error_information(call_id)
        assert "provider_specific_fields" in error_info, error_info
        logged_fields: Final = object_value(error_info["provider_specific_fields"])
        assert logged_fields == client_provider_fields, (logged_fields, client_provider_fields)
