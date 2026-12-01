import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
import yaml

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.database import read_rows
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server


@pytest.mark.timeout(180)
def test_config_pass_through_endpoint_failure_writes_a_spend_row(gateway: Gateway, tmp_path: Path) -> None:
    def respond(request: Request) -> Reply:
        assert request.target == "/"
        assert json.loads(request.body) == {"search": "hello"}
        return Reply(status=500, body=json.dumps({"error": "upstream search failure"}).encode())

    with wire_server(respond) as wire:
        config: Final = tmp_path / "proxy_config.yaml"
        config.write_text(
            "model_list: []\n"
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
            "  disable_spend_logs: false\n"
            "  proxy_batch_write_at: 1\n"
            "  pass_through_endpoints:\n"
            "    - path: /azure-search\n"
            f"      target: {wire.url}\n"
            "      headers:\n"
            "        Authorization: Bearer synthetic-search-key\n"
            "router_settings:\n"
            "  disable_cooldowns: true\n"
        )
        with owned_proxy(gateway, tmp_path, {}, config=config) as candidate:
            response: Final = candidate.request("POST", "/azure-search", {"search": "hello"})
            assert response.status_code == 500, response.text
            call_id: Final = response.headers["x-litellm-call-id"]
            rows: Final = eventually(
                lambda: read_rows(
                    'SELECT status, call_type, api_base, spend FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                    (call_id,),
                    database_url=candidate.database_url,
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
            assert rows[0]["status"] == "failure", rows
            assert rows[0]["call_type"] == "pass_through_endpoint", rows
            assert "127.0.0.1" in rows[0]["api_base"], rows
        assert [(request.method, request.target) for request in wire.drain()] == [("POST", "/")]


@pytest.mark.timeout(180)
def test_passthrough_guardrail_block_counts_with_failure_logs_disabled(gateway: Gateway, tmp_path: Path) -> None:
    (tmp_path / "output_guardrail.py").write_text(
        """
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail


class OutputGuardrail(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        if response.get("result") != "restricted-result":
            return response
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={},
            request_data=data,
            guardrail_status="guardrail_intervened",
        )
        raise ModifyResponseException(
            message="Response blocked by policy.",
            model="search",
            request_data=data,
            guardrail_name=self.guardrail_name,
        )
"""
    )

    with wire_server(lambda _: Reply(body=b'{"result":"restricted-result"}')) as provider:
        config: Final = tmp_path / "guardrail-passthrough.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_error_logs": True,
                        "proxy_batch_write_at": 1,
                        "pass_through_endpoints": [
                            {
                                "path": "/moderated-search",
                                "target": provider.url,
                                "guardrails": ["output-review"],
                            }
                        ],
                    },
                    "guardrails": [
                        {
                            "guardrail_name": "output-review",
                            "litellm_params": {
                                "guardrail": "output_guardrail.OutputGuardrail",
                                "mode": "post_call",
                            },
                        }
                    ],
                }
            )
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as candidate:
            response: Final = candidate.request("POST", "/moderated-search", {"search": "hello"})
            assert response.status_code == 200, response.text
            assert response.json().get("error", {}).get("guardrail_name") == "output-review", response.text
            today: Final = datetime.now(timezone.utc).date()
            window: Final = {
                "start_date": (today - timedelta(days=1)).isoformat(),
                "end_date": (today + timedelta(days=1)).isoformat(),
            }
            overview: Final = eventually(
                lambda: candidate.get("/guardrails/usage/overview", window),
                lambda data: data["totalBlocked"] == 1,
                seconds=35,
                return_last_on_timeout=True,
            )
            assert (overview["totalRequests"], overview["totalBlocked"], overview["passRate"]) == (1, 1, 0), overview
            failure_rows: Final = read_rows(
                'SELECT status FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
                (response.headers["x-litellm-call-id"],),
                database_url=candidate.database_url,
            )
            assert failure_rows == []
        assert len(provider.drain()) == 1
