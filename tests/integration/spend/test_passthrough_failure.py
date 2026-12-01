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
@pytest.mark.parametrize(
    ("scenario", "expected_blocks"),
    [
        ("post-call", 1),
        ("copied-post-call", 1),
        ("copied-http-post-call", 1),
        ("split-post-call", 2),
        ("raw-pre-call", 1),
        ("reload-raw-pre-call", 1),
        ("reload-split-raw-pre-call", 2),
        ("reload-tuple-raw-pre-call", 1),
        ("reload-annotated-copied-raw-pre-call", 1),
        ("reload-annotated-rebuilt-raw-pre-call", 1),
        ("independent-response-raw-pre-call", 2),
        ("reversed-annotated-rebuilt-raw-pre-call", 2),
        ("reload-reversed-annotated-rebuilt-raw-pre-call", 2),
        ("copied-http-pre-call", 1),
        ("copied-http-pre-call-tuple", 1),
        ("copied-raw-pre-call", 1),
        ("split-raw-pre-call", 2),
        ("repeated-copied-raw-pre-call", 2),
        ("rewritten-pre-call", 1),
    ],
)
def test_passthrough_guardrail_block_counts_with_failure_logs_disabled(
    gateway: Gateway, tmp_path: Path, scenario: str, expected_blocks: int
) -> None:
    (tmp_path / "blocking_guardrail.py").write_text(
        """
import json
from copy import deepcopy

from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server


class EnableErrorLogs(CustomLogger):
    async def async_post_call_failure_hook(self, request_data, **kwargs):
        proxy_server.general_settings.apply_db_row("general_settings", {"disable_error_logs": False})


enable_error_logs = EnableErrorLogs()


class RewriteGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return {**data, "metadata": {**data["metadata"], "rewritten": True}}


class BlockingGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if data["search"].startswith("reload-"):
            proxy_server.general_settings.apply_db_row("general_settings", {"disable_error_logs": True})
        if data["search"] == "rewritten-pre-call":
            assert data["metadata"]["rewritten"]
        if data["search"] == "copied-http-pre-call":
            self.block_copied_request_with_http_error(data)
        if data["search"] == "copied-http-pre-call-tuple":
            self.block_with_tuple_metadata(data)
        if data["search"].endswith("split-raw-pre-call"):
            copy = {**data, "metadata": deepcopy(data["metadata"])}
            self.record_block(data)
            data = copy
        self.block(data)

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        if response.get("result") != "restricted-result":
            return response
        if data["search"] == "copied-post-call":
            data = {**data, "metadata": deepcopy(data["metadata"])}
        if data["search"] == "copied-http-post-call":
            self.block_copied_request_with_http_error(data)
        if data["search"] == "split-post-call":
            copy = {**data, "metadata": deepcopy(data["metadata"])}
            self.record_block(data)
            data = copy
        self.block(data)

    def record_block(self, data, response=None):
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=response or {},
            request_data=data,
            guardrail_status="guardrail_intervened",
        )

    def block_copied_request_with_http_error(self, data):
        self.record_block({**data, "metadata": deepcopy(data["metadata"])})
        raise HTTPException(status_code=400, detail="Response blocked by policy.")

    def block_with_tuple_metadata(self, data):
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={},
            request_data={**data, "metadata": deepcopy(data["metadata"])},
            guardrail_status="success",
        )
        data["metadata"]["standard_logging_guardrail_information"] = (
            {"guardrail_name": self.guardrail_name, "guardrail_status": "guardrail_intervened"},
        )
        raise HTTPException(status_code=400, detail="Response blocked by policy.")

    def block(self, data):
        reverse_verdicts = "reversed-annotated-rebuilt" in data["search"]
        responses_differ = data["search"] == "independent-response-raw-pre-call"
        response = {"check": "first"} if responses_differ or "annotated" in data["search"] else {}
        for _ in range(2 if data["search"] == "repeated-copied-raw-pre-call" else 1):
            self.record_block(data, response)
        if reverse_verdicts:
            self.record_block(data, {**response, "detail": "second verdict"})
        if "copied-raw" in data["search"]:
            data = {**data, "metadata": deepcopy(data["metadata"])}
        key = "standard_logging_guardrail_information"
        if "rebuilt-raw" in data["search"]:
            data = {**data, "metadata": {**data["metadata"], key: json.loads(json.dumps(data["metadata"][key]))}}
        if responses_differ:
            metadata = data["metadata"]
            second = {**metadata[key][0], "guardrail_response": {"check": "second"}}
            data = {**data, "metadata": {**metadata, key: [second]}}
        evaluations = data["metadata"][key]
        if reverse_verdicts:
            for index, evaluation in enumerate(evaluations):
                evaluation["guardrail_response"][f"annotation-{index}"] = "reviewed"
            evaluations.reverse()
        elif "annotated" in data["search"]:
            evaluations[-1]["guardrail_response"] = {**evaluations[-1]["guardrail_response"], "annotation": "reviewed"}
        if "tuple-raw" in data["search"]:
            data["metadata"]["standard_logging_guardrail_information"] = tuple(evaluations)
        self.raise_passthrough_exception(
            violation_message="Response blocked by policy.",
            request_data=data,
        )
"""
    )
    guardrail_names: Final = ["rewrite", "search-review"] if scenario == "rewritten-pre-call" else ["search-review"]
    post_call: Final = scenario.endswith("post-call")
    reload_error_logs: Final = scenario.startswith("reload-")

    with wire_server(lambda _: Reply(body=b'{"result":"restricted-result"}')) as provider:
        config: Final = tmp_path / "guardrail-passthrough.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        **({} if reload_error_logs else {"disable_error_logs": True}),
                        "proxy_batch_write_at": 1,
                        "pass_through_endpoints": [
                            {
                                "path": "/moderated-search",
                                "target": provider.url,
                                "guardrails": guardrail_names,
                            }
                        ],
                    },
                    **(
                        {"litellm_settings": {"callbacks": ["blocking_guardrail.enable_error_logs"]}}
                        if reload_error_logs
                        else {}
                    ),
                    "guardrails": [
                        {
                            "guardrail_name": "rewrite",
                            "litellm_params": {
                                "guardrail": "blocking_guardrail.RewriteGuardrail",
                                "mode": "pre_call",
                            },
                        },
                        {
                            "guardrail_name": "search-review",
                            "litellm_params": {
                                "guardrail": "blocking_guardrail.BlockingGuardrail",
                                "mode": "post_call" if post_call else "pre_call",
                                "scan_raw_request": scenario.endswith("raw-pre-call"),
                            },
                        },
                    ],
                }
            )
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as candidate:
            response: Final = candidate.request("POST", "/moderated-search", {"search": scenario})
            assert response.status_code == (400 if scenario.startswith("copied-http-") else 200), response.text
            assert "Response blocked by policy." in response.text, response.text
            today: Final = datetime.now(timezone.utc).date()
            window: Final = {
                "start_date": (today - timedelta(days=1)).isoformat(),
                "end_date": (today + timedelta(days=1)).isoformat(),
            }
            overview: Final = eventually(
                lambda: candidate.get("/guardrails/usage/overview", window),
                lambda data: data["totalBlocked"] >= expected_blocks,
                seconds=35,
                return_last_on_timeout=True,
            )
            expected_passes: Final = int(scenario == "copied-http-pre-call-tuple")
            expected_evaluations: Final = expected_blocks + expected_passes
            assert (overview["totalRequests"], overview["totalBlocked"], overview["passRate"]) == (
                expected_evaluations,
                expected_blocks,
                round(100 * expected_passes / expected_evaluations, 1),
            ), overview
            failure_rows: Final = read_rows(
                'SELECT status FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
                (response.headers["x-litellm-call-id"],),
                database_url=candidate.database_url,
            )
            assert failure_rows == ([{"status": "failure"}] if reload_error_logs else [])
        assert len(provider.drain()) == int(post_call)
