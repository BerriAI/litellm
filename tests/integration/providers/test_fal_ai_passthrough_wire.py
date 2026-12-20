import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Final

import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows, write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_MODEL: Final = "fal-ai/trellis-2"
_REQUEST_BODY: Final = {"image_url": "https://example.com/in.png", "resolution": 1536}
_UPSTREAM_BODY: Final = {
    "model_glb": {
        "url": "https://fal.media/model.glb",
        "content_type": "model/gltf-binary",
        "file_name": "model.glb",
        "file_size": 123,
    }
}
_EXPECTED_SPEND: Final = 0.35


@pytest.mark.parametrize(
    "settle_by", ("poll", "poll_after_status_404", "poll_after_result_404", "concurrent_reads", "retry_after_failed_write")
)
def test_billable_units_settle_once_to_the_submitting_key(gateway: Gateway, tmp_path: Path, settle_by: str) -> None:
    model: Final = "kandinsky/image-sr/v2"
    job_id: Final = str(uuid.uuid4())
    result_path: Final = f"/kandinsky/image-sr/requests/{job_id}"
    rate: Final = 0.001
    units: Final = 3
    sent_not_found: Final = Event()

    def respond(request: Request) -> Reply:
        assert request.headers["authorization"] == "Key synthetic-fal-key"
        if request.method == "POST":
            assert request.target == f"/{model}"
            assert json.loads(request.body) == _REQUEST_BODY
            return Reply(body=json.dumps({"request_id": job_id, "status": "IN_QUEUE"}).encode())
        if request.target == f"{result_path}/status":
            if settle_by == "poll_after_status_404" and not sent_not_found.is_set():
                sent_not_found.set()
                return Reply(status=404)
            status = "COMPLETED" if settle_by.startswith("poll") else "IN_QUEUE"
            return Reply(body=json.dumps({"status": status}).encode())
        assert request.target == result_path
        if settle_by == "poll_after_result_404" and not sent_not_found.is_set():
            sent_not_found.set()
            return Reply(status=404)
        return Reply(
            body=b'{"image":{"url":"https://example.com/result.png"}}', headers={"x-fal-billable-units": str(units)}
        )

    config: Final = tmp_path / "proxy_config.yaml"
    config.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
        "  disable_spend_logs: false\n"
        "  proxy_batch_write_at: 1\n"
    )
    with (
        wire_server(respond) as wire,
        owned_proxy(
            gateway,
            tmp_path,
            {"FAL_AI_QUEUE_API_BASE": wire.url, "FAL_AI_API_KEY": "synthetic-fal-key"},
            config=config,
            state=OwnedState.PRIVATE if settle_by == "retry_after_failed_write" else None,
        ) as candidate,
    ):
        key_response: Final = candidate.request(
            "POST",
            "/key/generate",
            {"models": [], "model_max_budget": {model: {"budget_limit": 1, "time_period": "1d"}}},
        )
        assert key_response.status_code == 200, key_response.text
        creator_key: Final = key_response.json()["key"]
        submit: Final = candidate.request("POST", f"/fal_ai/{model}", _REQUEST_BODY, key=creator_key)
        assert submit.status_code == 200, submit.text
        submit_id: Final = submit.headers["x-litellm-call-id"]
        creator_hash: Final = sha256(creator_key.encode()).hexdigest()

        def key_spend() -> list[dict[str, JsonValue]]:
            return candidate.rows(
                'SELECT spend, total_spend FROM "LiteLLM_VerificationToken" WHERE token = %s', (creator_hash,)
            )

        def costs() -> list[dict[str, JsonValue]]:
            return candidate.rows(
                'SELECT spend, api_key FROM "LiteLLM_SpendLogs" WHERE request_id IN (%s, %s) ORDER BY spend',
                (submit_id, f"{submit_id}:fal-result"),
            )

        def model_spend() -> float:
            info: Final = candidate.get("/key/info", {"key": creator_key})["info"]
            assert isinstance(info, dict)
            usage: Final = info["model_max_budget_usage"]
            assert isinstance(usage, dict)
            entry: Final = usage[model]
            assert isinstance(entry, dict)
            spend: Final = entry["current_spend"]
            assert isinstance(spend, (int, float))
            return float(spend)

        if settle_by.startswith("poll"):
            eventually(costs, lambda rows: len(rows) == 2, seconds=30)
            assert sent_not_found.is_set() == (settle_by != "poll")
        if settle_by == "retry_after_failed_write":
            assert candidate.database_url is not None
            write_rows(
                'ALTER TABLE "LiteLLM_SpendLogs" ADD CONSTRAINT qa_reject_charge CHECK (spend <= 0) NOT VALID',
                (),
                database_url=candidate.database_url,
            )
            failed_write_read: Final = candidate.request("GET", f"/fal_ai{result_path}")
            assert failed_write_read.status_code == 200, failed_write_read.text
            assert (
                candidate.rows(
                    'SELECT response_id FROM "LiteLLM_BackgroundResponseSettlement" WHERE response_id = %s',
                    (job_id,),
                )
                == []
            )
            assert key_spend() == [{"spend": 0.0, "total_spend": 0.0}]
            assert model_spend() == 0
            write_rows(
                'ALTER TABLE "LiteLLM_SpendLogs" DROP CONSTRAINT qa_reject_charge',
                (),
                database_url=candidate.database_url,
            )
        with ThreadPoolExecutor(4) as workers:
            reads: Final = tuple(workers.map(lambda _: candidate.request("GET", f"/fal_ai{result_path}"), range(4)))
        assert [read.status_code for read in reads] == [200] * 4
        assert [read.json() for read in reads] == [{"image": {"url": "https://example.com/result.png"}}] * 4
        rows: Final = eventually(costs, lambda values: len(values) == 2, seconds=30)
        assert rows == [{"spend": 0.0, "api_key": creator_hash}, {"spend": rate * units, "api_key": creator_hash}]
        assert key_spend() == [{"spend": rate * units, "total_spend": rate * units}]
        read_ids: Final = tuple(response.headers["x-litellm-call-id"] for response in reads)
        read_rows: Final = eventually(
            lambda: candidate.rows(
                'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id IN (%s, %s, %s, %s)', read_ids
            ),
            lambda values: len(values) == 4,
            seconds=30,
        )
        assert read_rows == [{"spend": 0.0}] * 4
        assert model_spend() == pytest.approx(rate * units)


def test_fal_retries_creator_registration_after_submit_returns_503(gateway: Gateway, tmp_path: Path) -> None:
    model: Final = "kandinsky/image-sr/v2"
    job_id: Final = str(uuid.uuid4())
    result_path: Final = f"/kandinsky/image-sr/requests/{job_id}"

    def respond(request: Request) -> Reply:
        if request.method == "POST":
            assert request.target == f"/{model}"
            assert json.loads(request.body) == _REQUEST_BODY
            return Reply(body=json.dumps({"request_id": job_id, "status": "IN_QUEUE"}).encode())
        if request.target == f"{result_path}/status":
            return Reply(body=b'{"status":"COMPLETED"}')
        assert request.target == result_path
        return Reply(body=b"{}", headers={"x-fal-billable-units": "3"})

    config: Final = tmp_path / "proxy_config.yaml"
    config.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
    )
    with (
        wire_server(respond) as wire,
        owned_proxy(
            gateway,
            tmp_path,
            {"FAL_AI_QUEUE_API_BASE": wire.url, "FAL_AI_API_KEY": "synthetic-fal-key"},
            config=config,
            state=OwnedState.PRIVATE,
        ) as candidate,
    ):
        assert candidate.database_url is not None
        key: Final = candidate.request("POST", "/key/generate", {"models": []})
        assert key.status_code == 200, key.text
        creator_key: Final = key.json()["key"]
        creator_hash: Final = sha256(creator_key.encode()).hexdigest()

        def key_spend() -> list[dict[str, JsonValue]]:
            return candidate.rows(
                'SELECT spend, total_spend FROM "LiteLLM_VerificationToken" WHERE token = %s', (creator_hash,)
            )

        write_rows(
            'ALTER TABLE "LiteLLM_BackgroundResponseCreator" ADD CONSTRAINT qa_reject_creator CHECK (false) NOT VALID',
            (),
            database_url=candidate.database_url,
        )
        submit: Final = candidate.request("POST", f"/fal_ai/{model}", _REQUEST_BODY, key=creator_key)
        assert submit.status_code == 503, submit.text
        assert job_id in submit.text
        assert key_spend() == [{"spend": 0.0, "total_spend": 0.0}]
        write_rows(
            'ALTER TABLE "LiteLLM_BackgroundResponseCreator" DROP CONSTRAINT qa_reject_creator',
            (),
            database_url=candidate.database_url,
        )
        charged: Final = [{"spend": 0.003, "total_spend": 0.003}]
        assert eventually(key_spend, lambda rows: rows == charged, seconds=30) == charged
        assert candidate.request("GET", f"/fal_ai{result_path}").status_code == 200
        assert key_spend() == charged


@pytest.mark.covers("other.provider_wire.fal_ai.passthrough_queue_submit_charges_and_polls_do_not")
def test_fal_queue_submit_charges_and_polls_pass_through_free(gateway: Gateway, tmp_path) -> None:
    def respond(request: Request) -> Reply:
        assert request.headers["authorization"] == "Key synthetic-fal-key"
        if request.method == "POST":
            assert request.target == f"/{_MODEL}"
            assert json.loads(request.body) == _REQUEST_BODY
            return Reply(body=json.dumps({"request_id": "req-1", "status": "IN_QUEUE"}).encode())
        if request.target == f"/{_MODEL}/requests/req-1/status":
            return Reply(body=json.dumps({"status": "COMPLETED"}).encode())
        assert request.target == f"/{_MODEL}/requests/req-1"
        return Reply(body=json.dumps(_UPSTREAM_BODY).encode())

    config: Final = tmp_path / "proxy_config.yaml"
    config.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
        "  store_model_in_db: true\n"
        "  disable_spend_logs: false\n"
        "  proxy_batch_write_at: 1\n"
        "router_settings:\n"
        "  disable_cooldowns: true\n"
    )
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"FAL_AI_QUEUE_API_BASE": wire.url, "FAL_AI_API_KEY": "synthetic-fal-key"},
            config=config,
        ) as candidate:
            submit: Final = candidate.request("POST", f"/fal_ai/{_MODEL}", _REQUEST_BODY)
            assert submit.status_code == 200, submit.text
            assert json.loads(submit.content) == {"request_id": "req-1", "status": "IN_QUEUE"}
            status_response: Final = candidate.request("GET", f"/fal_ai/{_MODEL}/requests/req-1/status")
            assert status_response.status_code == 200, status_response.text
            assert json.loads(status_response.content) == {"status": "COMPLETED"}
            result_response: Final = candidate.request("GET", f"/fal_ai/{_MODEL}/requests/req-1")
            assert result_response.status_code == 200, result_response.text
            assert json.loads(result_response.content) == _UPSTREAM_BODY
            submit_spend: Final = eventually(
                lambda: read_rows(
                    'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                    (submit.headers["x-litellm-call-id"],),
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
            assert float(submit_spend[0]["spend"]) == pytest.approx(_EXPECTED_SPEND)
            poll_rows: Final = eventually(
                lambda: read_rows(
                    'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=ANY(%s)',
                    ([status_response.headers["x-litellm-call-id"], result_response.headers["x-litellm-call-id"]],),
                ),
                lambda values: len(values) == 2,
                seconds=70,
            )
            assert sorted(float(row["spend"]) for row in poll_rows) == [0.0, 0.0]
        assert [(request.method, request.target) for request in wire.drain()] == [
            ("POST", f"/{_MODEL}"),
            ("GET", f"/{_MODEL}/requests/req-1/status"),
            ("GET", f"/{_MODEL}/requests/req-1"),
        ]


@pytest.mark.covers("other.provider_wire.fal_ai.passthrough_queue_submit_rejects_unpriceable_catalog_key")
def test_fal_queue_submit_to_catalog_key_the_pricer_cannot_price_is_rejected_not_forwarded(
    gateway: Gateway, tmp_path: Path
) -> None:
    def respond(request: Request) -> Reply:
        return Reply(body=json.dumps({"request_id": "req-1", "status": "IN_QUEUE"}).encode())

    config: Final = tmp_path / "proxy_config.yaml"
    config.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
        "  store_model_in_db: true\n"
        "  disable_spend_logs: false\n"
        "  proxy_batch_write_at: 1\n"
        "router_settings:\n"
        "  disable_cooldowns: true\n"
    )
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"FAL_AI_QUEUE_API_BASE": wire.url, "FAL_AI_API_KEY": "synthetic-fal-key"},
            config=config,
        ) as candidate:
            submit: Final = candidate.request(
                "POST",
                "/fal_ai/fal-ai/moondream3-preview/query",
                {"image_url": "https://example.com/in.png", "prompt": "one word"},
            )
            assert submit.status_code == 400, submit.text
            assert "pricing" in submit.text
        assert wire.drain() == ()


@pytest.mark.covers("other.provider_wire.fal_ai.passthrough_queue_submit_prices_string_resolution_like_integer")
def test_fal_queue_submit_prices_string_resolution_like_the_integer(gateway: Gateway, tmp_path: Path) -> None:
    def respond(request: Request) -> Reply:
        assert request.headers["authorization"] == "Key synthetic-fal-key"
        return Reply(body=json.dumps({"request_id": "req-1", "status": "IN_QUEUE"}).encode())

    numeric_body: Final = {"image_url": "https://example.com/in.png", "resolution": 512}
    string_body: Final = {"image_url": "https://example.com/in.png", "resolution": "512"}
    config: Final = tmp_path / "proxy_config.yaml"
    config.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
        "  store_model_in_db: true\n"
        "  disable_spend_logs: false\n"
        "  proxy_batch_write_at: 1\n"
        "router_settings:\n"
        "  disable_cooldowns: true\n"
    )
    with wire_server(respond) as wire:
        with owned_proxy(
            gateway,
            tmp_path,
            {"FAL_AI_QUEUE_API_BASE": wire.url, "FAL_AI_API_KEY": "synthetic-fal-key"},
            config=config,
        ) as candidate:
            numeric: Final = candidate.request("POST", f"/fal_ai/{_MODEL}", numeric_body)
            assert numeric.status_code == 200, numeric.text
            assert json.loads(numeric.content) == {"request_id": "req-1", "status": "IN_QUEUE"}
            string: Final = candidate.request("POST", f"/fal_ai/{_MODEL}", string_body)
            assert string.status_code == 200, string.text
            assert json.loads(string.content) == {"request_id": "req-1", "status": "IN_QUEUE"}
            numeric_rows: Final = eventually(
                lambda: read_rows(
                    'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                    (numeric.headers["x-litellm-call-id"],),
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
            string_rows: Final = eventually(
                lambda: read_rows(
                    'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                    (string.headers["x-litellm-call-id"],),
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
            numeric_spend_value: Final = numeric_rows[0]["spend"]
            string_spend_value: Final = string_rows[0]["spend"]
            assert isinstance(numeric_spend_value, (int, float))
            assert isinstance(string_spend_value, (int, float))
            numeric_spend: Final = float(numeric_spend_value)
            string_spend: Final = float(string_spend_value)
            assert numeric_spend > 0, f"resolution 512 logged {numeric_spend} spend"
            assert string_spend > 0, f'resolution "512" logged {string_spend} spend'
            assert numeric_spend == string_spend, (
                f'resolution 512 was billed {numeric_spend} but resolution "512" was billed {string_spend}'
            )
        forwarded: Final = wire.drain()
        assert [(request.method, request.target) for request in forwarded] == [
            ("POST", f"/{_MODEL}"),
            ("POST", f"/{_MODEL}"),
        ]
        assert [json.loads(request.body) for request in forwarded] == [numeric_body, string_body]
