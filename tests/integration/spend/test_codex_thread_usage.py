import json
import uuid
from hashlib import sha256
from typing import Final

from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server

PROVIDER_KEY: Final = "synthetic-codex-thread-usage-key"


def _responses_payload(response_id: str, input_tokens: int, output_tokens: int) -> bytes:
    return json.dumps(
        {
            "id": response_id,
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "background": False,
            "store": False,
            "error": None,
            "incomplete_details": None,
            "model": "gpt-4o-mini",
            "output": [
                {
                    "id": f"msg_{response_id}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "temperature": 1.0,
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "truncation": "disabled",
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "metadata": {},
        }
    ).encode()


def test_codex_thread_usage_isolates_spend_across_keys_sharing_thread_id(gateway: Gateway) -> None:
    shared_thread: Final = f"codex-shared-{uuid.uuid4().hex}"
    input_rate: Final = 0.001
    output_rate: Final = 0.002
    reply_a: Final = _responses_payload(f"resp_a_{uuid.uuid4().hex}", input_tokens=10, output_tokens=5)
    reply_b: Final = _responses_payload(f"resp_b_{uuid.uuid4().hex}", input_tokens=40, output_tokens=20)
    forwarded_bodies: list[dict[str, object]] = []

    def respond(request: Request) -> Reply:
        if not request.body:
            return Reply(body=b"{}")
        parsed: dict[str, object] = json.loads(request.body.decode())
        forwarded_bodies.append(parsed)
        body = reply_a if parsed.get("input") == "turn for key a" else reply_b
        return Reply(body=body)

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/gpt-4o-mini",
            api_base=f"{wire.url}/v1",
            api_key=PROVIDER_KEY,
            input_cost_per_token=input_rate,
            output_cost_per_token=output_rate,
        )
        key_a: Final = scenario.key()
        key_b: Final = scenario.key()
        key_c: Final = scenario.key()
        digest_a: Final = sha256(key_a.encode()).hexdigest()
        digest_b: Final = sha256(key_b.encode()).hexdigest()

        resp_a: Final = gateway.client.post(
            "/v1/responses",
            headers={"Authorization": f"Bearer {key_a}"},
            json={
                "model": model,
                "input": "turn for key a",
                "client_metadata": {"thread_id": shared_thread, "session_id": shared_thread},
            },
        )
        assert resp_a.status_code == 200, resp_a.text

        resp_b: Final = gateway.client.post(
            "/v1/responses",
            headers={"Authorization": f"Bearer {key_b}"},
            json={
                "model": model,
                "input": "turn for key b",
                "client_metadata": {"thread_id": shared_thread, "session_id": shared_thread},
            },
        )
        assert resp_b.status_code == 200, resp_b.text
        assert len(forwarded_bodies) == 2
        assert all("client_metadata" not in body for body in forwarded_bodies)

        eventually(
            lambda: read_rows(
                'SELECT api_key, spend FROM "LiteLLM_SpendLogs" WHERE session_id=%s',
                (shared_thread,),
            ),
            lambda rows: {str(row["api_key"]) for row in rows} >= {digest_a, digest_b},
            seconds=70,
        )

        expected_a_micros: Final = round((10 * input_rate + 5 * output_rate) * 1_000_000)
        expected_b_micros: Final = round((40 * input_rate + 20 * output_rate) * 1_000_000)
        assert expected_a_micros != expected_b_micros

        query_a: Final = gateway.client.post(
            "/wham/usage/thread_usage/query",
            headers={"Authorization": f"Bearer {key_a}"},
            json={"thread_ids": [shared_thread]},
        )
        assert query_a.status_code == 200, query_a.text
        assert query_a.json() == {
            "items": [
                {
                    "thread_id": shared_thread,
                    "estimated_usage_credits_micros": expected_a_micros,
                    "estimated_usage_usd_micros": expected_a_micros,
                }
            ]
        }, query_a.text

        query_b: Final = gateway.client.post(
            "/api/codex/usage/thread_usage/query",
            headers={"Authorization": f"Bearer {key_b}"},
            json={"thread_ids": [shared_thread]},
        )
        assert query_b.status_code == 200, query_b.text
        assert query_b.json() == {
            "items": [
                {
                    "thread_id": shared_thread,
                    "estimated_usage_credits_micros": expected_b_micros,
                    "estimated_usage_usd_micros": expected_b_micros,
                }
            ]
        }, query_b.text

        query_c: Final = gateway.client.post(
            "/wham/usage/thread_usage/query",
            headers={"Authorization": f"Bearer {key_c}"},
            json={"thread_ids": [shared_thread]},
        )
        assert query_c.status_code == 200, query_c.text
        assert query_c.json() == {"items": []}, query_c.text
