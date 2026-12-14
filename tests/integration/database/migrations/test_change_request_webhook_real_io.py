import asyncio
import hmac
import json
import ssl
import subprocess
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import psycopg
import pytest
from aiohttp import web
from psycopg.rows import TupleRow
from pydantic import TypeAdapter

from litellm.proxy.change_request_webhooks import ChangeRequestWebhook, WebhookOutcome
from litellm.proxy.change_requests import (
    AppliedChange,
    ChangeRequestWorkflow,
    PreparedRevision,
    RequestRef,
    ReviewDecision,
    ReviewedChange,
    Submission,
    Submitter,
    WorkflowState,
    WorkflowTransaction,
)
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.integration.database.migrations.test_change_request_storage_real_io import (
    insert_pending_change_request,
    shipping_database,
    stage_change_requests,
)

webhook_database: Final = shipping_database


@dataclass
class _ReceiverScript:
    status: int | None = 503


async def _publish_agent(tx: WorkflowTransaction, reviewed: ReviewedChange) -> AppliedChange:
    assert reviewed.revision.proposal == {"internal": "private proposal"}
    await tx.execute_raw(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, updated_at)
           VALUES ('webhook-agent', 'webhook-agent', '{}', 'reviewer', 'reviewer', CURRENT_TIMESTAMP)"""
    )
    await tx.execute_raw(
        """INSERT INTO "LiteLLM_AuditLog" (id, action, table_name, object_id)
           VALUES ('applied-audit', 'create', 'LiteLLM_AgentsTable', 'webhook-agent')"""
    )
    return AppliedChange(resource_id="webhook-agent", audit_id="applied-audit")


@pytest.mark.asyncio
async def test_committed_webhooks_keep_their_identity_across_worker_crashes_and_replay(
    webhook_database: psycopg.Connection[TupleRow],
    tmp_path: Path,
) -> None:
    from prisma.errors import RawQueryError

    certificate: Final = tmp_path / "receiver.pem"
    private_key: Final = tmp_path / "tls.pem"
    subprocess.run(
        (
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
            "-out",
            str(certificate),
            "-keyout",
            str(private_key),
        ),
        capture_output=True,
        check=True,
    )
    server_tls: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_tls.load_cert_chain(certificate, private_key)
    client_tls: Final = ssl.create_default_context(cafile=str(certificate))
    secret: Final = b"webhook signing test material"
    request_id: Final = uuid4()
    rejected_event: Final = uuid4()
    seen: Final = list[tuple[bytes, str, str, str]]()
    observations: Final = list[tuple[WebhookOutcome, float]]()
    script: Final = _ReceiverScript()
    release_first: Final = asyncio.Event()
    first_received: Final = asyncio.Event()
    deadline_received: Final = asyncio.Event()
    release_deadline: Final = asyncio.Event()

    async def receiver(request: web.Request) -> web.Response:
        assert "Cookie" not in request.headers
        status: Final = script.status
        if status is None:
            deadline_received.set()
            await release_deadline.wait()
            return web.Response()
        seen.append(
            (
                await request.read(),
                request.headers["X-LiteLLM-Event-ID"],
                request.headers["X-LiteLLM-Timestamp"],
                request.headers["X-LiteLLM-Signature"],
            )
        )
        if len(seen) == 1:
            first_received.set()
            await release_first.wait()
        if status == 201:
            db.execute('UPDATE "LiteLLM_ChangeRequestOutbox" SET lease_id = NULL, available_at = statement_timestamp()')
        return web.Response(
            status=status,
            headers={"Location": "/should-not-follow", "Set-Cookie": "not-for-webhooks=test"},
        )

    app: Final = web.Application()
    app.router.add_post("/events", receiver)
    app.router.add_post("/should-not-follow", receiver)
    runner: Final = web.AppRunner(app)
    await runner.setup()
    db: Final = webhook_database
    stage_change_requests(db)
    db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("team-a",))
    insert_event: Final = """
        INSERT INTO "LiteLLM_ChangeRequestOutbox" (event_id, request_id, revision, event_type, payload)
        VALUES (%s, %s, 1, 'rejected', '{"secret": "private input", "nested": {"note": "internal note"}}')
    """
    make_ready: Final = """
        UPDATE "LiteLLM_ChangeRequestOutbox" SET available_at = statement_timestamp() WHERE event_id = %s
    """
    with db.transaction():
        insert_pending_change_request(db, request_id, "author")
        db.execute(
            """
            UPDATE "LiteLLM_ChangeRequest"
            SET status = 'rejected', decided_by = 'reviewer', decided_at = statement_timestamp()
            WHERE request_id = %s
            """,
            (request_id,),
        )

    try:
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_tls).start()
        addresses: Final = TypeAdapter(tuple[tuple[str, int]]).validate_python(runner.addresses)
        port: Final = addresses[0][1]
        url: Final = httpx.URL(f"https://localhost:{port}/events")
        async with connected_proxy_prisma() as primary, connected_proxy_prisma() as peer, AsyncExitStack() as clients:
            worker: Final = await clients.enter_async_context(
                ChangeRequestWebhook.from_prisma(
                    primary.writer_db,
                    url,
                    secret,
                    lambda outcome, lag: observations.append((outcome, lag)),
                    client_tls,
                )
            )
            second: Final = await clients.enter_async_context(
                ChangeRequestWebhook.from_prisma(
                    peer.writer_db,
                    url,
                    secret,
                    lambda outcome, lag: observations.append((outcome, lag)),
                    client_tls,
                )
            )
            with db.transaction(force_rollback=True):
                db.execute(insert_event, (rejected_event, request_id))
                assert await worker.deliver_one() is False
            assert await worker.deliver_one() is False
            db.execute(insert_event, (rejected_event, request_id))

            delivery: Final = asyncio.create_task(worker.deliver_one())
            try:
                await asyncio.wait_for(first_received.wait(), timeout=4)
                assert await second.deliver_one() is False
                assert await second.replay(rejected_event) is False
                delivery.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await delivery
            finally:
                release_first.set()
                if not delivery.done():
                    delivery.cancel()
                    await asyncio.gather(delivery, return_exceptions=True)

            for receiver_status in (429, 408, 503, 503):
                script.status = receiver_status
                db.execute(make_ready, (rejected_event,))
                assert await second.deliver_one() is True
                assert await worker.deliver_one() is False
            assert [outcome for outcome, _ in observations] == (
                [WebhookOutcome.RETRY_SCHEDULED] * 3 + [WebhookOutcome.EXHAUSTED]
            )
            assert await worker.replay(rejected_event) is True
            assert await second.replay(rejected_event) is False

            script.status = 307
            assert await worker.deliver_one() is True
            assert len(seen) == 6
            assert db.execute(
                'SELECT delivery_attempts, exhausted_at IS NOT NULL FROM "LiteLLM_ChangeRequestOutbox"'
            ).fetchone() == (1, True)
            assert await worker.replay(rejected_event) is True

            script.status = None
            try:
                assert await asyncio.wait_for(worker.deliver_one(), timeout=15) is True
                assert deadline_received.is_set()
            finally:
                release_deadline.set()
            assert await worker.deliver_one() is False
            script.status = 403
            db.execute(make_ready, (rejected_event,))
            assert await worker.deliver_one() is True
            assert await worker.replay(rejected_event) is True

            db.execute(
                """
                UPDATE "LiteLLM_ChangeRequestOutbox"
                SET delivery_attempts = 5, lease_id = %s, available_at = statement_timestamp() + interval '30 seconds'
                WHERE event_id = %s
                """,
                (uuid4(), rejected_event),
            )
            assert await worker.deliver_one() is False
            assert await second.replay(rejected_event) is False
            db.execute(make_ready, (rejected_event,))
            assert await worker.deliver_one() is True
            assert await second.deliver_one() is False
            assert db.execute(
                'SELECT delivery_attempts, lease_id, exhausted_at IS NOT NULL FROM "LiteLLM_ChangeRequestOutbox"'
            ).fetchone() == (5, None, True)
            assert await second.replay(rejected_event) is True

            script.status = 201
            assert await worker.deliver_one() is True
            assert db.execute(
                'SELECT delivery_attempts, delivered_at FROM "LiteLLM_ChangeRequestOutbox"'
            ).fetchone() == (1, None)

            script.status = 204
            assert await second.deliver_one() is True
            assert await worker.deliver_one() is False
            assert await worker.replay(rejected_event) is False

            workflow: Final = ChangeRequestWorkflow(primary)
            submission: Final = Submission(
                team_id="team-a",
                actor=Submitter(kind="user", id="second-author"),
                idempotency_key="webhook-workflow",
                resource_type="agent",
                operation="create",
                revision=PreparedRevision(proposal={"internal": "private proposal"}, review_snapshot={}),
            )
            submitted: Final = await workflow.submit(submission)
            assert isinstance(submitted, WorkflowState), submitted
            assert await workflow.submit(submission) == submitted
            assert await second.deliver_one() is True
            ref: Final = RequestRef(team_id="team-a", request_id=submitted.request_id, revision=1)
            decision: Final = ReviewDecision(user_id="reviewer", note="internal review note")
            db.execute(
                """ALTER TABLE "LiteLLM_ChangeRequestOutbox"
                   ADD CONSTRAINT deny_applied_event CHECK (event_type <> 'applied')"""
            )
            with pytest.raises(RawQueryError, match="deny_applied_event"):
                await workflow.approve(ref, decision, _publish_agent)
            assert await second.deliver_one() is False
            assert await workflow.read(ref.team_id, ref.request_id) == submitted
            assert db.execute("""SELECT id FROM "LiteLLM_AuditLog" WHERE id = 'applied-audit'""").fetchall() == []
            assert (
                db.execute("""SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = 'webhook-agent'""").fetchall()
                == []
            )
            db.execute('ALTER TABLE "LiteLLM_ChangeRequestOutbox" DROP CONSTRAINT deny_applied_event')
            applied: Final = await workflow.approve(ref, decision, _publish_agent)
            assert isinstance(applied, WorkflowState), applied
            assert applied.status == "applied"
            assert await worker.deliver_one() is True
            assert await second.deliver_one() is False
    finally:
        await runner.cleanup()

    assert [outcome for outcome, _ in observations[4:]] == [
        WebhookOutcome.EXHAUSTED,
        WebhookOutcome.RETRY_SCHEDULED,
        WebhookOutcome.EXHAUSTED,
        WebhookOutcome.EXHAUSTED,
        WebhookOutcome.LEASE_LOST,
        WebhookOutcome.DELIVERED,
        WebhookOutcome.DELIVERED,
        WebhookOutcome.DELIVERED,
    ]
    assert all(lag >= 0 for _, lag in observations)
    producer_ids: Final = dict(
        db.execute(
            """SELECT event_type, event_id::text FROM "LiteLLM_ChangeRequestOutbox" WHERE request_id = %s""",
            (submitted.request_id,),
        ).fetchall()
    )
    assert [event_id for _, event_id, _, _ in seen] == [
        *([str(rejected_event)] * 9),
        producer_ids["submitted"],
        producer_ids["applied"],
    ]
    expected_event: Final = {
        str(rejected_event): (request_id, "rejected"),
        producer_ids["submitted"]: (submitted.request_id, "submitted"),
        producer_ids["applied"]: (submitted.request_id, "applied"),
    }
    for body, event_id, timestamp, signature in seen:
        expected_request, expected_type = expected_event[event_id]
        assert json.loads(body) == {
            "event_id": event_id,
            "request_id": str(expected_request),
            "revision": 1,
            "event_type": expected_type,
        }
        assert signature == f"sha256={hmac.digest(secret, timestamp.encode() + b'.' + body, 'sha256').hex()}"
    assert db.execute(
        'SELECT status, decided_by, audit_id FROM "LiteLLM_ChangeRequest" ORDER BY status'
    ).fetchall() == [("applied", "reviewer", "applied-audit"), ("rejected", "reviewer", None)]
    assert db.execute("""SELECT object_id FROM "LiteLLM_AuditLog" WHERE id = 'applied-audit'""").fetchone() == (
        "webhook-agent",
    )
