import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, LiteralString, cast
from uuid import uuid4

import httpx
import psycopg
import pytest
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter
from starlette.types import Receive, Scope, Send

from litellm.proxy.agent_endpoints.governed_access import (
    AgentLookup,
    GovernedAgent,
    GovernedAgentAccess,
    UngovernedAgent,
    enforce_governed_agent_access,
)
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.types.agents import AgentResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import stop_process_group
from tests.integration._support.wire import Reply, Request, wire_server
from tests.integration.database.migrations.test_change_request_storage_real_io import (
    insert_pending_change_request,
    shipping_database,
    stage_change_requests,
)

agent_database: Final = shipping_database
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_MODEL_INFO: Final = TypeAdapter(list[dict[str, object]])


def _stage_governed_access(db: psycopg.Connection[TupleRow]) -> None:
    stage_change_requests(db)
    index: Final = Path(__file__).with_name("change_requests") / "governed_access.sql"
    db.execute(cast("LiteralString", index.read_text(encoding="utf-8")), prepare=False)


def _team_key(db: psycopg.Connection[TupleRow], label: str, team_id: str) -> UserAPIKeyAuth:
    token: Final = hash_token(label)
    db.execute(
        'INSERT INTO "LiteLLM_VerificationToken" (key_id, token, team_id) VALUES (%s, %s, %s)',
        (label, token, team_id),
    )
    caller: Final = UserAPIKeyAuth(key_id=label, token=token, team_id=team_id)
    caller.via_virtual_key = True
    return caller


@pytest.mark.asyncio
async def test_governed_agent_admission_uses_current_team_allowlist_and_config_on_each_worker(
    agent_database: psycopg.Connection[TupleRow],
) -> None:
    from prisma import Prisma
    from prisma.errors import PrismaError

    db: Final = agent_database
    _stage_governed_access(db)
    db.execute(
        """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents)
           VALUES ('owner-allowlist', ARRAY[]::text[]), ('outsider-allowlist', ARRAY['private-id']),
                  ('key-limit', ARRAY['legacy-id'])"""
    )
    db.execute(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id)
           VALUES ('owner', NULL), ('outsider', 'outsider-allowlist')"""
    )
    db.execute(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by)
           VALUES ('private-id', 'assistant', '{"description":"first"}', 'author', 'author'),
                  ('legacy-id', 'legacy', '{}', 'author', 'author')"""
    )
    db.execute(
        """INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version)
           VALUES ('private-id', 'owner', 1)"""
    )
    owner: Final = _team_key(db, "owner-key", "owner")
    outsider: Final = _team_key(db, "outsider-key", "outsider")
    restricted: Final = _team_key(db, "restricted-key", "owner")
    db.execute(
        """UPDATE "LiteLLM_VerificationToken"
           SET object_permission_id = 'key-limit' WHERE key_id = 'restricted-key'"""
    )
    cached: Final = (
        AgentResponse(agent_id="private-id", agent_name="assistant", agent_card_params={"description": "stale"}),
        AgentResponse(agent_id="legacy-id", agent_name="legacy", agent_card_params={}),
    )
    async with Prisma() as primary, Prisma() as peer:
        worker: Final = GovernedAgentAccess.from_prisma(PrismaWrapper(primary))
        second: Final = GovernedAgentAccess.from_prisma(PrismaWrapper(peer))
        assert await worker.resolve(AgentLookup.ID, "legacy-id", owner) is UngovernedAgent.LOOKUP_LEGACY
        assert await second.without_governed(cached) == (cached[1],)
        assert await worker.resolve(AgentLookup.ID, "private-id", owner) is None
        assert await second.list_for_key(owner) == ()
        db.execute(
            """UPDATE "LiteLLM_TeamTable" SET object_permission_id = 'owner-allowlist'
               WHERE team_id = 'owner'"""
        )
        assert await worker.resolve(AgentLookup.ID, "private-id", owner) is None
        assert await second.resolve(AgentLookup.ID, "private-id", outsider) is None
        db.execute(
            """UPDATE "LiteLLM_ObjectPermissionTable" SET agents = ARRAY['private-id']
               WHERE object_permission_id = 'owner-allowlist'"""
        )
        initial, by_name = await asyncio.gather(
            worker.resolve(AgentLookup.ID, "private-id", owner),
            second.resolve(AgentLookup.NAME, "assistant", owner),
        )
        assert isinstance(initial, GovernedAgent)
        assert initial.config_version == 1
        assert initial.agent.agent_card_params == {"description": "first"}
        assert by_name == initial
        assert await worker.list_for_key(owner) == (initial,)
        assert await second.list_for_key(outsider) == ()
        assert await worker.resolve(AgentLookup.ID, "private-id", outsider) is None
        assert await second.resolve(AgentLookup.NAME, "assistant", restricted) is None
        assert await worker.resolve(AgentLookup.ID, "private-id", None) is None

        db.execute(
            """INSERT INTO "LiteLLM_AccessGroupTable"
                   (access_group_id, access_group_name, assigned_key_ids, updated_at)
               VALUES ('pilot-group', 'pilot-group', ARRAY['unrelated-key', NULL], CURRENT_TIMESTAMP)"""
        )
        assert await second.list_for_key(owner) == (initial,)
        db.execute(
            """UPDATE "LiteLLM_AccessGroupTable"
               SET assigned_key_ids = ARRAY['owner-key'] WHERE access_group_id = 'pilot-group'"""
        )
        assert await worker.resolve(AgentLookup.NAME, "assistant", owner) is None
        assert await second.list_for_key(owner) == ()
        with db.transaction():
            db.execute('UPDATE "LiteLLM_VerificationToken" SET key_id = NULL WHERE token = %s', (owner.token,))
            db.execute(
                """UPDATE "LiteLLM_AccessGroupTable"
                   SET assigned_key_ids = ARRAY[%s::text, NULL] WHERE access_group_id = 'pilot-group'""",
                (owner.token,),
            )
        assert await worker.resolve(AgentLookup.NAME, "assistant", owner) is None
        assert await second.list_for_key(owner) == ()
        with db.transaction():
            db.execute("""DELETE FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = 'pilot-group'""")
            db.execute(
                """UPDATE "LiteLLM_VerificationToken" SET key_id = 'owner-key' WHERE token = %s""", (owner.token,)
            )
        assert await second.list_for_key(owner) == (initial,)

        proposal: Final = uuid4()
        with db.transaction():
            insert_pending_change_request(db, proposal, "author", team="owner")
            db.execute(
                """UPDATE "LiteLLM_ChangeRequest" SET operation = 'update', resource_id = 'private-id'
                   WHERE request_id = %s""",
                (proposal,),
            )
            db.execute(
                'UPDATE "LiteLLM_ChangeRequestRevision" SET proposal = %s WHERE request_id = %s',
                (Jsonb({"description": "pending"}), proposal),
            )
        assert await second.resolve(AgentLookup.NAME, "assistant", owner) == initial
        with db.transaction():
            db.execute(
                """INSERT INTO "LiteLLM_ChangeRequestRevision" (request_id, revision, proposal, review_snapshot)
                   VALUES (%s, 2, %s, '{}')""",
                (proposal, Jsonb({"description": "revised"})),
            )
            db.execute('UPDATE "LiteLLM_ChangeRequest" SET current_revision = 2 WHERE request_id = %s', (proposal,))
        assert await worker.resolve(AgentLookup.ID, "private-id", owner) == initial
        db.execute('UPDATE "LiteLLM_ChangeRequest" SET status = %s WHERE request_id = %s', ("stale", proposal))
        assert await second.resolve(AgentLookup.NAME, "assistant", owner) == initial
        for decision in ("rejected", "withdrawn"):
            decided_request = uuid4()
            with db.transaction():
                insert_pending_change_request(db, decided_request, decision, team="owner")
                db.execute(
                    """
                    UPDATE "LiteLLM_ChangeRequest"
                    SET status = %s, decided_by = 'reviewer', decided_at = statement_timestamp()
                    WHERE request_id = %s
                    """,
                    (decision, decided_request),
                )
            assert await worker.list_for_key(owner) == (initial,)

        with db.transaction():
            db.execute(
                'UPDATE "LiteLLM_AgentsTable" SET agent_card_params = %s::jsonb WHERE agent_id = %s',
                ('{"description": "second"}', "private-id"),
            )
            db.execute('UPDATE "LiteLLM_GovernedAgent" SET config_version = 2')
            assert await worker.resolve(AgentLookup.ID, "private-id", owner) == initial
        latest: Final = await second.resolve(AgentLookup.NAME, "assistant", owner)
        assert isinstance(latest, GovernedAgent)
        assert latest.config_version == 2
        assert latest.agent.agent_card_params == {"description": "second"}

        db.execute(
            """UPDATE "LiteLLM_ObjectPermissionTable" SET agents = ARRAY['legacy-id']
               WHERE object_permission_id = 'owner-allowlist'"""
        )
        assert await worker.list_for_key(owner) == ()
        assert await second.resolve(AgentLookup.NAME, "assistant", owner) is None
        assert await second.without_governed(cached) == (cached[1],)
        db.execute(
            """UPDATE "LiteLLM_ObjectPermissionTable" SET agents = ARRAY['legacy-id', 'private-id']
               WHERE object_permission_id = 'owner-allowlist'"""
        )
        assert await second.resolve(AgentLookup.NAME, "assistant", owner) == latest
        db.execute('UPDATE "LiteLLM_GovernedAgent" SET retired_at = statement_timestamp(), config_version = 3')
        assert await worker.resolve(AgentLookup.ID, "private-id", owner) is None
        assert await second.list_for_key(owner) == ()
        assert await second.without_governed(cached) == (cached[1],)

        db.execute('ALTER TABLE "LiteLLM_GovernedAgent" RENAME TO "UnavailableGovernedAgent"')
        with pytest.raises(PrismaError, match="LiteLLM_GovernedAgent"):
            await worker.resolve(AgentLookup.ID, "private-id", owner)
        with pytest.raises(PrismaError, match="LiteLLM_GovernedAgent"):
            await second.without_governed(cached)


async def pilot_proxy(scope: Scope, receive: Receive, send: Send) -> None:
    from litellm.proxy import proxy_server

    if scope["type"] != "http":
        await proxy_server.app(scope, receive, send)
        return
    prisma_client: Final = proxy_server.prisma_client
    assert prisma_client is not None
    with enforce_governed_agent_access(GovernedAgentAccess.from_prisma(prisma_client.db)):
        await proxy_server.app(scope, receive, send)


@contextmanager
def _running_pilot(log: Path) -> Generator[str]:
    port: Final = allocate_port()
    url: Final = f"http://127.0.0.1:{port}"
    with log.open("wb") as stream:
        process: Final = subprocess.Popen(
            [
                sys.executable,
                "-P",
                "-m",
                "uvicorn",
                "tests.integration.database.migrations.test_governed_agent_access_real_io:pilot_proxy",
                "--port",
                str(port),
                "--lifespan",
                "on",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[4])},
        )
        try:
            deadline: Final = time.monotonic() + 90
            with httpx.Client(base_url=url, trust_env=False, timeout=1) as client:
                while True:
                    assert process.poll() is None and time.monotonic() < deadline, log.read_text()
                    try:
                        if client.get("/health/readiness").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
            yield url
        finally:
            stop_process_group(process, grace_seconds=10)


def test_test_proxy_admits_committed_agent_and_hides_it_from_every_other_caller(
    agent_database: psycopg.Connection[TupleRow], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db: Final = agent_database
    _stage_governed_access(db)
    db.execute(
        """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents)
           VALUES ('owner-allowlist', ARRAY['legacy-id']), ('legacy-permission', ARRAY['legacy-id'])"""
    )
    db.execute(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id)
           VALUES ('owner', 'owner-allowlist'), ('outsider', 'legacy-permission')"""
    )
    owner_key: Final = "-".join(("sk", "fake", "pilot"))
    outsider_key: Final = "-".join(("sk", "fake", "outsider"))
    admin_key: Final = "-".join(("sk", "fake", "operator"))
    _team_key(db, owner_key, "owner")
    _team_key(db, outsider_key, "outsider")
    config: Final = tmp_path / "proxy.yaml"
    monkeypatch.setenv("CONFIG_FILE_PATH", str(config))
    monkeypatch.setenv("LITELLM_MASTER_KEY", admin_key)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.delenv("LITELLM_LICENSE", raising=False)

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=json.dumps(card).encode())
        rpc: Final = _JSON_OBJECT.validate_json(request.body)
        return Reply(
            body=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": rpc["id"],
                    "result": {
                        "kind": "message",
                        "role": "agent",
                        "messageId": "peer-reply",
                        "parts": [{"kind": "text", "text": "served by current destination"}],
                    },
                }
            ).encode()
        )

    provider_message: Final = "The ordinary provider is unavailable."
    with (
        wire_server(respond) as upstream,
        wire_server(respond) as previous_upstream,
        wire_server(
            lambda _: Reply(status=503, body=json.dumps({"error": {"message": provider_message}}).encode()),
        ) as ordinary_upstream,
    ):
        config.write_text(
            "model_list:\n  - model_name: legacy-chat\n    litellm_params:\n      model: openai/gpt-4o-mini\n"
            f"      api_base: {ordinary_upstream.url}/v1\n"
            "    model_info:\n      id: legacy-chat-deployment\n"
            "  - model_name: agent-alias\n    litellm_params:\n      model: a2a/assistant\n"
            "  - model_name: legacy-agent-alias\n    litellm_params:\n      model: a2a/legacy\n"
            "router_settings:\n  num_retries: 0\n  fallbacks:\n    - agent-alias: [a2a/assistant]\n"
            "general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n  store_model_in_db: true\n"
            'litellm_settings:\n  public_agent_groups: ["private-id", "legacy-id"]\n'
            '  public_model_groups: ["agent-alias", "a2a/assistant", "legacy-agent-alias", "legacy-chat"]\n',
            encoding="utf-8",
        )
        card: Final[Mapping[str, object]] = {
            "protocolVersion": "0.3",
            "name": "assistant",
            "description": "current version",
            "version": "1.0",
            "url": upstream.url + "/",
            "capabilities": {},
            "defaultInputModes": ["text"],
            "defaultOutputModes": ["text"],
            "skills": [],
        }
        db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by)
               VALUES ('private-id', 'assistant', %s, 'author', 'author'),
                      ('legacy-id', 'legacy', %s, 'author', 'author')""",
            (
                Jsonb({**card, "description": "approved", "url": previous_upstream.url + "/"}),
                Jsonb({**card, "name": "legacy"}),
            ),
        )
        db.execute(
            """INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version)
               VALUES ('private-id', 'owner', 1)"""
        )
        with (
            _running_pilot(tmp_path / "pilot.log") as url,
            httpx.Client(base_url=url, headers={"Authorization": f"Bearer {owner_key}"}) as owner,
            httpx.Client(base_url=url, headers={"Authorization": f"Bearer {outsider_key}"}) as outsider,
            httpx.Client(base_url=url, headers={"Authorization": f"Bearer {admin_key}"}) as admin,
        ):
            detail: Final = "/v1/agents/private-id"
            card_path: Final = "/a2a/assistant/.well-known/agent-card.json"
            rpc_path: Final = "/a2a/private-id"
            chat_path: Final = "/v1/chat/completions"
            chat_body: Final = {"model": "a2a/assistant", "messages": [{"role": "user", "content": "hello"}]}
            rpc_body: Final = {
                "jsonrpc": "2.0",
                "id": "invoke",
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": "caller-message",
                        "parts": [{"kind": "text", "text": "hello"}],
                    }
                },
            }
            assert outsider.get(detail).status_code == 404
            assert outsider.get(card_path).status_code == 404
            assert outsider.post(rpc_path, json=rpc_body).status_code == 404
            assert outsider.post(chat_path, json=chat_body).status_code == 404
            alias: Final = outsider.post(chat_path, json={**chat_body, "model": "agent-alias"})
            assert alias.status_code == 404, alias.text
            assert "x-litellm-model-id" not in alias.headers
            assert "x-litellm-model-name" not in alias.headers
            assert "x-litellm-model-api-base" not in alias.headers
            assert "No fallback model group" not in alias.text
            ordinary: Final = outsider.post(chat_path, json={**chat_body, "model": "legacy-chat"})
            assert ordinary.status_code == 503, ordinary.text
            assert provider_message in ordinary.text
            assert "No fallback model group matched this request." in ordinary.text
            assert "agent-alias" not in ordinary.text
            assert "a2a/assistant" not in ordinary.text
            assert ordinary.headers["x-litellm-model-id"] == "legacy-chat-deployment"
            assert ordinary.headers["x-litellm-model-name"] == "openai/gpt-4o-mini"
            assert tuple(request.target for request in ordinary_upstream.drain() if request.method == "POST") == (
                "/v1/chat/completions",
            )
            assert upstream.drain() == ()
            assert previous_upstream.drain() == ()
            assert "private-id" not in outsider.get("/v1/agents").text
            models: Final = outsider.get("/v2/model/info")
            assert models.status_code == 200, models.text
            assert {model["model_name"] for model in _MODEL_INFO.validate_python(models.json()["data"])} == {
                "legacy-chat",
                "legacy-agent-alias",
                "a2a/legacy",
            }
            for path, field in (
                ("/v1/models", "id"),
                ("/v1/model/info", "model_name"),
                ("/model_group/info", "model_group"),
            ):
                listing = outsider.get(path)
                assert listing.status_code == 200, listing.text
                names = {model[field] for model in _MODEL_INFO.validate_python(listing.json()["data"])}
                assert "legacy-chat" in names
                assert "agent-alias" not in names
                assert "a2a/assistant" not in names
            assert outsider.get("/v1/models/legacy-chat").status_code == 401
            assert outsider.get("/v1/models/agent-alias").status_code == 401
            public_model: Final = admin.get("/v1/models/legacy-chat")
            assert public_model.status_code == 200, public_model.text
            assert public_model.json()["id"] == "legacy-chat"
            hidden_model: Final = admin.get("/v1/models/agent-alias")
            assert hidden_model.status_code == 404, hidden_model.text
            assert owner.get("/v1/agents/legacy-id").status_code == 200
            assert owner.get(detail).status_code == 404
            assert owner.get(card_path).status_code == 404
            assert owner.post(rpc_path, json=rpc_body).status_code == 404
            assert owner.post(chat_path, json=chat_body).status_code == 404
            assert "a2a/assistant" not in owner.get("/v2/model/info").text
            assert upstream.drain() == ()
            public: Final = httpx.get(f"{url}/public/agent_hub")
            assert public.status_code == 200, public.text
            assert "legacy" in public.text
            assert "assistant" not in public.text
            for path in ("/public/model_hub", "/public/v1/model_hub"):
                hub = httpx.get(f"{url}{path}")
                assert hub.status_code == 200, hub.text
                assert {
                    row["model_group"]
                    for row in _MODEL_INFO.validate_python(
                        hub.json() if path == "/public/model_hub" else hub.json()["data"]
                    )
                } == {"legacy-agent-alias", "legacy-chat"}

            with db.transaction():
                db.execute(
                    'UPDATE "LiteLLM_AgentsTable" SET agent_card_params = %s WHERE agent_id = %s',
                    (Jsonb(card), "private-id"),
                )
                db.execute('UPDATE "LiteLLM_GovernedAgent" SET config_version = 2')
                db.execute(
                    """UPDATE "LiteLLM_ObjectPermissionTable" SET agents = ARRAY['legacy-id', 'private-id']
                       WHERE object_permission_id = 'owner-allowlist'"""
                )
            assert owner.get(detail).json()["agent_card_params"]["description"] == "current version"
            assert owner.get(card_path).json()["description"] == "current version"
            assert "a2a/assistant" in owner.get("/v2/model/info").text
            assert owner.post(rpc_path, json=rpc_body).json()["result"]["messageId"] == "peer-reply"
            chat: Final = owner.post(chat_path, json=chat_body)
            assert chat.status_code == 200, chat.text
            assert chat.json()["choices"][0]["message"]["content"] == "served by current destination"
            assert tuple((request.method, request.target) for request in upstream.drain()) == (
                ("GET", "/.well-known/agent-card.json"),
                ("POST", "/"),
                ("POST", "/"),
            )
            assert previous_upstream.drain() == ()
            legacy_chat: Final = owner.post(chat_path, json={**chat_body, "model": "a2a/legacy"})
            assert legacy_chat.status_code == 200, legacy_chat.text
            assert legacy_chat.json()["choices"][0]["message"]["content"] == "served by current destination"
            assert tuple((request.method, request.target) for request in upstream.drain()) == (("POST", "/"),)
            legacy_alias: Final = owner.post(chat_path, json={**chat_body, "model": "legacy-agent-alias"})
            assert legacy_alias.status_code == 200, legacy_alias.text
            assert legacy_alias.json()["choices"][0]["message"]["content"] == "served by current destination"
            assert tuple((request.method, request.target) for request in upstream.drain()) == (("POST", "/"),)
            assert db.execute(
                'SELECT agents FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                ("legacy-permission",),
            ).fetchone() == (["legacy-id"],)

            db.execute('UPDATE "LiteLLM_GovernedAgent" SET retired_at = statement_timestamp(), config_version = 3')
            assert owner.get(card_path).status_code == 404
            assert owner.get(detail).status_code == 404
            db.execute('ALTER TABLE "LiteLLM_GovernedAgent" RENAME TO "UnavailableGovernedAgent"')
            assert owner.post(rpc_path, json=rpc_body).status_code == 503
            for path in ("/public/model_hub", "/public/v1/model_hub", "/public/v1/model_hub/modes"):
                listing = httpx.get(f"{url}{path}")
                assert listing.status_code == 503, listing.text
                assert "agent-alias" not in listing.text
            assert upstream.drain() == ()
