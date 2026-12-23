from collections.abc import Iterator
from typing import Final
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.registration import (
    RegisteredAgent,
    Registration,
    registration,
    registrations,
)
from tests.integration.management._discovery import AWS, isolated_store


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


def registered(*names: str, version: str | None = None) -> Registration:
    agents: Final = tuple(RegisteredAgent(name=name, version=version) for name in names)
    return Registration(status="registered", agents=agents, reason=None)


async def test_config_order_and_database_overrides_match_effective_agents(
    store: Store, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    arn: Final = AWS.runtime_prefix + "Billing-abcdefghij"
    target: Final = {"model": "bedrock/agentcore/" + arn, "custom_llm_provider": "bedrock"}
    staging: Final = {**target, "model": "bedrock/agentcore/" + arn.replace("us-east-1", "us-east-2")}
    configured: Final = {"agent_name": "Support", "agent_card_params": {"name": "Billing"}, "litellm_params": target}
    monkeypatch.setattr(
        global_agent_registry,
        "config_agents",
        (configured, {**configured, "litellm_params": staging}, {"agent_name": "Skipped", "litellm_params": target}),
    )
    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            """CREATE TEMP TABLE "LiteLLM_AgentsTable" (
            agent_id text, agent_name text, litellm_params jsonb, agent_card_params jsonb DEFAULT '{}',
            execution_mode text DEFAULT 'autonomous')"""
        )
        assert registration(AWS, arn, await registrations(tx.db), True) == registered("Support")
        await tx.db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id,agent_name,litellm_params)
            VALUES ('first','Support',%s),('second','Database',%s)""",
            (Jsonb(staging), Jsonb(target)),
        )
        assert registration(AWS, arn, await registrations(tx.db), True) == registered("Database")
        await tx.db.execute("""UPDATE "LiteLLM_AgentsTable" SET execution_mode='future_mode'""")
        targets: Final = await registrations(tx.db)
        assert registration(AWS, arn, targets, True) == Registration(
            status="unknown",
            agents=(RegisteredAgent(name="Database", version=None),),
            reason="unresolved_registration",
        )
        assert registration(AWS, arn + "other", targets, True) == Registration(
            status="not_registered", agents=(), reason=None
        )
        await tx.db.execute('ALTER TABLE pg_temp."LiteLLM_AgentsTable" RENAME COLUMN agent_id TO old_id')
        assert registration(AWS, arn, await registrations(tx.db), True) == Registration(
            status="unknown", agents=(), reason="lookup_unavailable"
        )


async def test_foundry_card_url_fills_only_an_omitted_api_base(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Finance", credential_name="qa", name="qa"
    )
    card: Final = {"url": "https://finance.services.ai.azure.com/api/projects/Finance"}
    params: Final = {"model": "azure_ai/agents/Billing:2", "custom_llm_provider": "azure_ai"}
    override: Final = {**params, "api_base": "https://finance.services.ai.azure.com/api/projects/Other"}
    configured: Final = {"agent_name": "Config", "agent_card_params": card, "litellm_params": params}
    monkeypatch.setattr(
        global_agent_registry,
        "config_agents",
        (configured, {**configured, "agent_name": "Overridden", "litellm_params": override}),
    )
    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            """CREATE TEMP TABLE "LiteLLM_AgentsTable" (
            agent_id text, agent_name text, litellm_params jsonb, agent_card_params jsonb)"""
        )
        await tx.db.execute(
            """INSERT INTO "LiteLLM_AgentsTable"
            VALUES ('one','Database',%s,%s),('two','Pinned',%s,%s)""",
            (Jsonb(params), Jsonb(card), Jsonb(override), Jsonb(card)),
        )
        targets: Final = await registrations(tx.db)
        assert registration(source, source.scope + "/Billing", targets, True) == registered(
            "Config", "Database", version="2"
        )
        other: Final = source.model_copy(update={"project": "Other"})
        assert registration(other, other.scope + "/Billing", targets, True) == registered(
            "Overridden", "Pinned", version="2"
        )


async def test_real_agent_rows(store: Store) -> None:
    arn: Final = AWS.runtime_prefix + "Real-" + uuid4().hex[:10]
    target: Final = Jsonb({"model": "bedrock/agentcore/" + arn, "custom_llm_provider": "bedrock"})
    name: Final = "discovery-" + uuid4().hex
    async with await psycopg.AsyncConnection.connect(store.connection()[0], row_factory=dict_row) as db:
        await db.execute(
            """INSERT INTO "LiteLLM_AgentsTable"
            (agent_id,agent_name,litellm_params,agent_card_params,version,created_by,updated_by)
            VALUES (%s,%s,%s,'{}',3,'test','test')""",
            (name, name, target),
        )
        assert registration(AWS, arn, await registrations(db), True) == registered(name)
        await db.execute("""UPDATE "LiteLLM_AgentsTable" SET execution_mode='future_mode' WHERE agent_id=%s""", (name,))
        unreadable: Final = registration(AWS, arn, await registrations(db), True)
        assert unreadable.reason == "unresolved_registration"
        assert RegisteredAgent(name=name, version=None) in unreadable.agents
        await db.rollback()


async def test_an_agent_with_a_bound_identity_still_matches(store: Store) -> None:
    arn: Final = AWS.runtime_prefix + "Bound-" + uuid4().hex[:10]
    target: Final = Jsonb({"model": "bedrock/agentcore/" + arn, "custom_llm_provider": "bedrock"})
    name: Final = "discovery-" + uuid4().hex
    async with await psycopg.AsyncConnection.connect(store.connection()[0], row_factory=dict_row) as db:
        await db.execute(
            """INSERT INTO "LiteLLM_AgentsTable"
            (agent_id,agent_name,litellm_params,agent_card_params,created_by,updated_by)
            VALUES (%s,%s,%s,'{}','test','test')""",
            (name, name, target),
        )
        await db.execute(
            """INSERT INTO "LiteLLM_AgentIdentity" (agent_id,provider,issuer,tenant_id,client_id,revision)
            VALUES (%s,'okta','https://issuer.example.com',%s,%s,'1')""",
            (name, name, name),
        )
        assert registration(AWS, arn, await registrations(db), True) == registered(name)
        # The binding is read with its agent, and one this proxy cannot read leaves the agent unresolved.
        await db.execute("""UPDATE "LiteLLM_AgentIdentity" SET provider='future' WHERE agent_id=%s""", (name,))
        unreadable: Final = registration(AWS, arn, await registrations(db), True)
        assert unreadable.reason == "unresolved_registration"
        assert RegisteredAgent(name=name, version=None) in unreadable.agents
        await db.rollback()
