import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import TypeAdapter

import litellm
from litellm.proxy.agent_discovery.contracts import Agent
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.scans import claim, finish
from litellm.proxy.agent_discovery.sources import create, sync
from tests.integration._support.client import gateway_from_environment
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration.management._discovery import AWS, credential, in_memory

NAMES: Final = ("InConfig", "InDatabase", "Nowhere")


def arn(name: str) -> str:
    return f"{AWS.runtime_prefix}{name}-abcdefghij"


def model(name: str, agent: str) -> Mapping[str, object]:
    return {"model_name": name, "litellm_params": {"model": "bedrock/agentcore/" + arn(agent)}}


def registered(by: str) -> Mapping[str, object]:
    return {"status": "registered", "agents": [{"name": by, "version": None, "kind": "model"}], "reason": None}


async def seed(url: str) -> None:
    store: Final = Store(lambda: (url, None), asyncio.Semaphore(2), in_memory)
    source: Final = await create(store, AWS)
    # The proxy's scheduler reads this database too, so it can hold the first claim for a moment.
    for _ in range(100):
        await sync(store, source.source_id)
        if work := await claim(store):
            assert await finish(store, work, tuple(Agent(external_id=arn(name), name=name) for name in NAMES))
            return
        await asyncio.sleep(0.1)
    pytest.fail("the source was never free to claim")


def test_a_started_proxy_matches_models_from_config_and_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config: Final = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [model("from-config", "InConfig")],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "store_model_in_db": True,
                    "enable_resource_discovery": True,
                },
            }
        )
    )
    monkeypatch.setattr(litellm, "credential_list", [credential("qa")])
    with (
        gateway_from_environment() as shared,
        owned_proxy(shared, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as proxy,
    ):
        proxy.post("/model/new", model("from-database", "InDatabase"))
        assert proxy.database_url is not None
        asyncio.run(seed(proxy.database_url))
        rows: Final = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(
            proxy.get("/v1/agents/discovery/inventory")["rows"]
        )
    assert {row["name"]: row["registration"] for row in rows} == {
        "InConfig": registered("from-config"),
        "InDatabase": registered("from-database"),
        "Nowhere": {"status": "not_registered", "agents": [], "reason": None},
    }
