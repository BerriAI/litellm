from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.llms.litellm_proxy.skills import handler as skills_handler
from litellm.llms.litellm_proxy.skills.transformation import LiteLLMSkillsTransformationHandler
from litellm.models.skills import LiteLLM_SkillsTable
from litellm.proxy import proxy_server
from litellm.types.llms.anthropic_skills import DeleteSkillResponse, ListSkillsResponse, Skill


class _InMemorySkillsTable:
    """The Prisma ``litellm_skillstable`` delegate, the database boundary of the skills handler."""

    def __init__(self) -> None:
        self.rows: dict[str, LiteLLM_SkillsTable] = {}  # mutable-ok: stands in for the database table

    async def create(self, data: Mapping[str, object]) -> LiteLLM_SkillsTable:
        row: Final = LiteLLM_SkillsTable.model_validate(data)
        self.rows[row.skill_id] = row
        return row

    async def find_many(self, take: int, skip: int, order: object, where: object) -> list[LiteLLM_SkillsTable]:
        return list(self.rows.values())[skip : skip + take]

    async def find_unique(self, where: Mapping[str, str]) -> LiteLLM_SkillsTable | None:
        return self.rows.get(where["skill_id"])

    async def delete(self, where: Mapping[str, str]) -> LiteLLM_SkillsTable | None:
        return self.rows.pop(where["skill_id"], None)


@pytest.fixture
def skills_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_skillstable=_InMemorySkillsTable()))
    )
    skills_handler._SKILL_CACHE.flush_cache()
    yield
    skills_handler._SKILL_CACHE.flush_cache()


def _create_list_get_and_delete_a_skill() -> tuple[Skill, ListSkillsResponse, Skill, DeleteSkillResponse]:
    handler: Final = LiteLLMSkillsTransformationHandler()
    created: Final = handler.create_skill_handler(display_title="summarize", user_id="user-1")
    listed: Final = handler.list_skills_handler()
    assert isinstance(created, Skill)
    fetched: Final = handler.get_skill_handler(skill_id=created.id)
    deleted: Final = handler.delete_skill_handler(skill_id=created.id)
    assert isinstance(listed, ListSkillsResponse)
    assert isinstance(fetched, Skill)
    assert isinstance(deleted, DeleteSkillResponse)
    return created, listed, fetched, deleted


def test_sync_skill_handlers_work_in_a_thread_without_an_event_loop(skills_database: None):
    """
    asyncio.get_event_loop() raises in a thread that has no event loop, and on
    Python 3.14+ in the main thread too, so the sync handlers must not use it.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        created, listed, fetched, deleted = executor.submit(_create_list_get_and_delete_a_skill).result()

    assert [skill.id for skill in listed.data] == [created.id]
    assert (fetched.id, fetched.display_title) == (created.id, "summarize")
    assert deleted.id == created.id


@pytest.mark.asyncio
async def test_sync_skill_handlers_work_when_called_from_a_running_event_loop(skills_database: None):
    """A sync call made from a coroutine can't run the database call on the busy loop."""
    created, listed, fetched, deleted = _create_list_get_and_delete_a_skill()

    assert [skill.id for skill in listed.data] == [created.id]
    assert (fetched.id, fetched.display_title) == (created.id, "summarize")
    assert deleted.id == created.id
