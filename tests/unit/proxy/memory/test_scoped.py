from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from litellm.proxy.memory.scoped import Refused, Remember, SemanticSearch, Space, destination


def test_personal_by_default_even_with_team_membership() -> None:
    personal = Space(scope="personal", scope_id="me", name="Personal")
    team = Space(scope="team", scope_id="engineering", name="Engineering")
    assert destination(Remember(content="Prefer short updates"), (team, personal)) == personal


def test_shared_memory_requires_an_unambiguous_current_membership() -> None:
    first = Space(scope="org", scope_id="first", name="First")
    second = Space(scope="org", scope_id="second", name="Second")
    request = Remember(content="Release on Fridays", scope="org")
    assert isinstance(destination(request, ()), Refused)
    assert isinstance(destination(request, (first, second)), Refused)
    assert destination(request, (second,)) == second
    explicit = request.model_copy(update={"scope_id": "first"})
    assert destination(explicit, (second, first)) == first
    assert isinstance(destination(explicit, (second,)), Refused)


def test_reject_blank_facts_and_spoofed_identity() -> None:
    with pytest.raises(ValidationError):
        Remember(content="   ")
    with pytest.raises(ValidationError):
        Remember.model_validate({"content": "Friday", "user_id": "another"})


@pytest.mark.asyncio
async def test_embedding_failure_and_unusable_vectors_leave_facts_searchable_by_text() -> None:
    async def embed(texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if texts[0] == "offline":
            raise TimeoutError
        return ((0.0, 0.0),) if texts[0] == "empty" else ((3.0, 4.0),)

    search = SemanticSearch("example", embed)
    assert await search.vector("offline") == (None, "{}")
    assert await search.vector("empty") == (None, "{}")
    assert await search.vector("available") == ("example", "{0.6,0.8}")
