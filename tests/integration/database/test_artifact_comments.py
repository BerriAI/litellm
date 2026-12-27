from collections.abc import Iterator
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.artifacts import limits, service
from tests.integration._support.agent_database import migrated_database as deployed_database
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def migrated_database() -> Iterator[str]:
    with deployed_database() as url:
        yield url


def test_replies_stay_with_their_artifact_and_survive_author_deletion(migrated_database: str) -> None:
    owner, reader, first, second = (uuid4().hex for _ in range(4))
    with psycopg.connect(migrated_database) as db, db.transaction(force_rollback=True):
        db.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s), (%s)', (owner, reader))
        db.execute(
            'INSERT INTO "LiteLLM_ArtifactTable" (artifact_id, user_id, title) VALUES (%s, %s, %s), (%s, %s, %s)',
            (first, owner, "First", second, owner, "Second"),
        )
        insert: Final = (
            'INSERT INTO "LiteLLM_ArtifactCommentTable" (artifact_id, comment_id, parent_id, user_id, body) '
            "VALUES (%s, %s, %s, %s, %s)"
        )
        db.execute(insert, (first, "root", None, reader, "Why?"))
        with pytest.raises(psycopg.errors.ForeignKeyViolation), db.transaction():
            db.execute(insert, (second, "reply", "root", owner, "Wrong artifact"))
        db.execute(insert, (first, "reply", "root", owner, "Because"))
        db.execute('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (reader,))
        select: Final = (
            'SELECT comment_id, user_id FROM "LiteLLM_ArtifactCommentTable" WHERE artifact_id = %s ORDER BY comment_id'
        )
        assert db.execute(select, (first,)).fetchall() == [("reply", owner), ("root", None)]
        with pytest.raises(psycopg.errors.ForeignKeyViolation), db.transaction():
            db.execute(
                "DELETE FROM \"LiteLLM_ArtifactCommentTable\" WHERE artifact_id=%s AND comment_id='root'", (first,)
            )
        db.execute(
            "UPDATE \"LiteLLM_ArtifactCommentTable\" SET body=NULL WHERE artifact_id=%s AND comment_id='root'", (first,)
        )
        assert db.execute(select, (first,)).fetchall() == [("reply", owner), ("root", None)]
        db.execute('DELETE FROM "LiteLLM_ArtifactTable" WHERE artifact_id = %s', (first,))
        assert db.execute(select, (first,)).fetchall() == []


@pytest.mark.parametrize(
    "parent, resolved, start, end, quote",
    [
        (True, True, None, None, None),
        (True, False, 0, 3, "abc"),
        (False, False, 0, 3, None),
        (False, False, 3, 0, "abc"),
    ],
)
def test_only_roots_can_store_thread_state_and_complete_anchors(
    migrated_database: str, parent: bool, resolved: bool, start: int | None, end: int | None, quote: str | None
) -> None:
    owner, artifact = (uuid4().hex for _ in range(2))
    with psycopg.connect(migrated_database) as db, db.transaction(force_rollback=True):
        db.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (owner,))
        db.execute(
            'INSERT INTO "LiteLLM_ArtifactTable" (artifact_id,user_id,title) VALUES (%s,%s,%s)',
            (artifact, owner, "Test"),
        )
        insert: Final = (
            'INSERT INTO "LiteLLM_ArtifactCommentTable" '
            "(artifact_id, comment_id, parent_id, body, resolved, content_hash, quote_start, quote_end, quote) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)"
        )
        db.execute(insert, (artifact, "root", None, "Test", True, "a" * 64, 0, 3, "abc"))
        with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
            db.execute(
                insert,
                (
                    artifact,
                    "bad",
                    "root" if parent else None,
                    "Test",
                    resolved,
                    "a" * 64 if start is not None else None,
                    start,
                    end,
                    quote,
                ),
            )


@pytest.mark.asyncio
async def test_publishing_and_editing_keep_page_contents_invites_and_comment_visibility_together(
    migrated_database: str,
) -> None:

    owner: Final = service.Viewer(uuid4().hex)
    reader: Final = service.Viewer(uuid4().hex)
    outside: Final = service.Viewer(uuid4().hex)
    settings: Final = service.ArtifactSettings()
    with psycopg.connect(migrated_database) as db:
        db.execute(
            'INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s),(%s),(%s)',
            (owner.user_id, reader.user_id, outside.user_id),
        )
    async with connected_proxy_database(migrated_database) as client:
        original: Final = service.PublishRequest(
            format="html", content="<p>first version</p>", title="Budget 20%_left", share_with=(reader.user_id,)
        )
        published: Final = await service.publish(client, settings, owner, original)
        assert isinstance(published, service.Artifact)
        identity: Final = published.artifact_id
        assert await service.opened(client, settings, outside, identity) is None
        page: Final = await service.opened(client, settings, reader, identity)
        assert page is not None and page.source.content == original.content
        discussion: Final = await service.discussion_for(client, settings, reader, identity)
        assert discussion is not None
        first: Final = await discussion.add("Which month?", None, None)
        assert isinstance(first, str)
        reply: Final = await discussion.add("This month", first, None)
        assert isinstance(reply, str)
        assert not await discussion.resolve((first, reply), True)
        assert not (await discussion.comments()).threads[0].resolved
        assert await discussion.resolve((first,), True)
        assert not (await discussion.comments(include_resolved=False)).threads
        assert await discussion.remove(first)
        messages: Final = (await discussion.comments()).threads[0].messages
        assert [(row.body, row.author) for row in messages] == [(None, None), ("This month", reader.user_id)]
        assert await discussion.remove(reply)
        assert not (await discussion.comments()).threads
        replacement: Final = original.model_copy(
            update={"artifact_id": identity, "content": "<p>changed</p>", "share_with": (outside.user_id,)}
        )
        changed: Final = await service.publish(client, settings, owner, replacement)
        assert isinstance(changed, service.Artifact) and changed.updated_at != published.updated_at
        assert await service.opened(client, settings, reader, identity) is None
        fresh: Final = await service.opened(client, settings, outside, identity)
        assert fresh is not None and fresh.source.content == replacement.content
        removed: Final = await service.publish(
            client, settings, owner, replacement.model_copy(update={"share_with": ()})
        )
        assert isinstance(removed, service.Artifact)
        assert await service.opened(client, settings, outside, identity) is None


@pytest.mark.asyncio
async def test_an_artifact_exception_is_applied_before_search_and_pagination(migrated_database: str) -> None:

    owner: Final = service.Viewer(uuid4().hex)
    viewer: Final = service.Viewer(uuid4().hex)
    settings: Final = service.ArtifactSettings()
    with psycopg.connect(migrated_database) as db:
        db.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s),(%s)', (owner.user_id, viewer.user_id))
    async with connected_proxy_database(migrated_database) as client:

        async def publish(title: str) -> str:
            request: Final = service.PublishRequest(
                format="html", content="<p>report</p>", title=title, share_with=(viewer.user_id,)
            )
            result: Final = await service.publish(client, settings, owner, request)
            assert isinstance(result, service.Artifact)
            return result.artifact_id

        visible: Final = await publish("April 20%_left")
        hidden: Final = await publish("May 20%_left")
        decoy: Final = await publish("April 200 left")
        with psycopg.connect(migrated_database) as db:
            db.execute(
                "UPDATE \"LiteLLM_ArtifactTable\" SET updated_at = current_timestamp + rank * interval '1 hour' "
                "FROM unnest(%s::text[]) WITH ORDINALITY AS inputs(identity, rank) WHERE artifact_id = inputs.identity",
                ([visible, decoy, hidden],),
            )
        assert isinstance(
            await limits.set_limit(client, "user", owner.user_id, "none", owner.user_id), limits.StoredLimit
        )
        for identity in (visible, decoy):
            assert isinstance(
                await limits.set_limit(client, "artifact", identity, "users", owner.user_id), limits.StoredLimit
            )
        shares: Final = await service.sharing_for(client, settings)
        page: Final = await service.list_visible(
            client, viewer, shares, search="20%_", owner=owner.user_id, scope="shared"
        )
        assert isinstance(page, service.ArtifactPage) and [row.artifact_id for row in page.artifacts] == [visible]
        second: Final = await service.list_visible(
            client, viewer, shares, offset=1, owner=owner.user_id, scope="shared"
        )
        assert isinstance(second, service.ArtifactPage) and [row.artifact_id for row in second.artifacts] == [visible]
