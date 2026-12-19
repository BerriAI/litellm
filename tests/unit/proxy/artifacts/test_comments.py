from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from litellm.proxy.artifacts import comments, service
from litellm.proxy.artifacts.comments import ArtifactComment, CommentAnchor, NewComment
from litellm.proxy.artifacts.service import ArtifactSharingUpdate, PublishRequest, Refused, Viewer
from tests.unit.proxy.artifacts.fakes import USERS, db_settings, fake_prisma

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), key_team_id="team-a")
MATE = Viewer(user_id="mate", team_ids=frozenset({"team-a"}))
OUTSIDER = Viewer(user_id="out")
HASH = "a" * 64


async def _published(prisma: SimpleNamespace, visibility: str = "team") -> str:
    request = PublishRequest.model_validate(
        {"format": "markdown", "content": "# Plan\n\nShip on Friday.", "title": "Plan", "visibility": visibility}
    )
    published = await service.publish(prisma, db_settings(), OWNER, request)
    assert not isinstance(published, Refused), published.reason
    return published.artifact_id


async def _comment(prisma: SimpleNamespace, viewer: Viewer, artifact_id: str, **fields: object) -> ArtifactComment:
    added = await comments.add_comment(
        prisma, db_settings(), viewer, artifact_id, NewComment.model_validate({"body": "Looks good", **fields})
    )
    assert isinstance(added, ArtifactComment), added
    return added


async def _listed(prisma: SimpleNamespace, viewer: Viewer, artifact_id: str) -> tuple[ArtifactComment, ...]:
    listed = await comments.list_comments(prisma, db_settings(), viewer, artifact_id)
    assert not isinstance(listed, Refused), listed.reason
    return listed


@pytest.mark.asyncio
async def test_people_who_can_open_an_artifact_see_each_others_threads_with_authors_and_quoted_passages():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    anchor = {"quote": "Ship on Friday.", "start": 5, "end": 20, "content_hash": HASH}

    thread = await _comment(prisma, MATE, artifact_id, body="  Can we say Thursday?  ", anchor=anchor)
    await _comment(prisma, OWNER, artifact_id, body="Done", parent_id=thread.comment_id)

    as_owner = await _listed(prisma, OWNER, artifact_id)
    assert [(c.author_email, c.body, c.parent_id) for c in as_owner] == [
        ("mate@example.com", "Can we say Thursday?", None),
        ("owner@example.com", "Done", thread.comment_id),
    ]
    assert as_owner[0].anchor == CommentAnchor.model_validate(anchor)
    assert as_owner[1].anchor is None
    assert [c.comment_id for c in await _listed(prisma, MATE, artifact_id)] == [c.comment_id for c in as_owner]


@pytest.mark.asyncio
async def test_someone_who_cannot_open_the_artifact_can_neither_read_nor_add_comments():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    await _comment(prisma, MATE, artifact_id)

    added = await comments.add_comment(prisma, db_settings(), OUTSIDER, artifact_id, NewComment(body="hi"))

    assert await comments.list_comments(prisma, db_settings(), OUTSIDER, artifact_id) == service.NOT_FOUND
    assert added == service.NOT_FOUND
    assert len(prisma.db.litellm_artifactcommenttable.rows) == 1


@pytest.mark.asyncio
async def test_comments_stop_being_readable_once_the_owner_stops_sharing_the_artifact():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    await _comment(prisma, MATE, artifact_id)
    opened = await service.opened(prisma, db_settings(), OWNER, artifact_id)
    assert opened is not None

    updated = await service.update_sharing(
        prisma,
        db_settings(),
        OWNER,
        artifact_id,
        ArtifactSharingUpdate(visibility="private", share_with=[], expected_updated_at=opened.updated_at),
    )

    assert not isinstance(updated, Refused), updated
    assert await comments.list_comments(prisma, db_settings(), MATE, artifact_id) == service.NOT_FOUND
    assert len(await _listed(prisma, OWNER, artifact_id)) == 1


@pytest.mark.asyncio
async def test_a_reply_must_answer_the_first_comment_of_a_thread_on_the_same_artifact():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    other_id = await _published(prisma)
    thread = await _comment(prisma, OWNER, artifact_id)
    reply = await _comment(prisma, MATE, artifact_id, parent_id=thread.comment_id)

    nested = await comments.add_comment(
        prisma, db_settings(), OWNER, artifact_id, NewComment(body="x", parent_id=reply.comment_id)
    )
    elsewhere = await comments.add_comment(
        prisma, db_settings(), OWNER, other_id, NewComment(body="x", parent_id=thread.comment_id)
    )

    assert (nested, elsewhere) == (comments.REPLY_TO_THREAD, comments.COMMENT_NOT_FOUND)
    assert len(prisma.db.litellm_artifactcommenttable.rows) == 2


@pytest.mark.asyncio
async def test_anyone_who_can_open_the_artifact_resolves_and_reopens_a_thread_but_not_a_reply():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    thread = await _comment(prisma, OWNER, artifact_id)
    reply = await _comment(prisma, OWNER, artifact_id, parent_id=thread.comment_id)

    resolved = await comments.set_resolved(prisma, db_settings(), MATE, artifact_id, thread.comment_id, True)
    assert isinstance(resolved, ArtifactComment)
    assert (resolved.resolved, resolved.resolved_by) == (True, "mate")
    assert [c.resolved for c in await _listed(prisma, OWNER, artifact_id)] == [True, False]

    reopened = await comments.set_resolved(prisma, db_settings(), OWNER, artifact_id, thread.comment_id, False)
    assert isinstance(reopened, ArtifactComment)
    assert (reopened.resolved, reopened.resolved_by) == (False, None)
    assert await comments.set_resolved(prisma, db_settings(), OWNER, artifact_id, reply.comment_id, True) == (
        comments.REPLY_TO_THREAD
    )
    assert await comments.set_resolved(prisma, db_settings(), OUTSIDER, artifact_id, thread.comment_id, True) == (
        service.NOT_FOUND
    )


@pytest.mark.asyncio
async def test_only_the_author_or_the_artifact_owner_deletes_a_comment_and_a_thread_goes_with_its_replies():
    prisma = fake_prisma({**USERS, "third": {"user_email": "third@example.com", "teams": ["team-a"]}})
    third = Viewer(user_id="third", team_ids=frozenset({"team-a"}))
    artifact_id = await _published(prisma)
    thread = await _comment(prisma, MATE, artifact_id)
    await _comment(prisma, third, artifact_id, parent_id=thread.comment_id)
    kept = await _comment(prisma, MATE, artifact_id)

    assert [c.can_delete for c in await _listed(prisma, third, artifact_id)] == [False, True, False]
    assert await comments.delete_comment(prisma, db_settings(), third, artifact_id, thread.comment_id) == (
        comments.NOT_YOURS
    )
    assert await comments.delete_comment(prisma, db_settings(), OWNER, artifact_id, thread.comment_id) is None
    assert [c.comment_id for c in await _listed(prisma, MATE, artifact_id)] == [kept.comment_id]
    assert await comments.delete_comment(prisma, db_settings(), MATE, artifact_id, kept.comment_id) is None
    assert await _listed(prisma, MATE, artifact_id) == ()


@pytest.mark.asyncio
async def test_an_artifact_refuses_comments_past_its_limit(monkeypatch):
    monkeypatch.setattr(comments, "MAX_COMMENTS_PER_ARTIFACT", 2)
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    await _comment(prisma, OWNER, artifact_id)
    await _comment(prisma, MATE, artifact_id)

    refused = await comments.add_comment(prisma, db_settings(), MATE, artifact_id, NewComment(body="third"))

    assert refused == comments.TOO_MANY_COMMENTS
    assert len(prisma.db.litellm_artifactcommenttable.rows) == 2


@pytest.mark.asyncio
async def test_concurrent_comments_at_the_limit_cannot_exceed_the_cap(monkeypatch):
    monkeypatch.setattr(comments, "MAX_COMMENTS_PER_ARTIFACT", 2)
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    await _comment(prisma, OWNER, artifact_id)

    async def other_request() -> None:
        await _comment(prisma, MATE, artifact_id, body="second")

    prisma.db.litellm_artifacttable.before_write = other_request

    refused = await comments.add_comment(prisma, db_settings(), OWNER, artifact_id, NewComment(body="third"))

    assert refused == comments.TOO_MANY_COMMENTS
    assert len(prisma.db.litellm_artifactcommenttable.rows) == 2


@pytest.mark.asyncio
async def test_resolving_a_comment_deleted_concurrently_returns_comment_not_found():
    prisma = fake_prisma()
    artifact_id = await _published(prisma)
    thread = await _comment(prisma, OWNER, artifact_id)

    original_update = prisma.db.litellm_artifactcommenttable.update

    async def delete_then_update(*args, **kwargs):
        prisma.db.litellm_artifactcommenttable.rows.pop(thread.comment_id, None)
        return await original_update(*args, **kwargs)

    prisma.db.litellm_artifactcommenttable.update = delete_then_update

    refused = await comments.set_resolved(prisma, db_settings(), OWNER, artifact_id, thread.comment_id, True)

    assert refused == comments.COMMENT_NOT_FOUND


@pytest.mark.asyncio
async def test_a_key_without_a_gateway_user_cannot_comment():
    prisma = fake_prisma()
    artifact_id = await _published(prisma, visibility="everyone")
    nobody = Viewer(user_id="ghost", has_user_row=False)

    assert await comments.add_comment(prisma, db_settings(), nobody, artifact_id, NewComment(body="hi")) == (
        comments.NEEDS_USER
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"body": "   "},
        {"body": "x" * (comments.MAX_COMMENT_CHARACTERS + 1)},
        {"body": "x", "anchor": {"quote": "q", "start": 4, "end": 4, "content_hash": HASH}},
        {"body": "x", "anchor": {"quote": "q", "start": 0, "end": 1, "content_hash": "not-a-hash"}},
        {"body": "x", "parent_id": "p", "anchor": {"quote": "q", "start": 0, "end": 1, "content_hash": HASH}},
    ],
)
def test_a_comment_that_is_empty_too_long_or_anchored_to_nothing_is_rejected(fields):
    with pytest.raises(ValidationError):
        NewComment.model_validate(fields)
