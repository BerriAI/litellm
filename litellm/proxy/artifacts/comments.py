"""Comments people leave on an artifact, for each other and for the agent that will revise it.

Whoever can open an artifact can read its comments, add one, reply, and resolve a thread. A comment can be deleted
by its author and by whoever can edit the artifact. A thread's first comment may quote the passage of a Markdown
artifact it is about, with the offsets and content hash the reader uses for passage links."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.service import NOT_FOUND, ArtifactSettings, Refused, Viewer
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import ArtifactCommentRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

MAX_COMMENTS_PER_ARTIFACT: Final = 500
MAX_COMMENT_CHARACTERS: Final = 4000
MAX_QUOTE_CHARACTERS: Final = 2000

COMMENT_NOT_FOUND: Final = Refused("Comment not found")
NOT_YOURS: Final = Refused("Only the comment's author or the artifact's owner can delete it")
REPLY_TO_THREAD: Final = Refused("Reply to the first comment of a thread")
TOO_MANY_COMMENTS: Final = Refused(f"An artifact can have at most {MAX_COMMENTS_PER_ARTIFACT} comments.")
NEEDS_USER: Final = Refused(service.NO_USER)

_WITH_AUTHOR: Final = {"author": True}
_ARTIFACT_LOCK_SQL: Final = 'SELECT artifact_id FROM "LiteLLM_ArtifactTable" WHERE artifact_id = $1 FOR UPDATE'


@dataclass(frozen=True, slots=True)
class _OpenTransaction:
    db: object


class CommentAnchor(BaseModel):
    """The passage a thread is about: its text and its character offsets in the Markdown reader's text when the
    artifact had ``content_hash``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quote: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUOTE_CHARACTERS)]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    content_hash: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]

    @model_validator(mode="after")
    def _ends_after_start(self) -> "CommentAnchor":
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class NewComment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_COMMENT_CHARACTERS)]
    parent_id: str | None = None
    anchor: CommentAnchor | None = None

    @model_validator(mode="after")
    def _reply_has_no_anchor(self) -> "NewComment":
        if self.parent_id is not None and self.anchor is not None:
            raise ValueError("a reply belongs to its thread's passage and cannot carry an anchor")
        return self


class CommentUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    resolved: bool


class ArtifactComment(BaseModel):
    model_config = ConfigDict(frozen=True)

    comment_id: str
    artifact_id: str
    parent_id: str | None
    author_user_id: str
    author_email: str | None
    body: str
    anchor: CommentAnchor | None
    resolved: bool
    resolved_by: str | None
    created_at: str
    can_delete: bool


def _table(prisma_client: "PrismaClient") -> TableActions["prisma_models.LiteLLM_ArtifactCommentTable"]:
    return ArtifactCommentRepository(prisma_client, use_writer=True).table


def _anchor(row: "prisma_models.LiteLLM_ArtifactCommentTable") -> CommentAnchor | None:
    if row.quote is None or row.content_hash is None:
        return None
    if row.quote_start is None or row.quote_end is None:
        return None
    return CommentAnchor(quote=row.quote, start=row.quote_start, end=row.quote_end, content_hash=row.content_hash)


def _as_comment(
    row: "prisma_models.LiteLLM_ArtifactCommentTable",
    artifact: "prisma_models.LiteLLM_ArtifactTable",
    viewer: Viewer,
) -> ArtifactComment:
    return ArtifactComment(
        comment_id=row.comment_id,
        artifact_id=row.artifact_id,
        parent_id=row.parent_id,
        author_user_id=row.user_id,
        author_email=row.author.user_email if row.author is not None else None,
        body=row.body,
        anchor=_anchor(row),
        resolved=row.resolved_at is not None,
        resolved_by=row.resolved_by,
        created_at=row.created_at.isoformat(),
        can_delete=row.user_id == viewer.user_id or service.can_edit(artifact, viewer),
    )


async def _comment_in(
    prisma_client: "PrismaClient", artifact_id: str, comment_id: str
) -> "prisma_models.LiteLLM_ArtifactCommentTable | None":
    row: Final = await _table(prisma_client).find_unique(where={"comment_id": comment_id}, include=_WITH_AUTHOR)
    return row if row is not None and row.artifact_id == artifact_id else None


async def list_comments(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> tuple[ArtifactComment, ...] | Refused:
    """Every comment on the artifact, oldest first."""
    artifact: Final = await service.visible_to(prisma_client, settings, viewer, artifact_id)
    if artifact is None:
        return NOT_FOUND
    rows: Final = await _table(prisma_client).find_many(
        where={"artifact_id": artifact_id},
        include=_WITH_AUTHOR,
        order=[{"created_at": "asc"}, {"comment_id": "asc"}],
        take=MAX_COMMENTS_PER_ARTIFACT,
    )
    return tuple(_as_comment(row, artifact, viewer) for row in rows)


async def _reply_refused(
    table: TableActions["prisma_models.LiteLLM_ArtifactCommentTable"], artifact_id: str, parent_id: str | None
) -> Refused | None:
    if parent_id is None:
        return None
    parent: Final = await table.find_unique(where={"comment_id": parent_id}, include=_WITH_AUTHOR)
    if parent is None or parent.artifact_id != artifact_id:
        return COMMENT_NOT_FOUND
    return REPLY_TO_THREAD if parent.parent_id is not None else None


async def add_comment(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str, comment: NewComment
) -> ArtifactComment | Refused:
    if not viewer.has_user_row:
        return NEEDS_USER
    artifact: Final = await service.visible_to(prisma_client, settings, viewer, artifact_id)
    if artifact is None:
        return NOT_FOUND
    from prisma.errors import ForeignKeyViolationError

    anchor: Final = comment.anchor
    try:
        async with prisma_client.tx() as tx:
            locked: Final = await tx.query_raw(_ARTIFACT_LOCK_SQL, artifact_id)
            if not locked:
                return NOT_FOUND
            table: Final = ArtifactCommentRepository(_OpenTransaction(tx)).table
            refused: Final = await _reply_refused(table, artifact_id, comment.parent_id)
            if refused is not None:
                return refused
            if await table.count(where={"artifact_id": artifact_id}) >= MAX_COMMENTS_PER_ARTIFACT:
                return TOO_MANY_COMMENTS
            row: Final = await table.create(
                data={
                    "artifact_id": artifact_id,
                    "user_id": viewer.user_id,
                    "body": comment.body,
                    "parent_id": comment.parent_id,
                    "quote": anchor.quote if anchor else None,
                    "quote_start": anchor.start if anchor else None,
                    "quote_end": anchor.end if anchor else None,
                    "content_hash": anchor.content_hash if anchor else None,
                },
                include=_WITH_AUTHOR,
            )
    except ForeignKeyViolationError:
        return COMMENT_NOT_FOUND if comment.parent_id is not None else NOT_FOUND
    return _as_comment(row, artifact, viewer)


async def set_resolved(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    artifact_id: str,
    comment_id: str,
    resolved: bool,
) -> ArtifactComment | Refused:
    """Resolve or reopen the thread that ``comment_id`` starts."""
    artifact: Final = await service.visible_to(prisma_client, settings, viewer, artifact_id)
    if artifact is None:
        return NOT_FOUND
    existing: Final = await _comment_in(prisma_client, artifact_id, comment_id)
    if existing is None:
        return COMMENT_NOT_FOUND
    if existing.parent_id is not None:
        return REPLY_TO_THREAD
    from prisma.errors import RecordNotFoundError

    try:
        row: Final = await _table(prisma_client).update(
            where={"comment_id": comment_id},
            data={
                "resolved_at": datetime.now(timezone.utc) if resolved else None,
                "resolved_by": viewer.user_id if resolved else None,
            },
            include=_WITH_AUTHOR,
        )
    except RecordNotFoundError:
        return COMMENT_NOT_FOUND
    return _as_comment(row, artifact, viewer) if row is not None else COMMENT_NOT_FOUND


async def delete_comment(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str, comment_id: str
) -> Refused | None:
    """Delete a comment, and its replies with it when it starts a thread."""
    artifact: Final = await service.visible_to(prisma_client, settings, viewer, artifact_id)
    if artifact is None:
        return NOT_FOUND
    existing: Final = await _comment_in(prisma_client, artifact_id, comment_id)
    if existing is None:
        return COMMENT_NOT_FOUND
    if not _as_comment(existing, artifact, viewer).can_delete:
        return NOT_YOURS
    await _table(prisma_client).delete_many(where={"comment_id": comment_id})
    return None
