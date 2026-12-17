import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Annotated, Final, Literal

from fastapi import Depends, HTTPException
from typing_extensions import assert_never

from litellm.models.plugin_upload import (
    PluginPublication,
    PluginPublicationBase,
    PluginPublicationError,
    PluginSnapshot,
    PluginUploadStore,
    PublishedPlugin,
)
from litellm.models.skill_submission import (
    SkillSubmission,
    SkillSubmissionStore,
    SubmissionConflict,
    SubmissionLimitExceeded,
    SubmissionMissing,
    SubmissionReviewed,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.claude_code_endpoints.claude_code_skill_access import resolve_skill_visibility
from litellm.proxy.auth.auth_exception_handler import DB_UNAVAILABLE_FALLBACK_USER_ID
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.discovery_endpoints.skill_scope import (
    SkillScope,
    SkillScopeError,
    SkillScopeManager,
    SkillScopeTarget,
    default_skill_scope_manager,
    read_skill_scope_record,
    stamp_scope_manifest,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook, charge_skill_hub_publish
from litellm.repositories.plugin_publication import resolve_plugin_version
from litellm.types.proxy.auth.user_roles import LitellmUserRoles


@dataclass(frozen=True, slots=True)
class SkillMutationError:
    status: int
    message: str


def writer_error(caller: UserAPIKeyAuth) -> SkillMutationError | None:
    if is_proxy_admin(caller):
        return None
    if (
        not caller.user_id
        or caller.user_id == DB_UNAVAILABLE_FALLBACK_USER_ID
        or caller.user_role in (None, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
    ):
        return SkillMutationError(403, "Submitting a skill requires a writable user identity.")
    return None


def submission_owner(caller: UserAPIKeyAuth) -> str | None | SkillMutationError:
    if is_proxy_admin(caller) or caller.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY:
        return None
    if not caller.user_id or caller.user_id == DB_UNAVAILABLE_FALLBACK_USER_ID:
        return SkillMutationError(403, "Reading submissions requires a user identity.")
    return caller.user_id


def submission_editor(caller: UserAPIKeyAuth) -> str | SkillMutationError:
    error: Final = writer_error(caller)
    if error is not None:
        return error
    if not caller.user_id or caller.user_id == DB_UNAVAILABLE_FALLBACK_USER_ID:
        return SkillMutationError(403, "Editing submissions requires the original submitting user's identity.")
    return caller.user_id


async def archive_writer(caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> UserAPIKeyAuth:
    return await _charge_archive_request(caller, "publish")


async def draft_scanner(caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> UserAPIKeyAuth:
    return await _charge_archive_request(caller, "scan")


async def _charge_archive_request(caller: UserAPIKeyAuth, operation: Literal["publish", "scan"]) -> UserAPIKeyAuth:
    from litellm.proxy.proxy_server import proxy_logging_obj

    error: Final = writer_error(caller)
    if error is not None:
        raise HTTPException(error.status, error.message)
    limiter: Final = proxy_logging_obj.get_proxy_hook("parallel_request_limiter")
    if not isinstance(limiter, ParallelRequestLimiterHook):
        raise HTTPException(503, "Skills Hub requires the default v3 rate limiter")
    key_identity: Final = caller.api_key or caller.token
    identity: Final = (
        f"user:{caller.user_id}" if caller.user_id else f"key:{key_identity}" if key_identity else "local-admin"
    )
    bucket: Final = f"scan:{identity}" if operation == "scan" else identity
    result: Final = await charge_skill_hub_publish(limiter, hashlib.sha256(bucket.encode()).hexdigest())
    if result["overall_code"] == "OVER_LIMIT":
        actions: Final = "draft scans" if operation == "scan" else "uploads or imports"
        raise HTTPException(429, f"Skills Hub allows 10 {actions} per minute per user", headers={"Retry-After": "60"})
    return caller


async def write_target(
    name: str,
    updating: bool,
    uploads: PluginUploadStore | None,
    caller: UserAPIKeyAuth,
    expected_updated_at: datetime | None = None,
) -> PluginSnapshot | SkillMutationError | None:
    error: Final = writer_error(caller)
    if error is not None:
        return error
    if uploads is None:
        return SkillMutationError(503, "Skills Hub requires a connected database")
    existing: Final = await uploads.get_plugin(name)
    if updating and (existing is None or not (await resolve_skill_visibility(caller)).allows(existing)):
        return SkillMutationError(404, "Skill not found")
    if existing is not None and expected_updated_at is not None and existing.updated_at != expected_updated_at:
        return SkillMutationError(409, "The published skill changed. Reload it before submitting.")
    if not updating and existing is not None:
        return SkillMutationError(409, f"A skill named '{name}' already exists. Update the existing skill instead.")
    return existing


def publication_error(error: PluginPublicationError) -> SkillMutationError:
    return SkillMutationError({"invalid_version": 400, "conflict": 409, "not_found": 404}[error.kind], error.message)


async def _resolve_scoped_publication(
    publication: PluginPublication,
    existing: PluginSnapshot | None,
    caller: UserAPIKeyAuth,
    scope: SkillScope | None,
    team_id: str | None,
    scope_manager: SkillScopeManager,
) -> tuple[PluginPublication, SkillScopeTarget | None] | SkillMutationError:
    if scope is None and (existing is None or read_skill_scope_record(existing.manifest) is None):
        return publication, None
    resolved: Final = await scope_manager.resolve(scope, caller, team_id=team_id, existing=existing)
    if isinstance(resolved, SkillScopeError):
        return SkillMutationError(resolved.status, resolved.message)
    return (
        replace(
            publication,
            manifest=stamp_scope_manifest(publication.manifest, resolved),
            enabled=resolved.enabled,
        ),
        resolved,
    )


async def write_skill(
    publication: PluginPublication,
    existing: PluginSnapshot | None,
    uploads: PluginUploadStore,
    submissions: SkillSubmissionStore | None,
    caller: UserAPIKeyAuth,
    *,
    scope: SkillScope | None = None,
    team_id: str | None = None,
    scope_manager: SkillScopeManager = default_skill_scope_manager,
) -> PublishedPlugin | SkillSubmission | SkillMutationError:
    error: Final = writer_error(caller)
    if error is not None:
        return error
    scoped: Final = await _resolve_scoped_publication(publication, existing, caller, scope, team_id, scope_manager)
    if isinstance(scoped, SkillMutationError):
        return scoped
    effective_publication, scope_target = scoped
    validation: Final = resolve_plugin_version(
        effective_publication.version, None if existing is None else existing.version, updating=existing is not None
    )
    if isinstance(validation, PluginPublicationError):
        return publication_error(validation)
    expected: Final = None if existing is None else PluginPublicationBase(existing.id, existing.updated_at)
    immediate: Final = scope_target.immediate_publish if scope_target is not None else is_proxy_admin(caller)
    if immediate:
        published: Final = await uploads.publish(effective_publication, expected)
        if isinstance(published, PluginPublicationError):
            return publication_error(published)
        if scope_target is not None:
            await scope_manager.reconcile_grant(
                published.name,
                scope_target,
                previous_manifest=None if existing is None else existing.manifest,
            )
        return published
    if submissions is None or not caller.user_id:
        return SkillMutationError(503, "Skills Hub requires a connected database")
    submission: Final = await submissions.submit(effective_publication, caller.user_id, expected)
    return (
        SkillMutationError(429, submission.message) if isinstance(submission, SubmissionLimitExceeded) else submission
    )


async def _previous_manifest_for_review(
    submission_id: str,
    submissions: SkillSubmissionStore,
    scope_manager: SkillScopeManager,
    approve: bool,
) -> Mapping[str, object] | None:
    if not approve:
        return None
    pending: Final = await submissions.get(submission_id, None)
    if pending is None or pending.base_plugin_id is None:
        return None
    return await scope_manager.load_plugin_manifest(pending.proposal.name)


async def review_skill(
    submission_id: str,
    submissions: SkillSubmissionStore | None,
    caller: UserAPIKeyAuth,
    approve: bool,
    reason: str | None,
    publication_base_url: str | None = None,
    expected_revision: int | None = None,
    *,
    scope_manager: SkillScopeManager = default_skill_scope_manager,
) -> SubmissionReviewed | SkillMutationError:
    if not is_proxy_admin(caller):
        return SkillMutationError(403, "Only proxy admins may review skill submissions.")
    if submissions is None:
        return SkillMutationError(503, "Skills Hub requires a connected database")
    previous_manifest: Final = await _previous_manifest_for_review(submission_id, submissions, scope_manager, approve)
    result: Final = await submissions.review(
        submission_id,
        caller.user_id or "proxy-admin",
        approve,
        reason,
        publication_base_url=publication_base_url,
        expected_revision=expected_revision,
    )
    match result:
        case SubmissionMissing():
            return SkillMutationError(404, "Skill submission not found")
        case SubmissionConflict(message=message):
            return SkillMutationError(409, message)
        case PluginPublicationError(kind="invalid_version") as error:
            return publication_error(error)
        case PluginPublicationError(message=message):
            return SkillMutationError(409, message)
        case SubmissionReviewed():
            if approve and result.plugin is not None:
                await scope_manager.apply_grant_from_manifest(
                    result.plugin.name,
                    result.submission.proposal.manifest,
                    previous_manifest=previous_manifest,
                )
            return result
        case _:
            assert_never(result)
