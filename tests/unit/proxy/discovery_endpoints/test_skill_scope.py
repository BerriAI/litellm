from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.models.plugin_upload import (
    PluginPublication,
    PluginPublicationBase,
    PluginSnapshot,
    PublishedPlugin,
)
from litellm.models.skill_submission import (
    SkillProposal,
    SkillSubmission,
    SubmissionReviewed,
)
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, Member, UserAPIKeyAuth
from litellm.proxy.discovery_endpoints.skill_hub_mutations import SkillMutationError, review_skill, write_skill
from litellm.proxy.discovery_endpoints.skill_scope import (
    SkillScopeManager,
    read_skill_scope,
    stamp_scope_manifest,
)
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

FIXED_TIME = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)


def _caller(
    *,
    user_id: str | None = "user-1",
    role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER,
    team_id: str | None = None,
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-test-caller",
        user_id=user_id,
        user_role=role,
        team_id=team_id,
    )


def _publication(name: str = "eng-blog-post", version: str | None = "1.0.0") -> PluginPublication:
    return PluginPublication(
        name=name,
        version=version,
        description="Write LiteLLM engineering blog posts.",
        manifest={"name": name, "source": {"source": "archive", "url": "https://gw/a.zip", "sha256": "abc"}},
        created_by="user-1",
    )


@dataclass
class _FakeObjectPermission:
    object_permission_id: str
    skills: list[str]


@dataclass
class _FakeUserRow:
    user_id: str
    object_permission_id: str | None = None


@dataclass
class _FakeTeamRow:
    team_id: str
    object_permission_id: str | None = None


class _FakePrisma:
    def __init__(self) -> None:
        self.users: dict[str, _FakeUserRow] = {}
        self.teams: dict[str, _FakeTeamRow] = {}
        self.permissions: dict[str, _FakeObjectPermission] = {}
        self.db = SimpleNamespace(
            litellm_usertable=SimpleNamespace(
                find_unique=self._find_user,
                update=self._update_user,
            ),
            litellm_teamtable=SimpleNamespace(
                find_unique=self._find_team,
                update=self._update_team,
            ),
            litellm_objectpermissiontable=SimpleNamespace(
                find_unique=self._find_perm,
                create=self._create_perm,
                update=self._update_perm,
            ),
        )

    async def _find_user(self, *, where: dict[str, str]) -> _FakeUserRow | None:
        return self.users.get(where["user_id"])

    async def _update_user(self, *, where: dict[str, str], data: dict[str, str]) -> _FakeUserRow:
        row = self.users[where["user_id"]]
        row.object_permission_id = data["object_permission_id"]
        return row

    async def _find_team(self, *, where: dict[str, str]) -> _FakeTeamRow | None:
        return self.teams.get(where["team_id"])

    async def _update_team(self, *, where: dict[str, str], data: dict[str, str]) -> _FakeTeamRow:
        row = self.teams[where["team_id"]]
        row.object_permission_id = data["object_permission_id"]
        return row

    async def _find_perm(self, *, where: dict[str, str]) -> _FakeObjectPermission | None:
        return self.permissions.get(where["object_permission_id"])

    async def _create_perm(self, *, data: dict[str, object]) -> _FakeObjectPermission:
        perm_id = str(data["object_permission_id"])
        raw_skills = data.get("skills", [])
        skills = [str(s) for s in raw_skills] if isinstance(raw_skills, list) else []
        row = _FakeObjectPermission(object_permission_id=perm_id, skills=skills)
        self.permissions[perm_id] = row
        return row

    async def _update_perm(self, *, where: dict[str, str], data: dict[str, object]) -> _FakeObjectPermission:
        row = self.permissions[where["object_permission_id"]]
        raw_skills = data.get("skills", [])
        row.skills = [str(s) for s in raw_skills] if isinstance(raw_skills, list) else []
        return row


class _FakeUploadStore:
    def __init__(self) -> None:
        self.published: list[PluginPublication] = []

    async def publish(
        self, publication: PluginPublication, expected: PluginPublicationBase | None = None
    ) -> PublishedPlugin:
        self.published.append(publication)
        return PublishedPlugin(
            id="plug-1",
            name=publication.name,
            version=publication.version or "1.0.0",
            enabled=True if publication.enabled is None else publication.enabled,
            updated_at=FIXED_TIME,
            created_at=FIXED_TIME,
            created_by=publication.created_by,
        )


class _FakeSubmissionStore:
    def __init__(self) -> None:
        self.submitted: list[PluginPublication] = []

    async def submit(
        self,
        publication: PluginPublication,
        submitted_by: str,
        expected: PluginPublicationBase | None = None,
    ) -> SkillSubmission:
        self.submitted.append(publication)
        return SkillSubmission(
            id="sub-1",
            plugin_name=publication.name,
            operation="create" if expected is None else "update",
            status="pending_review",
            proposal=SkillProposal(
                name=publication.name,
                version=publication.version,
                description=publication.description,
                manifest=publication.manifest,
            ),
            has_archive=True,
            submitted_by=submitted_by,
            created_at=FIXED_TIME,
            base_plugin_id=expected.id if expected else None,
            base_updated_at=expected.updated_at if expected else None,
            reviewed_by=None,
            reviewed_at=None,
            rejection_reason=None,
            revision=1,
        )

    async def get(self, submission_id: str, submitted_by: str | None) -> SkillSubmission | None:
        if not self.submitted:
            return None
        pub = self.submitted[-1]
        return SkillSubmission(
            id=submission_id,
            plugin_name=pub.name,
            operation="create",
            status="pending_review",
            proposal=SkillProposal(
                name=pub.name,
                version=pub.version,
                description=pub.description,
                manifest=pub.manifest,
            ),
            has_archive=True,
            submitted_by="user-member",
            created_at=FIXED_TIME,
            base_plugin_id=None,
            base_updated_at=None,
            reviewed_by=None,
            reviewed_at=None,
            rejection_reason=None,
            revision=1,
        )

    async def review(
        self,
        submission_id: str,
        reviewer: str,
        approve: bool,
        reason: str | None = None,
        publication_base_url: str | None = None,
        expected_revision: int | None = None,
    ) -> SubmissionReviewed:
        pub = self.submitted[-1]
        sub = SkillSubmission(
            id=submission_id,
            plugin_name=pub.name,
            operation="create",
            status="approved" if approve else "rejected",
            proposal=SkillProposal(
                name=pub.name,
                version=pub.version,
                description=pub.description,
                manifest=pub.manifest,
            ),
            has_archive=True,
            submitted_by="user-member",
            created_at=FIXED_TIME,
            base_plugin_id=None,
            base_updated_at=None,
            reviewed_by=reviewer,
            reviewed_at=FIXED_TIME,
            rejection_reason=reason,
            revision=2,
        )
        published = PublishedPlugin(
            id="plug-team-1",
            name=pub.name,
            version=pub.version or "1.0.0",
            enabled=False,
            updated_at=FIXED_TIME,
            created_at=FIXED_TIME,
            created_by="user-member",
        )
        return SubmissionReviewed(submission=sub, plugin=published if approve else None)


@pytest.mark.asyncio
async def test_personal_scope_publishes_private_and_grants_user_without_admin_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_prisma = _FakePrisma()
    fake_prisma.users["user-1"] = _FakeUserRow(user_id="user-1")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock(async_delete_cache=AsyncMock()))

    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    result = await write_skill(
        _publication(),
        None,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="user-1", role=LitellmUserRoles.INTERNAL_USER),
        scope="personal",
    )

    assert isinstance(result, PublishedPlugin), f"expected immediate PublishedPlugin, got {result}"
    assert result.enabled is False
    assert len(submissions.submitted) == 0
    perm_id = fake_prisma.users["user-1"].object_permission_id
    assert perm_id is not None
    assert fake_prisma.permissions[perm_id].skills == ["eng-blog-post"]
    assert read_skill_scope(uploads.published[0].manifest, enabled=result.enabled) == "personal"


@pytest.mark.asyncio
async def test_personal_scope_rejects_updating_org_skill_by_non_admin() -> None:
    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    existing_org = PluginSnapshot(
        id="plug-org",
        name="eng-blog-post",
        version="1.0.0",
        description="Org skill",
        manifest={"name": "eng-blog-post"},
        enabled=True,
        created_at=FIXED_TIME,
        updated_at=FIXED_TIME,
        created_by="admin-1",
    )

    result = await write_skill(
        _publication(version="1.0.1"),
        existing_org,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="user-1", role=LitellmUserRoles.INTERNAL_USER),
        scope="personal",
    )

    assert isinstance(result, SkillMutationError)
    assert result.status == 403
    assert len(uploads.published) == 0


@pytest.mark.asyncio
async def test_personal_scope_allows_owner_to_update_own_personal_skill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_prisma = _FakePrisma()
    fake_prisma.users["user-1"] = _FakeUserRow(user_id="user-1", object_permission_id="perm-1")
    fake_prisma.permissions["perm-1"] = _FakeObjectPermission("perm-1", ["eng-blog-post"])
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock(async_delete_cache=AsyncMock()))

    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    existing_personal = PluginSnapshot(
        id="plug-p1",
        name="eng-blog-post",
        version="1.0.0",
        description="Personal skill",
        manifest={"name": "eng-blog-post", "_litellm_scope": {"scope": "personal", "owner_user_id": "user-1"}},
        enabled=False,
        created_at=FIXED_TIME,
        updated_at=FIXED_TIME,
        created_by="user-1",
    )

    result = await write_skill(
        _publication(version="1.0.1"),
        existing_personal,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="user-1", role=LitellmUserRoles.INTERNAL_USER),
        scope="personal",
    )

    assert isinstance(result, PublishedPlugin)
    assert result.version == "1.0.1"
    assert result.enabled is False
    assert fake_prisma.permissions["perm-1"].skills == ["eng-blog-post"]


@pytest.mark.asyncio
async def test_team_scope_publishes_immediately_for_team_admin_and_grants_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_prisma = _FakePrisma()
    fake_prisma.teams["team-eng"] = _FakeTeamRow(team_id="team-eng")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock(async_delete_cache=AsyncMock()))

    team_obj = LiteLLM_TeamTable(
        team_id="team-eng",
        members_with_roles=[Member(user_id="user-admin", role="admin")],
    )
    manager = SkillScopeManager()
    monkeypatch.setattr(manager, "_load_team", AsyncMock(return_value=team_obj))

    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    result = await write_skill(
        _publication(name="team-guide"),
        None,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="user-admin", role=LitellmUserRoles.INTERNAL_USER, team_id="team-eng"),
        scope="team",
        scope_manager=manager,
    )

    assert isinstance(result, PublishedPlugin)
    assert result.enabled is False
    perm_id = fake_prisma.teams["team-eng"].object_permission_id
    assert perm_id is not None
    assert fake_prisma.permissions[perm_id].skills == ["team-guide"]
    assert read_skill_scope(uploads.published[0].manifest, enabled=False) == "team"


@pytest.mark.asyncio
async def test_team_scope_queues_submission_for_member_and_grants_on_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_prisma = _FakePrisma()
    fake_prisma.teams["team-eng"] = _FakeTeamRow(team_id="team-eng")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock(async_delete_cache=AsyncMock()))

    team_obj = LiteLLM_TeamTable(
        team_id="team-eng",
        members_with_roles=[Member(user_id="user-member", role="user")],
    )
    manager = SkillScopeManager()
    monkeypatch.setattr(manager, "_load_team", AsyncMock(return_value=team_obj))

    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    pending = await write_skill(
        _publication(name="team-playbook"),
        None,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="user-member", role=LitellmUserRoles.INTERNAL_USER, team_id="team-eng"),
        scope="team",
        scope_manager=manager,
    )

    assert isinstance(pending, SkillSubmission)
    assert fake_prisma.teams["team-eng"].object_permission_id is None

    reviewed = await review_skill(
        pending.id,
        submissions,  # type: ignore[arg-type]
        _caller(user_id="proxy-admin", role=LitellmUserRoles.PROXY_ADMIN),
        approve=True,
        reason=None,
        scope_manager=manager,
    )

    assert isinstance(reviewed, SubmissionReviewed)
    perm_id = fake_prisma.teams["team-eng"].object_permission_id
    assert perm_id is not None
    assert fake_prisma.permissions[perm_id].skills == ["team-playbook"]


@pytest.mark.asyncio
async def test_team_scope_rejects_non_member(monkeypatch: pytest.MonkeyPatch) -> None:
    team_obj = LiteLLM_TeamTable(
        team_id="team-eng",
        members_with_roles=[Member(user_id="someone-else", role="admin")],
    )
    manager = SkillScopeManager()
    monkeypatch.setattr(manager, "_load_team", AsyncMock(return_value=team_obj))

    result = await write_skill(
        _publication(name="team-secret"),
        None,
        _FakeUploadStore(),  # type: ignore[arg-type]
        _FakeSubmissionStore(),  # type: ignore[arg-type]
        _caller(user_id="outsider", role=LitellmUserRoles.INTERNAL_USER),
        scope="team",
        team_id="team-eng",
        scope_manager=manager,
    )

    assert isinstance(result, SkillMutationError)
    assert result.status == 403


def test_read_skill_scope_distinguishes_scopes_and_legacy_private() -> None:
    personal_manifest = stamp_scope_manifest(
        {"name": "a"},
        SkillScopeManager()._resolve_personal(_caller(user_id="u1"), None),  # type: ignore[arg-type]
    )
    org_manifest = stamp_scope_manifest(
        {"name": "b"},
        SkillScopeManager()._resolve_org(_caller(user_id="admin-1", role=LitellmUserRoles.PROXY_ADMIN)),
    )
    assert read_skill_scope(personal_manifest, enabled=False) == "personal"
    assert read_skill_scope(org_manifest, enabled=True) == "org"
    assert read_skill_scope({"name": "legacy-public"}, enabled=True) is None
    assert read_skill_scope({"name": "legacy-private"}, enabled=False) is None


@pytest.mark.asyncio
async def test_implicit_update_preserves_unpublished_org_skill_disabled() -> None:
    uploads = _FakeUploadStore()
    submissions = _FakeSubmissionStore()
    unpublished_org = PluginSnapshot(
        id="plug-org-unpub",
        name="org-draft",
        version="1.0.0",
        description="Unpublished org skill",
        manifest={"name": "org-draft", "_litellm_scope": {"scope": "org"}},
        enabled=False,
        created_at=FIXED_TIME,
        updated_at=FIXED_TIME,
        created_by="proxy-admin",
    )
    result = await write_skill(
        _publication(name="org-draft", version="1.0.1"),
        unpublished_org,
        uploads,  # type: ignore[arg-type]
        submissions,  # type: ignore[arg-type]
        _caller(user_id="proxy-admin", role=LitellmUserRoles.PROXY_ADMIN),
        scope=None,
    )

    assert isinstance(result, PublishedPlugin)
    assert result.enabled is False
    assert uploads.published[0].enabled is False


@pytest.mark.asyncio
async def test_team_scope_transfer_revokes_previous_team_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_prisma = _FakePrisma()
    fake_prisma.permissions["perm-a"] = _FakeObjectPermission(
        object_permission_id="perm-a", skills=["shared-skill", "keep-me"]
    )
    fake_prisma.teams["team-a"] = _FakeTeamRow(team_id="team-a", object_permission_id="perm-a")
    fake_prisma.teams["team-b"] = _FakeTeamRow(team_id="team-b")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock(async_delete_cache=AsyncMock()))

    existing_team_a = PluginSnapshot(
        id="plug-team-a",
        name="shared-skill",
        version="1.0.0",
        description="Team A skill",
        manifest={"name": "shared-skill", "_litellm_scope": {"scope": "team", "owner_team_id": "team-a"}},
        enabled=False,
        created_at=FIXED_TIME,
        updated_at=FIXED_TIME,
        created_by="proxy-admin",
    )
    uploads = _FakeUploadStore()
    result = await write_skill(
        _publication(name="shared-skill", version="1.0.1"),
        existing_team_a,
        uploads,  # type: ignore[arg-type]
        _FakeSubmissionStore(),  # type: ignore[arg-type]
        _caller(user_id="proxy-admin", role=LitellmUserRoles.PROXY_ADMIN),
        scope="team",
        team_id="team-b",
    )

    assert isinstance(result, PublishedPlugin)
    assert fake_prisma.permissions["perm-a"].skills == ["keep-me"]
    perm_b = fake_prisma.teams["team-b"].object_permission_id
    assert perm_b is not None
    assert fake_prisma.permissions[perm_b].skills == ["shared-skill"]


@pytest.mark.asyncio
async def test_virtual_key_visibility_includes_user_personal_skill_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_UserTable
    from litellm.proxy.anthropic_endpoints.claude_code_endpoints.claude_code_skill_access import (
        AccessGroupSkills,
        resolve_skill_visibility,
    )

    user_obj = LiteLLM_UserTable(user_id="user-1", object_permission_id="perm-u1")
    perm_obj = LiteLLM_ObjectPermissionTable(object_permission_id="perm-u1", skills=["eng-blog-post"])
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(
        "litellm.proxy.auth.auth_checks.get_user_object",
        AsyncMock(return_value=user_obj),
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.auth_checks.get_object_permission",
        AsyncMock(return_value=perm_obj),
    )

    caller = _caller(user_id="user-1", role=LitellmUserRoles.INTERNAL_USER)
    visibility = await resolve_skill_visibility(caller, AsyncMock(return_value=AccessGroupSkills()))
    assert "eng-blog-post" in visibility.granted

    # Team-admin-minted llm_api member key must NOT inherit the member's personal skills.
    delegated_team_key = UserAPIKeyAuth(
        api_key="sk-team-member",
        user_id="user-1",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-eng",
        allowed_routes=["llm_api_routes"],
        created_by="team-admin-1",
    )
    team_visibility = await resolve_skill_visibility(delegated_team_key, AsyncMock(return_value=AccessGroupSkills()))
    assert "eng-blog-post" not in team_visibility.granted
