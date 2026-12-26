"""Answers one `RustAuthStep` with the `PythonAuthHost` method it names. The sections split the match by auth path
to keep each one small. `gateway-auth-core/src/host.rs` groups the same methods by why each exists."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Final

import litellm
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.models.organization import LiteLLM_OrganizationTable
from litellm.models.team import LiteLLM_TeamTable
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import read_email_verified
from litellm.proxy.auth.host.facts import (
    AliasMissing,
    FetchUnreachable,
    FoundTeam,
    TeamFacts,
    TeamMissing,
    deactivated,
    key_facts,
    user_facts,
)
from litellm.proxy.auth.master_key_boot_check import master_key_is_disabled
from litellm.rust_bridge._rust import RustAuth, RustAuthStep
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.auth.host.python import PythonAuthHost


def _is_a_disabled_master_key(row: UserAPIKeyAuth) -> bool:
    """Whether ``row`` is the cached identity of a master key the proxy now runs without."""
    from litellm.proxy import proxy_server  # noqa: PLC0415  # proxy_server imports this module

    return (
        row.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
        and proxy_server.master_key is None
        and master_key_is_disabled(proxy_server.current_general_settings())
    )


def _key_row(call: RustAuth, row: UserAPIKeyAuth | None) -> None:
    if row is None or _is_a_disabled_master_key(row):
        call.key()
    else:
        call.key(key_facts(row), row)


def _team_read(
    read: FoundTeam | TeamMissing | AliasMissing,
) -> tuple[TeamFacts | TeamMissing | AliasMissing, LiteLLM_TeamTable | None]:
    match read:
        case FoundTeam(facts=facts, row=row):
            return facts, row
        case missing:
            return missing, None


def _org(call: RustAuth, org: LiteLLM_OrganizationTable | None) -> None:
    if org is None or org.organization_id is None:
        call.org()
    else:
        call.org(org.organization_id, org)


def _user(call: RustAuth, user: LiteLLM_UserTable | None) -> None:
    if user is None:
        call.user()
    else:
        call.user(user_facts(user), user)


async def _budget(call: RustAuth, check: Awaitable[None]) -> None:
    try:
        await check
    except litellm.BudgetExceededError as exceeded:
        call.budget_exceeded(exceeded)
        return
    call.reply_done()


async def _key_reads(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.CachedKey(hash=key_hash):
            _key_row(call, await host.cached_key(key_hash))
        case RustAuthStep.UiKey(token=token):
            _key_row(call, await host.ui_key(token))
        case RustAuthStep.DbKey(hash=key_hash, end_user=end_user):
            _key_row(call, await host.db_key(key_hash, end_user))
        case RustAuthStep.KeyOwner(user_id=user_id):
            owner: Final = await host.key_owner(user_id)
            call.key_owner(owner, deactivated=owner is not None and deactivated(owner))
        case RustAuthStep.CachedTeam(team_id=team_id):
            team: Final = await host.cached_team(team_id)
            call.cached_team(team, refreshed_at=team.last_refreshed_at)
        case RustAuthStep.KeyTeam(team_id=team_id):
            call.found_row(await host.key_team(team_id))
        case RustAuthStep.ObjectPermission(id=object_permission_id):
            call.found_row(await host.object_permission(object_permission_id))
        case RustAuthStep.Project(project_id=project_id):
            call.found_row(await host.project(project_id))
        case _:
            return False
    return True


async def _key_rebuilds(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.WithTeam(key=cached_key, team=cached_team):
            call.row(await host.with_team(cached_key, cached_team))
        case RustAuthStep.WithTempBudget(key=request_key):
            _key_row(call, await host.with_temp_budget(request_key))
        case RustAuthStep.NormalizeModel(key=request_key):
            await host.normalize_model(request_key)
            call.reply_done()
        case RustAuthStep.PrefetchIdentity(token=token, end_user_id=end_user_id):
            await host.prefetch_identity(token, end_user_id)
            call.reply_done()
        case RustAuthStep.PrefetchAuthObjects(key=request_key, end_user=end_user):
            await host.prefetch_auth_objects(request_key, end_user)
            call.reply_done()
        case RustAuthStep.EvictKey(hash=key_hash):
            await host.evict_key(key_hash)
            call.reply_done()
        case _:
            return False
    return True


async def _jwt_io(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.FetchJson(url=url):
            match await host.fetch_json(url):
                case FetchUnreachable(status=status):
                    call.fetch_unavailable(status)
                case document:
                    call.json(document)
        case RustAuthStep.FetchUserinfo(endpoint=endpoint, token=token):
            call.json(await host.fetch_userinfo(endpoint, token))
        case RustAuthStep.CachedDocument(key=key):
            call.json(await host.cached_document(key))
        case RustAuthStep.CacheDocument(key=key, value=value, ttl_seconds=ttl_seconds):
            await host.cache_document(key, value, ttl_seconds)
            call.reply_done()
        case RustAuthStep.CachedKeyMapping(claim_field=claim_field, claim_value=claim_value, issuer=issuer):
            call.json(await host.cached_key_mapping(claim_field, claim_value, issuer))
        case RustAuthStep.CacheKeyMapping(
            claim_field=claim_field, claim_value=claim_value, issuer=issuer, value=value, ttl_seconds=ttl_seconds
        ):
            await host.cache_key_mapping(claim_field, claim_value, issuer, value, ttl_seconds)
            call.reply_done()
        case RustAuthStep.ForgetKeyMapping(claim_field=claim_field, claim_value=claim_value, issuer=issuer):
            await host.forget_key_mapping(claim_field, claim_value, issuer)
            call.reply_done()
        case _:
            return False
    return True


async def _jwt_reads(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.Team(team_id=team_id, upsert=upsert):
            call.team(*_team_read(await host.team(team_id, upsert)))
        case RustAuthStep.TeamByAlias(alias=alias):
            call.team_alias(*_team_read(await host.team_by_alias(alias)))
        case RustAuthStep.GrantingTeam(team_id=team_id):
            call.team(*_team_read(await host.granting_team(team_id)))
        case RustAuthStep.BindTeamMember(team=team, roster=roster, user_id=user_id):
            call.team(*_team_read(await host.bind_team_member(team, roster, user_id)))
        case RustAuthStep.LoadTeamMembership(user_id=user_id, team_id=team_id):
            call.found_row(await host.load_team_membership(user_id, team_id))
        case RustAuthStep.User(
            user_id=user_id,
            user_email=user_email,
            sso_user_id=sso_user_id,
            upsert=upsert,
            email_verified=email_verified,
        ):
            _user(
                call,
                await host.user(user_id, user_email, sso_user_id, upsert, read_email_verified(email_verified)),
            )
        case RustAuthStep.ResolveUserIdentity(
            user_id=user_id,
            user_email=user_email,
            sso_user_id=sso_user_id,
            upsert=upsert,
            team_id=team_id,
            email_verified=email_verified,
        ):
            match await host.resolve_user_identity(
                user_id, user_email, sso_user_id, upsert, team_id, read_email_verified(email_verified)
            ):
                case (user, membership):
                    call.user(user_facts(user), user, membership=membership)
                case None:
                    call.user()
        case RustAuthStep.Org(org_id=org_id):
            _org(call, await host.org(org_id))
        case RustAuthStep.OrgByAlias(alias=alias):
            _org(call, await host.org_by_alias(alias))
        case RustAuthStep.JwtEndUser(end_user_id=end_user_id):
            call.row(await host.jwt_end_user(end_user_id))
        case _:
            return False
    return True


async def _jwt_writes(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.SetUserRole(user=user, role=role):
            call.row(await host.set_user_role(user, role))
        case RustAuthStep.PatchTeamMembership(user=user, add=add, remove=remove):
            call.row(await host.patch_team_membership(user, add, remove))
        case RustAuthStep.AddTeamMember(user_id=user_id, team_id=team_id):
            await host.add_team_member(user_id, team_id)
            call.reply_done()
        case _:
            return False
    return True


async def _key_mappings(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.KeyMappingHash(claim_field=claim_field, claim_value=claim_value, issuer=issuer):
            call.text(await host.key_mapping_hash(claim_field, claim_value, issuer))
        case RustAuthStep.KeyByHash(hash=key_hash):
            mapped: Final = await host.key_by_hash(key_hash)
            call.mapped_key(key_facts(mapped), mapped, user_email=mapped.user_email)
        case RustAuthStep.ReusableKeyHash(user_id=user_id, team_id=team_id):
            call.text(await host.reusable_key_hash(user_id, team_id))
        case RustAuthStep.CreateKeyMapping(
            claim_field=claim_field,
            claim_value=claim_value,
            issuer=issuer,
            behavior=behavior,
            existing_hash=existing_hash,
            team_id=team_id,
            user_id=user_id,
            org_id=org_id,
            agent_id=agent_id,
        ):
            token_hash, conflict = await host.create_key_mapping(
                claim_field, claim_value, issuer, behavior, existing_hash, team_id, user_id, org_id, agent_id
            )
            call.key_mapping(token_hash=token_hash, conflict=conflict)
        case _:
            return False
    return True


async def _agents(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.ManagedAgent(claims=claims):
            call.managed_agent(await host.managed_agent(claims))
        case RustAuthStep.RegisteredAgent(claim=claim):
            call.registered_agent(await host.registered_agent(claim))
        case RustAuthStep.RecordAgentAuthentication(agent=agent):
            call.agent_failure(await host.record_agent_authentication(agent))
        case _:
            return False
    return True


async def _budgets(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.EndUser(end_user_id=end_user_id):
            try:
                call.row(await host.end_user(end_user_id))
            except litellm.BudgetExceededError as exceeded:
                call.budget_exceeded(exceeded)
        case RustAuthStep.KeySkipsBudgetChecks(key=budget_key):
            call.reply_bool(await host.key_skips_budget_checks(budget_key))
        case RustAuthStep.TeamMemberBudget(key=budget_key, owner=owner):
            await _budget(call, host.team_member_budget(budget_key, owner))
        case RustAuthStep.KeyBudgets(key=budget_key, owner=owner, runs_inference_checks=runs_inference_checks):
            await _budget(call, host.key_budgets(budget_key, owner, runs_inference_checks))
        case RustAuthStep.ProxyBudgetAlert(key=budget_key):
            await host.proxy_budget_alert(budget_key)
            call.reply_done()
        case RustAuthStep.JwtUserModelBudget(user=user, user_id=user_id, team_id=team_id):
            await _budget(call, host.jwt_user_model_budget(user, user_id, team_id))
        case _:
            return False
    return True


async def _decisions(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> bool:
    match step:
        case RustAuthStep.CustomValidate(claims=claims):
            call.reply_bool(await host.custom_validate(claims))
        case RustAuthStep.ValidatedEndUserId(end_user_id=end_user_id):
            call.text(await host.validated_end_user_id(end_user_id))
        case RustAuthStep.TeamModelAccess(team=team, model=model):
            call.model_access(allowed=await host.team_model_access(team, model))
        case RustAuthStep.DelegatedAgentTeam(
            user_id=user_id,
            agent_id=agent_id,
            team_id=team_id,
            explicit_team=explicit_team,
            allowed_team_ids=allowed_team_ids,
        ):
            call.text(await host.delegated_agent_team(user_id, agent_id, team_id, explicit_team, allowed_team_ids))
        case _:
            return False
    return True


_SECTIONS: Final[tuple[Callable[[RustAuth, RustAuthStep, PythonAuthHost], Awaitable[bool]], ...]] = (
    _key_reads,
    _key_rebuilds,
    _jwt_io,
    _jwt_reads,
    _jwt_writes,
    _key_mappings,
    _agents,
    _budgets,
    _decisions,
)


async def answer(call: RustAuth, step: RustAuthStep, host: PythonAuthHost) -> None:
    for section in _SECTIONS:
        if await section(call, step, host):
            return
    raise RuntimeError(f"rust auth asked an unknown question: {step!r}")
