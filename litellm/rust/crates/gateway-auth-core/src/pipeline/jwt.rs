use jiff::Timestamp;
use litellm_config::{LitellmRole, RbacRole, UnregisteredJwtClientBehavior as Behavior};
use serde_json::{Map, Value};

use crate::{
    Affiliation, AgentIdentityFailure, AuthHost, Error, Holder, JwtDenial, Named, Rows, TeamDenial,
    Token,
    authn::jwt::{
        self, Claims, JwtRequest, JwtSettings, KeyOrigin, MappedJwt,
        mapping::{self, Mapping, Pending, Resolved},
    },
    authz::{RoutePolicy, Target},
    commit::{self, Grant, Grants},
    host::{KeyRow, UserRow},
    identity::{
        Caller, CallerKind, Principal,
        jwt::{
            AgentMode, AutoRegisteredJwt, ClaimIdentity, JwtIdentity, JwtMapping, JwtOutcome,
            Provisioning, Team, TeamSettings, User, UserInfo, agent, caller, claims, org,
            team::{self, Joined},
            user::{self, ResolvedUser},
        },
        key::project,
    },
};

/// An identity and the grants it earned, which `commit` writes once nothing refuses the request.
struct Authorized<R: Rows> {
    identity: JwtIdentity<R>,
    grants: Grants<R>,
    /// A key minted now would carry a team its user was not let into, so no key is minted
    /// until a request that joins the team registers the claim.
    join_withheld: bool,
}

/// The builder's JWT block: the token, the key it maps to, the operator's check, then who it
/// acts as and what it may call, then the grants and the user's per-model budget.
pub(crate) async fn build<H: AuthHost>(
    host: &H,
    token: &Token,
    request: &JwtRequest<'_>,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
) -> Result<JwtOutcome<H::Rows>, Error> {
    let claims = jwt::decode(host, token, settings, request.now).await?;
    let pending = match mapping::mapped_key(host, &claims, settings).await? {
        Mapping::Mapped(outcome) => return Ok(*outcome),
        Mapping::Pending(pending) => Some(pending),
        Mapping::Unmapped => None,
    };
    jwt::custom_validate(host, &claims, settings).await?;
    let provisioning = Some(Provisioning::from(settings));
    let authorized = authorize(host, &claims, request, settings, policy, provisioning).await?;
    match pending {
        Some(pending) => register(host, authorized, &pending, settings).await,
        None => {
            commit::apply(host, authorized.grants).await?;
            check_budget_and_finish(host, authorized.identity).await
        }
    }
}

/// `JWTAuthManager.authorize_jwt`. `auth_builder` passes the configured provisioning; the MCP
/// token flows pass `None`.
pub(crate) async fn authorize_jwt<H: AuthHost>(
    host: &H,
    token: &Token,
    request: &JwtRequest<'_>,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
    provisioning: Option<Provisioning>,
    audience_override: Option<&[String]>,
) -> Result<JwtIdentity<H::Rows>, Error> {
    let claims =
        jwt::decode_with_audience(host, token, settings, request.now, audience_override).await?;
    jwt::custom_validate(host, &claims, settings).await?;
    let Authorized {
        identity, grants, ..
    } = authorize(host, &claims, request, settings, policy, provisioning).await?;
    commit::apply(host, grants).await?;
    Ok(identity)
}

/// `JWTAuthManager.authenticate_jwt`, then `_resolve_jwt_to_virtual_key` without provisioning.
pub(crate) async fn resolve_mapping<H: AuthHost>(
    host: &H,
    token: &Token,
    now: Timestamp,
    settings: &JwtSettings,
) -> Result<JwtMapping<KeyRow<H>>, Error> {
    let claims = jwt::decode(host, token, settings, now).await?;
    jwt::custom_validate(host, &claims, settings).await?;
    Ok(match mapping::resolve(host, &claims, settings).await? {
        Resolved::Key(key) => JwtMapping::Key(Box::new(key)),
        Resolved::Pending(_) => JwtMapping::Pending,
        Resolved::Unmapped => JwtMapping::Unmapped,
    })
}

/// `JWTAuthManager.resolve_identity`
pub(crate) async fn resolve_identity<H: AuthHost>(
    host: &H,
    token: &Token,
    now: Timestamp,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
) -> Result<ClaimIdentity<UserRow<H>>, Error> {
    let claims = jwt::decode(host, token, settings, now).await?;
    jwt::custom_validate(host, &claims, settings).await?;
    policy.claimed_email(&claims::user_info(&claims, settings))?;
    let (identity, _) = user::claim_identity(host, &claims, settings).await?;
    Ok(identity)
}

/// What a caller claims about itself before any read: the user id an RBAC role rebinds to its
/// object id, and the team an RBAC team token names.
fn claimed_ids<R: Rows>(
    caller: &Caller<R>,
    info: &UserInfo,
    claims: &Claims,
    settings: &JwtSettings,
) -> (Option<String>, Option<String>) {
    if caller.agent.is_some() {
        return (None, info.user_id.clone());
    }
    let object_id = claims::object_id(claims, settings).filter(|text| !text.is_empty());
    let user_id = claims::effective_user_id(
        &settings.user_id_affixes,
        caller.rbac_role,
        object_id.as_deref(),
        info.user_id.clone(),
    );
    let team_id = object_id.filter(|_| caller.rbac_role == Some(RbacRole::Team));
    (team_id, user_id)
}

async fn refuse_deactivated_original<H: AuthHost>(
    host: &H,
    caller: &Caller<H::Rows>,
    original_user_id: Option<&str>,
) -> Result<(), Error> {
    let Some(original_user_id) = original_user_id else {
        return Ok(());
    };
    if !Error::absent_unless_declined(host.find_key_owner(original_user_id).await)?
        .is_some_and(|row| row.deactivated)
    {
        return Ok(());
    }
    Err(match caller.agent {
        Some(_) => JwtDenial::AgentIdentity(AgentIdentityFailure {
            policy_unavailable: false,
            message: "The delegated person has been deactivated".to_owned(),
        }),
        None => JwtDenial::UserDeactivated {
            user_id: Some(original_user_id.to_owned()),
        },
    }
    .into())
}

/// `JWTAuthManager.authorize_jwt` after `authenticate_jwt`: the caller and what it may call, then
/// a proxy admin's or an autonomous agent's identity, or the team, organization and user behind
/// anyone else, each check as soon as what it reads exists.
async fn authorize<H: AuthHost>(
    host: &H,
    claims: &Claims,
    request: &JwtRequest<'_>,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
    provisioning: Option<Provisioning>,
) -> Result<Authorized<H::Rows>, Error> {
    let target = Target::from(request);
    let caller = caller::resolve_caller(host, claims, settings).await?;
    policy.credential(&caller, &target)?;
    let info = match &caller.agent {
        Some(agent) => UserInfo {
            user_id: agent.user_id.clone(),
            ..UserInfo::default()
        },
        None => claims::user_info(claims, settings),
    };
    policy.email_domain(&caller, &info)?;
    let grants = match &caller.agent {
        Some(agent) => Grants::default().with(Grant::RecordAgentAuthentication(agent.row.clone())),
        None => Grants::default(),
    };
    if let (CallerKind::ManagedAgent(AgentMode::Autonomous), Some(agent)) =
        (caller.kind, caller.agent.clone())
    {
        let identity = agent::autonomous_identity::<H::Rows>(claims.0.clone(), agent);
        return Ok(Authorized {
            identity,
            grants,
            join_withheld: false,
        });
    }
    if caller.kind == CallerKind::ProxyAdmin {
        let identity = admin(
            host,
            claims,
            caller,
            info,
            request,
            settings,
            policy,
            provisioning,
        )
        .await?;
        return Ok(Authorized {
            identity,
            grants,
            join_withheld: false,
        });
    }
    let principal = resolve_jwt_principal(
        host,
        claims,
        caller,
        info,
        request,
        settings,
        policy,
        provisioning,
        grants,
    )
    .await?;
    policy.principal(&principal, &target)?;
    Ok(identity_of(claims.0.clone(), principal))
}

/// A proxy admin's identity: the header team on LLM routes and the admin's user row.
#[expect(
    clippy::too_many_arguments,
    reason = "each stage input is read once, where the admin branch of `authorize_jwt` reads it"
)]
async fn admin<H: AuthHost>(
    host: &H,
    claims: &Claims,
    caller: Caller<H::Rows>,
    info: UserInfo,
    request: &JwtRequest<'_>,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
    provisioning: Option<Provisioning>,
) -> Result<JwtIdentity<H::Rows>, Error> {
    if provisioning.is_none() {
        policy.claimed_email(&info)?;
    }
    let (_, user_id) = claimed_ids(&caller, &info, claims, settings);
    let team_id_upsert = provisioning.is_some_and(|provisioning| provisioning.team_id_upsert);
    let team = team::admin_header_team(
        host,
        request.team_header,
        request.runs_inference_checks,
        team_id_upsert,
    )
    .await?;
    let original_user_id =
        claims::original_user_id(claims, settings, caller.rbac_role, user_id.as_deref());
    refuse_deactivated_original(host, &caller, original_user_id.as_deref()).await?;
    let user = user::admin_user(
        host,
        claims,
        settings,
        provisioning,
        user_id.as_deref(),
        info.user_email.as_deref(),
    )
    .await?;
    if user.as_ref().is_some_and(|user| user.deactivated) {
        return Err(JwtDenial::UserDeactivated { user_id }.into());
    }
    let member_id = user
        .as_ref()
        .map(|user| user.user_id.as_str())
        .filter(|id| !id.is_empty())
        .or(user_id.as_deref());
    let team = bind_team_member(host, team, member_id).await?;
    let org_id = claims::org_id(claims, settings);
    Ok(JwtIdentity {
        claims: claims.0.clone(),
        is_proxy_admin: true,
        affiliation: Affiliation {
            holder: Holder::new(
                Named::of(user_id.clone(), user.map(|user| user.row)),
                team.as_ref()
                    .map(|team| (crate::Team::Row(team.row.clone()), None)),
            ),
            org: Named::of(org_id.clone(), None),
            project: None,
        },
        user_id,
        original_user_id,
        user_email: info.user_email,
        team_id: team.map(|team| team.team_id),
        org_id,
        end_user_id: None,
        agent_id: caller.agent_id,
        managed_agent: None,
        end_user: None,
    })
}

/// The team, organization, user and end user behind a caller that is neither a proxy admin nor
/// an autonomous agent, with the grants it earns.
#[expect(
    clippy::too_many_arguments,
    reason = "each stage input is read once, where `authorize_jwt` reads it"
)]
async fn resolve_jwt_principal<H: AuthHost>(
    host: &H,
    claims: &Claims,
    caller: Caller<H::Rows>,
    info: UserInfo,
    request: &JwtRequest<'_>,
    settings: &JwtSettings,
    policy: &RoutePolicy<'_>,
    provisioning: Option<Provisioning>,
    grants: Grants<H::Rows>,
) -> Result<Principal<H::Rows>, Error> {
    let target = Target::from(request);
    let (rbac_team_id, user_id) = claimed_ids(&caller, &info, claims, settings);
    let provisioned = provisioning.filter(|_| caller.agent.is_none());
    let team_id_upsert = provisioning.is_some_and(|provisioning| provisioning.team_id_upsert);
    let team_settings = TeamSettings::from(&settings.config);
    let eligibility = policy.team_eligibility(&target);

    let claimed = team::claimed_team(
        host,
        claims,
        request,
        settings,
        rbac_team_id,
        team_id_upsert,
        &eligibility,
    )
    .await?;
    let granting = agent::delegated_team(host, caller.agent.as_ref(), &claimed, settings).await?;
    policy.granting_team(granting.as_deref(), claimed.team_id.as_deref(), &target)?;
    let (selected_team_id, selected_team) =
        team::select_acting_team(host, granting, &claimed).await?;
    policy.team(selected_team_id.as_deref(), selected_team.as_ref(), &target)?;

    let org = org::read(host, claims, settings).await?;
    let upsert = provisioned.is_some_and(|provisioning| provisioning.user_id_upsert);
    let original_user_id =
        claims::original_user_id(claims, settings, caller.rbac_role, user_id.as_deref());
    refuse_deactivated_original(host, &caller, original_user_id.as_deref()).await?;
    let ResolvedUser {
        user,
        user_id,
        membership: selected_membership,
    } = user::resolve_user(
        host,
        user_id.as_deref(),
        original_user_id.as_deref(),
        info.user_email.as_deref(),
        claims::email_verified(claims),
        upsert,
        selected_team_id.as_deref(),
        &settings.user_id_affixes,
    )
    .await?;
    if user.as_ref().is_some_and(|user| user.deactivated) {
        return Err(JwtDenial::UserDeactivated { user_id }.into());
    }
    let end_user_id = claims::end_user_id(claims, settings);
    let end_user = match end_user_id.as_deref().filter(|text| !text.is_empty()) {
        Some(end_user_id) => Some(host.find_jwt_end_user(end_user_id).await?),
        None => None,
    };
    let (org_id, org) = match org {
        Some(org) => (Some(org.organization_id), Some(org.row)),
        None => (claims::org_id(claims, settings), None),
    };
    let user = match user {
        Some(user)
            if provisioned.is_some()
                && settings.config.sync_user_role_and_teams
                && settings.has_db =>
        {
            Some(user::sync_user(host, claims, user, settings).await?)
        }
        user => user,
    };
    let user_teams = user
        .as_ref()
        .map(|user| user.teams.as_slice())
        .unwrap_or_default();

    let (team_id, team, membership) = match selected_team_id {
        None if claimed.db_fallback => {
            let found = team::db_team_fallback(
                host,
                user_teams,
                user_id.as_deref(),
                request.model,
                &eligibility,
                team_id_upsert,
                team_settings,
            )
            .await?;
            if let Some(found) = &found {
                policy.team(Some(&found.team.team_id), Some(&found.team), &target)?;
            }
            to_joined_team(found)
        }
        None => match (
            team::single_team_fallback(host, user_teams, user_id.as_deref(), team_id_upsert)
                .await?,
            &claimed.unreadable_claim,
        ) {
            (None, Some(team_id)) if !is_proxy_admin(&caller, user.as_ref()) => {
                return Err(TeamDenial::TeamNotFound {
                    team_id: team_id.clone(),
                }
                .into());
            }
            (fallback, _) => to_joined_team(fallback),
        },
        Some(selected) => (Some(selected), selected_team, selected_membership),
    };
    let member_id = user.as_ref().map(|user| user.user_id.as_str());
    let grant_team = if provisioned.is_some() && member_id != user_id.as_deref() {
        bind_team_member(host, team.clone(), member_id).await?
    } else {
        None
    };
    let team = bind_team_member(host, team, user_id.as_deref()).await?;
    let joining = match (provisioned, &user, grant_team.as_ref().or(team.as_ref())) {
        (Some(_), Some(user), Some(team)) if !team.members.contains(&user.user_id) => {
            Some((user, team))
        }
        _ => None,
    };
    let join_withheld = joining.is_some() && !policy.team_grants_route(&target);
    let grants = match joining {
        Some((user, team)) if !join_withheld => grants.with(Grant::AddTeamMember {
            user_id: user.user_id.clone(),
            team_id: team.team_id.clone(),
        }),
        _ => grants,
    };
    Ok(Principal {
        caller,
        user_id,
        original_user_id,
        user_email: info.user_email,
        user,
        team_id,
        team,
        membership,
        header_team: claimed.header_team,
        org_id,
        org,
        end_user_id,
        end_user,
        grants,
        join_withheld,
    })
}

async fn bind_team_member<H: AuthHost>(
    host: &H,
    team: Option<Team<crate::host::TeamRow<H>>>,
    user_id: Option<&str>,
) -> Result<Option<Team<crate::host::TeamRow<H>>>, Error> {
    match (team, user_id) {
        (Some(team), Some(user_id)) => host.bind_team_member(team, user_id).await.map(Some),
        (team, _) => Ok(team),
    }
}

fn is_proxy_admin<R: Rows>(caller: &Caller<R>, user: Option<&User<R::User>>) -> bool {
    caller.agent.is_none()
        && user.is_some_and(|user| {
            user.user_role.as_deref() == Some(<&str>::from(LitellmRole::ProxyAdmin))
        })
}

fn identity_of<R: Rows>(claims: Map<String, Value>, principal: Principal<R>) -> Authorized<R> {
    let Principal {
        caller,
        user_id,
        original_user_id,
        user_email,
        user,
        team_id,
        team,
        membership,
        header_team: _,
        org_id,
        org,
        end_user_id,
        end_user,
        grants,
        join_withheld,
    } = principal;
    let is_proxy_admin = is_proxy_admin(&caller, user.as_ref());
    let user_email = user
        .as_ref()
        .and_then(|user| user.user_email.clone().filter(|text| !text.is_empty()))
        .or(user_email);
    let affiliation = Affiliation {
        holder: Holder::new(
            Named::of(user_id.clone(), user.map(|user| user.row)),
            crate::Team::of(team_id.clone(), team.map(|team| team.row))
                .map(|team| (team, membership.filter(|_| !is_proxy_admin))),
        ),
        org: Named::of(org_id.clone(), org),
        project: None,
    };
    let identity = JwtIdentity {
        claims,
        is_proxy_admin,
        user_id,
        original_user_id,
        user_email,
        team_id,
        org_id,
        end_user_id,
        agent_id: caller.agent_id,
        managed_agent: caller.agent,
        affiliation,
        end_user,
    };
    Authorized {
        identity,
        grants,
        join_withheld,
    }
}

/// A team's id, the team and the membership loaded with it.
type JoinedTeam<R> = (
    Option<String>,
    Option<Team<<R as Rows>::Team>>,
    Option<<R as Rows>::Membership>,
);

/// The team a fallback joined and the membership it loaded with it.
fn to_joined_team<R: Rows>(found: Option<Joined<R>>) -> JoinedTeam<R> {
    match found {
        Some(joined) => (
            Some(joined.team.team_id.clone()),
            Some(joined.team),
            joined.membership,
        ),
        None => (None, None, None),
    }
}

/// The identity, once the user's per-model budget allows the request. A proxy admin has none.
async fn check_budget_and_finish<H: AuthHost>(
    host: &H,
    identity: JwtIdentity<H::Rows>,
) -> Result<JwtOutcome<H::Rows>, Error> {
    if !identity.is_proxy_admin {
        let user = identity
            .affiliation
            .holder
            .user()
            .and_then(Named::as_stored);
        let user_id = identity.user_id.as_deref();
        user_model_budget(host, user, user_id, identity.team_id.as_deref()).await?;
    }
    Ok(JwtOutcome::Jwt(identity))
}

/// Only a user row can hold a per-model budget, and only a user id names whose spend it caps.
async fn user_model_budget<H: AuthHost>(
    host: &H,
    user: Option<&UserRow<H>>,
    user_id: Option<&str>,
    team_id: Option<&str>,
) -> Result<(), Error> {
    match (user, user_id) {
        (Some(user), Some(user_id)) => {
            host.check_jwt_user_model_budget(user, user_id, team_id)
                .await
        }
        _ => Ok(()),
    }
}

/// The mapping for a claim no key was mapped to yet, written together with the other grants.
/// A proxy admin needs no key, which is cached so the next request skips the lookup.
async fn register<H: AuthHost>(
    host: &H,
    authorized: Authorized<H::Rows>,
    pending: &Pending,
    settings: &JwtSettings,
) -> Result<JwtOutcome<H::Rows>, Error> {
    let Authorized {
        identity,
        grants,
        join_withheld,
    } = authorized;
    if identity.is_proxy_admin {
        commit::apply(host, grants).await?;
        mapping::remember_proxy_admin(host, pending, settings).await?;
        return Ok(JwtOutcome::Jwt(identity));
    }
    let registration = mapping::plan_registration(host, pending, &identity, settings).await?;
    if join_withheld && registration.mints_key() {
        commit::apply(host, grants).await?;
        return check_budget_and_finish(host, identity).await;
    }
    let grants = grants.with(Grant::CreateKeyMapping(registration.clone()));
    let registered = match commit::apply(host, grants).await?.key_mapping {
        Some(write) => mapping::load_registered_key(host, &registration, write, settings).await?,
        None => None,
    };
    let Some((mapped, minted)) = registered else {
        return check_budget_and_finish(host, identity).await;
    };
    let jwt = MappedJwt {
        claims: identity.claims,
        end_user_id: identity.end_user_id,
        user_email: identity.user_email,
        origin: KeyOrigin::AutoRegistered {
            minted,
            org_id: identity.org_id,
        },
        user: identity
            .affiliation
            .holder
            .into_user()
            .and_then(Named::into_stored),
    };
    let falls_through_to_key_checks = (settings.config.auto_register_map_existing_key
        || pending.behavior == Behavior::LinkOnly)
        && settings.has_master_key;
    if falls_through_to_key_checks {
        return Ok(JwtOutcome::MappedKey(mapped.key, jwt));
    }
    let record = &mapped.key.record;
    let project = project::read(host, record).await?;
    let user = jwt.user.as_ref();
    user_model_budget(
        host,
        user,
        record.user_id.as_deref(),
        record.team_id.as_deref(),
    )
    .await?;
    Ok(JwtOutcome::AutoRegistered(AutoRegisteredJwt {
        jwt,
        key: mapped.key.row,
        project: project.and_then(Named::into_stored),
    }))
}

#[cfg(test)]
mod tests {
    use litellm_config::RouteList;
    use std::collections::{HashMap, HashSet};

    use litellm_config::{
        Affix, JwtAuthSettings, JwtLitellmRoleMap, RoleMapping, ScopeMapping,
        UnregisteredJwtClientBehavior, UserIdAffix,
    };
    use rstest::rstest;
    use serde_json::json;

    use std::{collections::BTreeSet, sync::LazyLock};

    use super::*;
    use crate::{
        AgentIdentityFailure, BudgetExceeded, ErrorType, KeyHash, Model, PublicDenial, RbacDenial,
        TeamDenial, VerifyDenial,
        authn::{
            jwt::{MappedKey, NO_MAPPING_SENTINEL, PROXY_ADMIN_SENTINEL},
            key::{KeyRecord, KeySettings, Keyed},
        },
        identity::jwt::{
            AliasRead, ManagedAgent, Org, RegisteredAgent, TeamRead, TeamSync, User, team_sync,
        },
        routes::passthrough::{ForwardedRoutes, PassthroughGrants},
        test_support::route_groups,
        testing::{Labels, ScriptedHost},
    };

    static KEY: LazyLock<KeySettings> = LazyLock::new(KeySettings::default);

    fn policy(settings: &JwtSettings) -> RoutePolicy<'_> {
        RoutePolicy::new(&KEY, settings)
    }

    static POST: http::Method = http::Method::POST;
    const CHAT: &str = "/chat/completions";
    const FINE_TUNING_JOB_BY_PROVIDER_ID: &str = "/v1/fine_tuning/jobs/ftjob-abc123";
    const GEMINI_GENERATE_CONTENT: &str = "/v1beta/models/gemini-2.5-flash:generateContent";
    const TOKEN: &str = "opaque";

    fn config() -> JwtAuthSettings {
        JwtAuthSettings {
            oidc_userinfo_enabled: true,
            oidc_userinfo_endpoint: Some("https://idp/userinfo".to_owned()),
            user_id_jwt_field: Some("sub".into()),
            user_email_jwt_field: Some("email".into()),
            ..JwtAuthSettings::default()
        }
    }

    fn settings(config: JwtAuthSettings) -> JwtSettings {
        JwtSettings {
            config,
            has_db: true,
            has_master_key: true,
            issuer: Some("https://idp".to_owned()),
            audience: Some("litellm".to_owned()),
            route_groups: route_groups(),
            ..JwtSettings::default()
        }
    }

    fn request(route: &'static str) -> JwtRequest<'static> {
        JwtRequest {
            route,
            method: Some(&POST),
            model: Model::Named(None),
            ..JwtRequest::default()
        }
    }

    fn host(claims: Value) -> ScriptedHost {
        ScriptedHost {
            userinfo: Some(claims),
            ..ScriptedHost::default()
        }
    }

    fn team_with(team_id: &str, passthrough: PassthroughGrants) -> Result<TeamRead<String>, Error> {
        Ok(TeamRead::Found(Team {
            team_id: team_id.to_owned(),
            models: Some(Vec::new()),
            passthrough,
            members: Vec::new(),
            row: team_id.to_owned(),
        }))
    }

    fn team(team_id: &str) -> Result<TeamRead<String>, Error> {
        team_with(team_id, PassthroughGrants::default())
    }

    fn team_of(team_id: &str, members: &[&str]) -> Result<TeamRead<String>, Error> {
        Ok(TeamRead::Found(Team {
            team_id: team_id.to_owned(),
            models: Some(Vec::new()),
            members: members.iter().map(|member| (*member).to_owned()).collect(),
            row: team_id.to_owned(),
            ..Team::default()
        }))
    }

    fn user(user_id: &str, role: &str, teams: &[&str]) -> User<String> {
        User {
            user_id: user_id.to_owned(),
            user_email: None,
            user_role: Some(role.to_owned()),
            teams: teams.iter().map(|team| (*team).to_owned()).collect(),
            deactivated: false,
            row: user_id.to_owned(),
        }
    }

    /// The calls after the OIDC UserInfo read every token here goes through.
    fn calls(host: &ScriptedHost) -> Vec<String> {
        host.calls()
            .into_iter()
            .filter(|call| {
                !call.starts_with("get oidc_userinfo_")
                    && !call.starts_with("set oidc_userinfo_")
                    && !call.starts_with("userinfo ")
            })
            .collect()
    }

    async fn authorize_with(
        host: &ScriptedHost,
        request: JwtRequest<'_>,
        settings: &JwtSettings,
        provisioning: Option<Provisioning>,
    ) -> Result<JwtIdentity<Labels>, Error> {
        super::authorize_jwt(
            host,
            &Token::new(TOKEN),
            &request,
            settings,
            &policy(settings),
            provisioning,
            None,
        )
        .await
    }

    const PROVISIONED: Option<Provisioning> = Some(Provisioning {
        user_id_upsert: false,
        team_id_upsert: false,
    });

    #[rstest]
    #[case::management_route_ignores_header("/key/info", false, PROVISIONED, None, &["managed_agent", "user u1 -"])]
    #[case::llm_route_attaches_header_team(
        CHAT,
        true,
        PROVISIONED,
        Some("t1"),
        &["managed_agent", "team t1", "user u1 -"]
    )]
    #[case::mcp_flow_resolves_the_claim_identity(
        "/key/info",
        false,
        None,
        None,
        &["managed_agent", "resolve_user u1 team=-"]
    )]
    #[tokio::test]
    async fn admin_scope(
        #[case] route: &'static str,
        #[case] runs_inference_checks: bool,
        #[case] provisioning: Option<Provisioning>,
        #[case] team_id: Option<&str>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "scope": "litellm_proxy_admin"}))
        };
        let settings = settings(JwtAuthSettings {
            admin_allowed_routes: Box::new(["info_routes".to_owned(), "openai_routes".to_owned()]),
            ..config()
        });
        let request = JwtRequest {
            team_header: Some("t1"),
            runs_inference_checks,
            ..request(route)
        };
        let identity = authorize_with(&host, request, &settings, provisioning)
            .await
            .unwrap();
        assert!(identity.is_proxy_admin);
        assert_eq!(identity.user_id.as_deref(), Some("u1"));
        assert_eq!(identity.team_id.as_deref(), team_id);
        assert_eq!(calls(&host), expected_calls);
    }

    #[tokio::test]
    async fn an_admin_header_team_the_host_declines_ends_the_call() {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", Err(Error::NeedsPython))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "scope": "litellm_proxy_admin"}))
        };
        let settings = settings(JwtAuthSettings {
            admin_allowed_routes: Box::new(["openai_routes".to_owned()]),
            ..config()
        });
        let request = JwtRequest {
            team_header: Some("t1"),
            runs_inference_checks: true,
            ..request(CHAT)
        };
        let denial = authorize_with(&host, request, &settings, PROVISIONED)
            .await
            .unwrap_err();
        assert_eq!(denial, Error::NeedsPython);
    }

    #[tokio::test]
    async fn admin_scope_outside_admin_routes_is_denied() {
        let host = host(json!({"sub": "u1", "scope": "litellm_proxy_admin"}));
        let denial = authorize_with(&host, request(CHAT), &settings(config()), PROVISIONED)
            .await
            .unwrap_err();
        assert!(matches!(
            denial,
            Error::Jwt(JwtDenial::Rbac(RbacDenial::AdminRoute { .. }))
        ));
        assert_eq!(calls(&host), ["managed_agent"]);
    }

    #[rstest]
    #[case::adds_the_user_to_the_claimed_team(
        PROVISIONED,
        &[],
        &[
            "managed_agent",
            "team t1",
            "resolve_user u1 team=t1",
            "add_member u1 t1",
        ]
    )]
    #[case::upserts_the_team_and_skips_existing_members(
        Some(Provisioning { user_id_upsert: true, team_id_upsert: true }),
        &["u1"],
        &["managed_agent", "team t1 upsert", "resolve_user u1 team=t1 upsert"]
    )]
    #[case::mcp_flow_never_provisions(
        None,
        &[],
        &["managed_agent", "team t1", "resolve_user u1 team=t1"]
    )]
    #[tokio::test]
    async fn team_claim(
        #[case] provisioning: Option<Provisioning>,
        #[case] members: &[&str],
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team_of("t1", members))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(json!({"sub": "u1", "team": "t1"}))
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, provisioning)
            .await
            .unwrap();
        assert_eq!(
            (identity.team_id.as_deref(), identity.is_proxy_admin),
            (Some("t1"), false)
        );
        assert_eq!(
            identity.affiliation,
            Affiliation {
                holder: Holder::Member {
                    user: Named::Stored("u1".to_owned()),
                    team: crate::Team::Row("t1".to_owned()),
                    membership: Some("membership u1 t1".to_owned()),
                },
                org: None,
                project: None,
            }
        );
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::team_member(true, &["managed_agent", "team t1", "resolve_user jwt-sub team=t1", "bind_team_member t1 canonical"])]
    #[case::nonmember(false, &["managed_agent", "team t1", "resolve_user jwt-sub team=t1", "bind_team_member t1 canonical", "add_member canonical t1"])]
    #[tokio::test]
    async fn team_roster_uses_the_resolved_identity_before_provisioning(
        #[case] already_member: bool,
        #[case] expected_calls: &[&str],
    ) {
        let roster = if already_member {
            vec!["canonical"]
        } else {
            vec!["jwt-sub"]
        };
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team_of("t1", &[]))]),
            team_rosters: HashMap::from([("t1", roster)]),
            users: HashMap::from([("jwt-sub", user("canonical", "internal_user", &["t1"]))]),
            ..host(json!({"sub": "jwt-sub", "team": "t1"}))
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            ..config()
        });

        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED)
            .await
            .unwrap();

        assert_eq!(identity.user_id.as_deref(), Some("canonical"));
        assert_eq!(
            identity.affiliation.holder.team(),
            Some(&crate::Team::Row("t1 canonical".to_owned()))
        );
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::claimed_team(
        "t2",
        Ok(Some("t2")),
        &["managed_agent", "team t2", "resolve_user u1 team=t2"]
    )]
    #[case::team_outside_the_token(
        "t9",
        Err(JwtDenial::Team(TeamDenial::HeaderTeamNotAllowed {
            header_value: "t9".to_owned(),
            allowed_team_ids: ["t1".to_owned(), "t2".to_owned()].into(),
        }).into()),
        &["managed_agent", "alias t9"]
    )]
    #[tokio::test]
    async fn header_team(
        #[case] header: &'static str,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1")), ("t2", team("t2"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "groups": ["t1", "t2"]}))
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });
        let request = JwtRequest {
            team_header: Some(header),
            ..request(CHAT)
        };
        let identity = authorize_with(&host, request, &settings, None).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.team_id.as_deref()),
            expected.as_ref().map(|team| *team)
        );
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::member_team_is_picked(
        &["t1"],
        Ok(Some("t1")),
        &[
            "managed_agent",
            "resolve_user u1 team=-",
            "team t1",
            "membership u1 t1",
            "add_member u1 t1",
        ]
    )]
    #[case::no_membership_under_enforcement(
        &[],
        Err(JwtDenial::Team(TeamDenial::NotTeamMember).into()),
        &["managed_agent", "resolve_user u1 team=-"]
    )]
    #[tokio::test]
    async fn db_team_fallback_runs_after_the_user_loads(
        #[case] user_teams: &[&str],
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", user_teams))]),
            ..host(json!({"sub": "u1"}))
        };
        let settings = settings(JwtAuthSettings {
            fallback_to_db_teams: true,
            enforce_team_based_model_access: true,
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.team_id.as_deref()),
            expected.as_ref().map(|team| *team)
        );
        assert_eq!(calls(&host), expected_calls);
    }

    fn unreadable_claim_denied() -> Result<Option<&'static str>, Error> {
        Err(JwtDenial::Team(TeamDenial::TeamNotFound {
            team_id: "new".to_owned(),
        })
        .into())
    }

    const CLAIMS_NEW: &str = r#"{"sub": "u1", "dept": "new"}"#;
    const DEFAULTS_TO_NEW: &str = r#"{"sub": "u1"}"#;

    #[rstest]
    #[case::no_team(CLAIMS_NEW, TeamRead::Unreadable, true, "internal_user", &[], unreadable_claim_denied(), &[])]
    #[case::one_team(
        CLAIMS_NEW, TeamRead::Unreadable, true, "internal_user", &["home"], Ok(Some("home")),
        &["team home upsert", "membership u1 home", "add_member u1 home"]
    )]
    #[case::two_teams(CLAIMS_NEW, TeamRead::Unreadable, true, "internal_user", &["home", "other"], unreadable_claim_denied(), &[])]
    #[case::only_team_gone(
        CLAIMS_NEW, TeamRead::Unreadable, true, "internal_user", &["gone"], unreadable_claim_denied(), &["team gone upsert"]
    )]
    #[case::absent_claim_without_a_team(CLAIMS_NEW, TeamRead::Absent, true, "internal_user", &[], Ok(None), &[])]
    #[case::unreadable_claim_without_upsert(CLAIMS_NEW, TeamRead::Unreadable, false, "internal_user", &[], Ok(None), &[])]
    #[case::default_team_without_a_team(DEFAULTS_TO_NEW, TeamRead::Unreadable, true, "internal_user", &[], unreadable_claim_denied(), &[])]
    #[case::default_team_with_one_team(
        DEFAULTS_TO_NEW, TeamRead::Unreadable, true, "internal_user", &["home"], Ok(Some("home")),
        &["team home upsert", "membership u1 home", "add_member u1 home"]
    )]
    #[case::proxy_admin_without_a_team(CLAIMS_NEW, TeamRead::Unreadable, true, "proxy_admin", &[], Ok(None), &[])]
    #[case::proxy_admin_in_two_teams(
        CLAIMS_NEW, TeamRead::Unreadable, true, "proxy_admin", &["home", "other"], Ok(None), &[]
    )]
    #[case::proxy_admin_defaulting_to_the_team(
        DEFAULTS_TO_NEW, TeamRead::Unreadable, true, "proxy_admin", &[], Ok(None), &[]
    )]
    #[case::proxy_admin_in_one_team(
        CLAIMS_NEW, TeamRead::Unreadable, true, "proxy_admin", &["home"], Ok(Some("home")),
        &["team home upsert", "membership u1 home", "add_member u1 home"]
    )]
    #[tokio::test]
    async fn team_claim_fallback_runs_a_claimed_team_it_cannot_create_only_on_the_users_own_team(
        #[case] token: &str,
        #[case] claimed: TeamRead<String>,
        #[case] team_id_upsert: bool,
        #[case] user_role: &str,
        #[case] user_teams: &[&str],
        #[case] expected: Result<Option<&str>, Error>,
        #[case] fallback_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([
                ("new", Ok(claimed)),
                ("home", team("home")),
                ("other", team("other")),
            ]),
            users: HashMap::from([("u1", user("u1", user_role, user_teams))]),
            ..host(serde_json::from_str(token).unwrap())
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("dept".into()),
            team_id_default: Some("new".to_owned()),
            team_claim_fallback: true,
            ..config()
        });
        let provisioning = Some(Provisioning {
            user_id_upsert: true,
            team_id_upsert,
        });
        let identity = authorize_with(&host, request(CHAT), &settings, provisioning).await;
        assert_eq!(team_id_of(&identity), expected.as_ref().map(|team| *team));
        let claim_read = if team_id_upsert {
            "team new upsert"
        } else {
            "team new"
        };
        let claim_calls = [
            "managed_agent",
            claim_read,
            "team new",
            "resolve_user u1 team=- upsert",
        ];
        assert_eq!(calls(&host), [&claim_calls[..], fallback_calls].concat());
    }

    #[tokio::test]
    async fn email_domain_is_checked_before_the_org() {
        let host = host(json!({"email": "a@evil.com", "org": "o1"}));
        let settings = settings(JwtAuthSettings {
            user_allowed_email_domain: Some("corp.com".to_owned()),
            org_id_jwt_field: Some("org".into()),
            ..config()
        });
        let denial = authorize_with(&host, request(CHAT), &settings, PROVISIONED)
            .await
            .unwrap_err();
        assert_eq!(
            denial.public(),
            Some(PublicDenial::Proxy {
                status: 403,
                message:
                    "Email domain not allowed. User email: a@evil.com. Allowed domain: corp.com"
                        .to_owned(),
                error_type: ErrorType::Auth,
                param: Some("user_email".to_owned()),
            })
        );
        assert_eq!(calls(&host), ["managed_agent"]);
    }

    #[rstest]
    #[case::plural_claims_replace_db_teams(false, json!({"groups": ["t2", "t2"]}), &["t1", "t2", "t1"], &[], &["t1"], &["t2"])]
    #[case::adds_and_removes(false, json!({"groups": ["t3"]}), &["t1"], &["t3"], &["t1"], &["t3"])]
    #[case::no_claims_without_fallback_drops_db_teams(false, json!({}), &["t1"], &[], &["t1"], &[])]
    #[case::no_claims_under_fallback_keeps_db_teams(true, json!({}), &["t1"], &[], &[], &["t1"])]
    #[case::fallback_reads_the_singular_claim(true, json!({"team": "t2"}), &["t1"], &["t2"], &["t1"], &["t2"])]
    fn team_sync_diff(
        #[case] fallback_to_db_teams: bool,
        #[case] claims: Value,
        #[case] user_teams: &[&str],
        #[case] add: &[&str],
        #[case] remove: &[&str],
        #[case] teams: &[&str],
    ) {
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            team_id_jwt_field: Some("team".into()),
            fallback_to_db_teams,
            ..config()
        });
        let owned = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
        let sync = team_sync(
            &Claims(claims.as_object().unwrap().clone()),
            &owned(user_teams),
            &settings,
        );
        assert_eq!(
            sync,
            TeamSync {
                add: owned(add),
                remove: owned(remove),
                teams: owned(teams),
            }
        );
    }

    #[tokio::test]
    async fn sync_applies_the_role_and_teams_before_the_team_fallbacks_read_them() {
        let host = ScriptedHost {
            teams: HashMap::from([("t2", team("t2"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(json!({"sub": "u1", "roles": ["admins"], "groups": ["t2"]}))
        };
        let settings = settings(JwtAuthSettings {
            sync_user_role_and_teams: true,
            roles_jwt_field: Some("roles".into()),
            jwt_litellm_role_map: Some(Box::new([JwtLitellmRoleMap {
                jwt_role: "admin*".to_owned(),
                litellm_role: LitellmRole::ProxyAdmin,
            }])),
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED)
            .await
            .unwrap();
        assert!(identity.is_proxy_admin);
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "team t2",
                "resolve_user u1 team=t2",
                "set_role u1 proxy_admin",
                "patch u1+role +t2 -t1",
                "add_member u1 t2",
            ]
        );
        assert_eq!(
            identity.affiliation.holder.user(),
            Some(&Named::Stored("u1+role+teams".to_owned()))
        );
        assert_eq!(
            identity.affiliation.holder.membership(),
            None,
            "a proxy admin's identity carries no membership"
        );
    }

    #[rstest]
    #[case::no_user_or_team(json!({}), Err(JwtDenial::NoObjectId.into()), &["managed_agent"])]
    #[case::user_is_enough(json!({"sub": "u1"}), Ok(Some("u1")), &["managed_agent", "resolve_user u1 team=-"])]
    #[tokio::test]
    async fn enforce_rbac_needs_an_object_id(
        #[case] claims: Value,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(claims)
        };
        let settings = JwtSettings {
            enforce_rbac: true,
            ..settings(config())
        };
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.user_id.as_deref()),
            expected.as_ref().map(|user| *user)
        );
        assert_eq!(calls(&host), expected_calls);
    }

    fn agent(mode: AgentMode) -> ManagedAgent<String> {
        ManagedAgent {
            mode,
            agent_id: "a1".to_owned(),
            user_id: Some("u1".to_owned()),
            row: "agent a1".to_owned(),
        }
    }

    #[rstest]
    #[case::untrusted_issuer("https://other", None, Err(JwtDenial::ManagedIssuerUntrusted.into()), &["managed_agent"])]
    #[case::recording_unavailable(
        "https://idp",
        Some(AgentIdentityFailure { policy_unavailable: true, message: "down".to_owned() }),
        Err(JwtDenial::AgentIdentity(AgentIdentityFailure { policy_unavailable: true, message: "down".to_owned() }).into()),
        &["managed_agent", "record_agent agent a1"]
    )]
    #[case::autonomous_skips_every_other_check(
        "https://idp",
        None,
        Ok(Some("a1")),
        &["managed_agent", "record_agent agent a1"]
    )]
    #[tokio::test]
    async fn autonomous_agent(
        #[case] issuer: &str,
        #[case] failure: Option<AgentIdentityFailure>,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            managed: Some(agent(AgentMode::Autonomous)),
            agent_failure: failure,
            ..host(json!({"iss": issuer, "sub": "someone", "scope": "litellm_proxy_admin"}))
        };
        let identity = authorize_with(&host, request(CHAT), &settings(config()), PROVISIONED).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.agent_id.as_deref()),
            expected.as_ref().map(|id| *id)
        );
        if let Ok(identity) = identity {
            assert_eq!((identity.user_id, identity.is_proxy_admin), (None, false));
        }
        assert_eq!(calls(&host), expected_calls);
    }

    #[tokio::test]
    async fn unavailable_agent_policy_is_a_503() {
        let denial = JwtDenial::AgentIdentity(AgentIdentityFailure {
            policy_unavailable: true,
            message: "down".to_owned(),
        });
        assert_eq!(
            denial.public(),
            PublicDenial::Http {
                status: 503,
                detail: "down".to_owned()
            }
        );
    }

    #[tokio::test]
    async fn delegated_agent_takes_the_granting_team_without_provisioning() {
        let host = ScriptedHost {
            managed: Some(agent(AgentMode::Delegated)),
            delegated_team: Some("t5"),
            teams: HashMap::from([("t5", team("t5"))]),
            users: HashMap::from([("u1", user("u1", "proxy_admin", &[]))]),
            ..host(json!({"iss": "https://idp", "sub": "someone-else"}))
        };
        let identity = authorize_with(&host, request(CHAT), &settings(config()), PROVISIONED)
            .await
            .unwrap();
        assert_eq!(
            (
                identity.user_id.as_deref(),
                identity.team_id.as_deref(),
                identity.is_proxy_admin
            ),
            (Some("u1"), Some("t5"), false)
        );
        assert_eq!(identity.managed_agent, Some(agent(AgentMode::Delegated)));
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "delegated a1 team=- explicit=false allowed=-",
                "granting_team t5",
                "resolve_user u1 team=t5",
                "record_agent agent a1",
            ]
        );
    }

    #[rstest]
    #[case::delegated_user_role(
        AgentMode::Delegated,
        JwtAuthSettings {
            enforce_rbac: true,
            user_id_jwt_field: Some("sub".into()),
            object_id_jwt_field: Some("oid".into()),
            ..config()
        },
        json!({"iss": "https://idp", "sub": "human-1", "oid": "other-oid"}),
        Ok(Some("u1")),
    )]
    #[case::delegated_missing_role_is_denied(
        AgentMode::Delegated,
        JwtAuthSettings {
            enforce_rbac: true,
            user_id_jwt_field: None,
            ..config()
        },
        json!({"iss": "https://idp", "sub": "human-1"}),
        Err(crate::RbacDenial::UnmatchedRole.into()),
    )]
    #[case::delegated_malformed_scope_is_denied(
        AgentMode::Delegated,
        JwtAuthSettings { enforce_rbac: true, ..config() },
        json!({"iss": "https://idp", "sub": "human-1", "scope": 123}),
        Err(crate::ClaimDenial::UnmappedScopeType { kind: "number" }.into()),
    )]
    #[case::autonomous_skips_human_rbac(
        AgentMode::Autonomous,
        JwtAuthSettings { enforce_rbac: true, ..config() },
        json!({"iss": "https://idp", "sub": "app-1"}),
        Ok(None),
    )]
    #[tokio::test]
    async fn managed_agent_rbac_enforcement_follows_agent_mode(
        #[case] mode: AgentMode,
        #[case] jwt_config: JwtAuthSettings,
        #[case] claims: Value,
        #[case] expected: Result<Option<&str>, Error>,
    ) {
        let host = ScriptedHost {
            managed: Some(agent(mode)),
            delegated_team: Some("t5"),
            teams: HashMap::from([("t5", team("t5"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(claims)
        };
        let outcome =
            authorize_with(&host, request(CHAT), &settings(jwt_config), PROVISIONED).await;
        assert_eq!(
            outcome.map(|identity| identity.user_id),
            expected.map(|id| id.map(str::to_owned)),
        );
    }

    fn eng_alias_for_team_t3() -> HashMap<&'static str, Result<AliasRead<String>, Error>> {
        let aliased = Team {
            team_id: "t3".to_owned(),
            models: Some(Vec::new()),
            row: "t3".to_owned(),
            ..Team::default()
        };
        HashMap::from([("eng", Ok(AliasRead::Found(aliased)))])
    }

    #[rstest]
    #[case::every_team_in_its_claims(
        JwtAuthSettings { team_ids_jwt_field: Some("groups".into()), ..config() },
        json!({"iss": "https://idp", "sub": "someone-else", "groups": ["t1", "t2"]}),
        "delegated a1 team=t1 explicit=false allowed=t1,t2"
    )]
    #[case::the_team_its_alias_claim_resolves_to(
        JwtAuthSettings { team_alias_jwt_field: Some("team_name".into()), ..config() },
        json!({"iss": "https://idp", "sub": "someone-else", "team_name": "eng"}),
        "delegated a1 team=t3 explicit=false allowed=t3"
    )]
    #[tokio::test]
    async fn a_delegated_agent_may_only_act_for_the_teams_its_token_names(
        #[case] config: JwtAuthSettings,
        #[case] claims: Value,
        #[case] expected: &str,
    ) {
        let host = ScriptedHost {
            managed: Some(agent(AgentMode::Delegated)),
            delegated_team: Some("t5"),
            teams: HashMap::from([("t1", team("t1")), ("t2", team("t2")), ("t5", team("t5"))]),
            aliases: eng_alias_for_team_t3(),
            users: HashMap::from([("u1", user("u1", "proxy_admin", &[]))]),
            ..host(claims)
        };

        let identity = authorize_with(&host, request(CHAT), &settings(config), PROVISIONED).await;

        assert_eq!(team_id_of(&identity), Ok(Some("t5")));
        let called = calls(&host)
            .into_iter()
            .find(|call| call.starts_with("delegated"));
        assert_eq!(called.as_deref(), Some(expected));
    }

    /// A managed agent's authentication is recorded only once the request is allowed. An agent a
    /// later check refuses is never recorded, and that check's denial wins over a failed recording.
    #[rstest]
    #[case::recording_works(None)]
    #[case::recording_would_fail(Some(AgentIdentityFailure { policy_unavailable: true, message: "down".to_owned() }))]
    #[tokio::test]
    async fn a_refused_managed_agent_is_never_recorded(
        #[case] failure: Option<AgentIdentityFailure>,
    ) {
        let host = ScriptedHost {
            managed: Some(agent(AgentMode::Delegated)),
            delegated_team: Some("t5"),
            agent_failure: failure,
            teams: HashMap::from([("t5", team("t5"))]),
            ..host(json!({"iss": "https://idp", "sub": "someone-else"}))
        };
        static GET: http::Method = http::Method::GET;
        let discovery = JwtRequest {
            method: Some(&GET),
            ..request("/v1/agents")
        };
        let denial = authorize_with(&host, discovery, &settings(config()), PROVISIONED).await;
        assert_eq!(denial, Err(JwtDenial::GrantingTeamRouteNotAllowed.into()));
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "delegated a1 team=- explicit=false allowed=-"
            ]
        );
    }

    /// A rejected email domain is refused before any team is read or upserted. It used to run
    /// after the team reads, the pass-through gate and the organization read.
    #[tokio::test]
    async fn a_rejected_email_domain_reads_no_team() {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            ..host(json!({"sub": "u1", "email": "u1@evil.com", "groups": ["t1"]}))
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            user_allowed_email_domain: Some("corp.com".to_owned()),
            ..config()
        });
        let provisioning = Some(Provisioning {
            user_id_upsert: true,
            team_id_upsert: true,
        });
        let denial = authorize_with(&host, request(CHAT), &settings, provisioning).await;
        assert!(matches!(
            denial,
            Err(Error::Jwt(JwtDenial::EmailDomainNotAllowed { .. }))
        ));
        assert_eq!(calls(&host), ["managed_agent"]);
    }

    fn stripping_example_suffix(settings: JwtSettings) -> JwtSettings {
        JwtSettings {
            user_id_affixes: Box::new([UserIdAffix::Suffix(
                Affix::try_from("_example".to_owned()).unwrap(),
            )]),
            ..settings
        }
    }

    #[tokio::test]
    async fn a_suffixed_user_id_claim_is_looked_up_and_upserted_without_its_suffix() {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("a1", "internal_user", &[]))]),
            ..host(json!({"sub": "a1_example"}))
        };
        let provisioning = Some(Provisioning {
            user_id_upsert: true,
            team_id_upsert: false,
        });
        let identity = authorize_with(
            &host,
            request(CHAT),
            &stripping_example_suffix(settings(config())),
            provisioning,
        )
        .await;
        assert_eq!(
            identity.map(|identity| identity.user_id),
            Ok(Some("a1".to_owned()))
        );
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "key_owner a1_example",
                "resolve_user a1 team=- upsert sent=a1_example"
            ]
        );
    }

    #[rstest]
    #[case::internal_user(json!({"sub": "a1_example"}))]
    #[case::proxy_admin(json!({"sub": "a1_example", "scope": "litellm_proxy_admin"}))]
    #[tokio::test]
    async fn a_suffixed_user_id_claim_is_refused_when_scim_deactivated_the_suffixed_row(
        #[case] claims: Value,
    ) {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("a1", "internal_user", &[]))]),
            key_owner: Some(false),
            deactivated_owners: HashSet::from(["a1_example"]),
            ..host(claims)
        };
        let settings = stripping_example_suffix(settings(JwtAuthSettings {
            admin_allowed_routes: Box::new(["openai_routes".to_owned()]),
            ..config()
        }));
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            identity.map(|identity| identity.user_id),
            Err(JwtDenial::UserDeactivated {
                user_id: Some("a1_example".to_owned()),
            }
            .into())
        );
        assert_eq!(calls(&host), ["managed_agent", "key_owner a1_example"]);
    }

    #[rstest]
    #[case::active(&[], Ok((Some("a1".to_owned()), Some("a1_example".to_owned()))))]
    #[case::scim_deactivated(
        &["a1_example"],
        Err(JwtDenial::AgentIdentity(AgentIdentityFailure {
            policy_unavailable: false,
            message: "The delegated person has been deactivated".to_owned(),
        })
        .into())
    )]
    #[tokio::test]
    async fn a_delegated_agent_acting_for_a_suffixed_login_is_refused_and_logged_as_that_login(
        #[case] deactivated: &[&'static str],
        #[case] expected: Result<(Option<String>, Option<String>), Error>,
    ) {
        let host = ScriptedHost {
            managed: Some(ManagedAgent {
                user_id: Some("a1".to_owned()),
                ..agent(AgentMode::Delegated)
            }),
            delegated_team: Some("t5"),
            teams: HashMap::from([("t5", team("t5"))]),
            users: HashMap::from([("a1", user("a1", "internal_user", &[]))]),
            key_owner: Some(false),
            deactivated_owners: deactivated.iter().copied().collect(),
            ..host(json!({"iss": "https://idp", "sub": "a1_example"}))
        };
        let identity = authorize_with(
            &host,
            request(CHAT),
            &stripping_example_suffix(settings(config())),
            PROVISIONED,
        )
        .await;
        assert_eq!(
            identity.map(|identity| (identity.user_id, identity.original_user_id)),
            expected
        );
    }

    #[tokio::test]
    async fn a_proxy_admin_user_id_claim_loses_its_suffix() {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("a1", "proxy_admin", &[]))]),
            ..host(json!({"sub": "a1_example", "scope": "litellm_proxy_admin"}))
        };
        let settings = stripping_example_suffix(settings(JwtAuthSettings {
            admin_allowed_routes: Box::new(["openai_routes".to_owned()]),
            ..config()
        }));
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            identity.map(|identity| (
                identity.user_id,
                identity.original_user_id,
                identity.is_proxy_admin
            )),
            Ok((Some("a1".to_owned()), Some("a1_example".to_owned()), true))
        );
    }

    #[rstest]
    #[case::stripped("a1_example", Some("a1_example"))]
    #[case::unchanged("a1", None)]
    #[tokio::test]
    async fn a_jwt_identity_keeps_the_user_id_claim_only_when_a_rule_stripped_it(
        #[case] sub: &str,
        #[case] original: Option<&str>,
    ) {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("a1", "internal_user", &[]))]),
            ..host(json!({"sub": sub}))
        };
        let identity = authorize_with(
            &host,
            request(CHAT),
            &stripping_example_suffix(settings(config())),
            PROVISIONED,
        )
        .await;
        assert_eq!(
            identity.map(|identity| (identity.user_id, identity.original_user_id)),
            Ok((Some("a1".to_owned()), original.map(str::to_owned)))
        );
    }

    #[tokio::test]
    async fn a_stripped_user_id_claim_stored_under_another_id_still_keeps_the_claim_as_sent() {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("u-9f2", "internal_user", &[]))]),
            ..host(json!({"sub": "a1_example"}))
        };
        let identity = authorize_with(
            &host,
            request(CHAT),
            &stripping_example_suffix(settings(config())),
            PROVISIONED,
        )
        .await;
        assert_eq!(
            identity.map(|identity| (identity.user_id, identity.original_user_id)),
            Ok((Some("u-9f2".to_owned()), Some("a1_example".to_owned())))
        );
    }

    #[tokio::test]
    async fn a_stripped_user_id_claim_the_lookup_matches_to_a_user_stored_under_an_affixed_id_is_refused()
     {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("ext-b1", "internal_user", &[]))]),
            ..host(json!({"sub": "a1_example"}))
        };
        let settings = JwtSettings {
            user_id_affixes: Box::new([
                UserIdAffix::Suffix(Affix::try_from("_example".to_owned()).unwrap()),
                UserIdAffix::Prefix(Affix::try_from("ext-".to_owned()).unwrap()),
            ]),
            ..settings(config())
        };
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            identity.map(|identity| identity.user_id),
            Err(JwtDenial::UserNotFound {
                user_id: "a1".to_owned(),
            }
            .into())
        );
    }

    /// `auth_builder` never applied the email domain rule to a proxy admin, and still does not.
    #[tokio::test]
    async fn a_proxy_admin_skips_the_email_domain_rule() {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "email": "u1@evil.com", "scope": "litellm_proxy_admin"}))
        };
        let settings = settings(JwtAuthSettings {
            admin_allowed_routes: Box::new(["openai_routes".to_owned()]),
            user_allowed_email_domain: Some("corp.com".to_owned()),
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert!(identity.is_ok_and(|identity| identity.is_proxy_admin));
    }

    #[rstest]
    #[case::rejected(false, false, Err(JwtDenial::CustomValidate.into()), &["custom_validate"])]
    #[case::accepted(false, true, Ok(Some("u1")), &["custom_validate", "managed_agent", "resolve_user u1 team=-"])]
    #[case::refused_on_a_host_without_operator_code(
        true,
        true,
        Err(JwtDenial::CustomValidateUnavailable.into()),
        &[]
    )]
    #[tokio::test]
    async fn custom_validate_runs_before_anything_else(
        #[case] no_operator_hooks: bool,
        #[case] passes: bool,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            no_operator_hooks,
            custom_validate_passes: passes,
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1"}))
        };
        let settings = settings(JwtAuthSettings {
            custom_validate: Some("hooks.validate".to_owned()),
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, None).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.user_id.as_deref()),
            expected.as_ref().map(|id| *id)
        );
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::member_gets_the_rebound_id_and_its_row(
        json!({"sub": "u1"}),
        Ok((Some("canonical"), Some("canonical"), false))
    )]
    #[case::unknown_user(json!({"sub": "ghost"}), Err(JwtDenial::UserNotFound { user_id: "ghost".to_owned() }.into()))]
    #[case::unknown_admin_keeps_the_claim(
        json!({"sub": "ghost", "scope": "litellm_proxy_admin"}),
        Ok((Some("ghost"), None, true))
    )]
    #[tokio::test]
    async fn resolve_identity(
        #[case] claims: Value,
        #[case] expected: Result<(Option<&str>, Option<&str>, bool), Error>,
    ) {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("canonical", "internal_user", &[]))]),
            ..host(claims)
        };
        let settings = settings(config());
        let identity = super::resolve_identity(
            &host,
            &Token::new(TOKEN),
            Timestamp::UNIX_EPOCH,
            &settings,
            &policy(&settings),
        )
        .await;
        assert_eq!(
            identity.map(|identity| (identity.user_id, identity.user, identity.is_proxy_admin)),
            expected.map(|(id, user, admin)| (
                id.map(str::to_owned),
                user.map(str::to_owned),
                admin
            ))
        );
    }

    #[tokio::test]
    async fn the_claim_identity_lookup_carries_the_id_the_token_sent_when_a_rule_stripped_it() {
        let host = ScriptedHost {
            users: HashMap::from([("a1", user("a1", "internal_user", &[]))]),
            ..host(json!({"sub": "a1_example"}))
        };
        let settings = stripping_example_suffix(settings(config()));
        let identity = super::resolve_identity(
            &host,
            &Token::new(TOKEN),
            Timestamp::UNIX_EPOCH,
            &settings,
            &policy(&settings),
        )
        .await;
        assert_eq!(
            identity.map(|identity| identity.user_id),
            Ok(Some("a1".to_owned()))
        );
        assert!(
            calls(&host).contains(&"resolve_user a1 team=- sent=a1_example".to_owned()),
            "{:?}",
            calls(&host)
        );
    }

    fn mapping(behavior: UnregisteredJwtClientBehavior) -> JwtSettings {
        settings(JwtAuthSettings {
            virtual_key_claim_field: Some("client_id".into()),
            unregistered_jwt_client_behavior: behavior,
            user_allowed_email_domain: Some("corp.com".to_owned()),
            ..config()
        })
    }

    #[rstest]
    #[case::team_grants_the_route(Some(RouteList::Valid([CHAT.to_owned()].into())), Ok(Some("t1")))]
    #[case::team_grants_nothing(
        None,
        Err(JwtDenial::Team(TeamDenial::PassthroughRouteDenied { route: CHAT.to_owned(), denied_route: None }).into())
    )]
    #[tokio::test]
    async fn selected_team_must_grant_an_auth_enforced_pass_through_route(
        #[case] allowed: Option<RouteList>,
        #[case] expected: Result<Option<&str>, Error>,
    ) {
        let grants = PassthroughGrants {
            allowed,
            denied: None,
        };
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team_with("t1", grants))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(json!({"sub": "u1", "team": "t1"}))
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            ..config()
        });
        let forwarded = [CHAT.to_owned()];
        let request = JwtRequest {
            auth_enforced_pass_through: true,
            forwarded_routes: ForwardedRoutes(&forwarded),
            ..request(CHAT)
        };
        let identity = authorize_with(&host, request, &settings, None).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.team_id.as_deref()),
            expected.as_ref().map(|team| *team)
        );
    }

    const UNLISTED_ROUTE_UNDER_AN_ENDPOINT: &str = "/solver/solution/job-1";

    #[rstest]
    #[case::the_team_grants_the_endpoint(true, Ok(Some("t1")))]
    #[case::the_team_grants_nothing(
        false,
        Err(JwtDenial::Team(TeamDenial::PassthroughRouteDenied {
            route: UNLISTED_ROUTE_UNDER_AN_ENDPOINT.to_owned(),
            denied_route: None,
        }).into())
    )]
    #[tokio::test]
    async fn a_claimed_team_is_selected_by_its_grant_on_an_unlisted_pass_through_route(
        #[case] granted: bool,
        #[case] expected: Result<Option<&str>, Error>,
    ) {
        let grants = PassthroughGrants {
            allowed: granted.then(|| RouteList::Valid(["/solver/solution".to_owned()].into())),
            denied: None,
        };
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team_with("t1", grants))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "groups": ["t1"]}))
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });
        let forwarded = [UNLISTED_ROUTE_UNDER_AN_ENDPOINT.to_owned()];
        let request = JwtRequest {
            auth_enforced_pass_through: true,
            forwarded_routes: ForwardedRoutes(&forwarded),
            ..request(UNLISTED_ROUTE_UNDER_AN_ENDPOINT)
        };

        let identity = authorize_with(&host, request, &settings, None).await;

        assert_eq!(team_id_of(&identity), expected.as_ref().map(|team| *team));
    }

    fn exceeded() -> BudgetExceeded {
        BudgetExceeded {
            current_cost: 2.0,
            max_budget: 1.0,
            message: "Budget has been exceeded!".to_owned(),
            subject: None,
            entity_type: Some("user".to_owned()),
            entity_id: Some("u1".to_owned()),
        }
    }

    #[rstest]
    #[case::over_it(
        json!({"sub": "u1"}),
        "internal_user",
        Some(exceeded()),
        Err(Some(PublicDenial::BudgetExceeded(exceeded()))),
        "jwt_user_model_budget u1 u1 -"
    )]
    #[case::within_it_for_the_claimed_team(
        json!({"sub": "u1", "groups": ["t1"]}),
        "internal_user",
        None,
        Ok(Some("u1")),
        "jwt_user_model_budget u1 u1 t1"
    )]
    #[case::a_proxy_admin_is_not_asked(
        json!({"sub": "u1"}),
        "proxy_admin",
        Some(exceeded()),
        Ok(Some("u1")),
        "resolve_user u1 team=-"
    )]
    #[case::a_jwt_without_a_user_is_not_asked(
        json!({"groups": ["t1"]}),
        "internal_user",
        Some(exceeded()),
        Ok(None),
        "team t1"
    )]
    #[tokio::test]
    async fn the_users_model_budget_is_the_last_step_before_the_identity(
        #[case] claims: Value,
        #[case] role: &str,
        #[case] over_budget: Option<BudgetExceeded>,
        #[case] expected: Result<Option<&str>, Option<PublicDenial>>,
        #[case] last_call: &str,
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            users: HashMap::from([("u1", user("u1", role, &[]))]),
            jwt_user_over_budget: over_budget,
            ..host(claims)
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });

        let outcome = build_with(&host, CHAT, &settings).await;

        let user_id = outcome
            .map(|outcome| match outcome {
                JwtOutcome::Jwt(identity) => identity.user_id,
                other => panic!("expected the JWT's own identity, got {other:?}"),
            })
            .map_err(|denial| denial.public());
        assert_eq!(user_id, expected.map(|id| id.map(str::to_owned)));
        assert_eq!(calls(&host).last().map(String::as_str), Some(last_call));
    }

    async fn build_with(
        host: &ScriptedHost,
        route: &'static str,
        settings: &JwtSettings,
    ) -> Result<JwtOutcome<Labels>, Error> {
        build(
            host,
            &Token::new(TOKEN),
            &request(route),
            settings,
            &policy(settings),
        )
        .await
    }

    #[tokio::test]
    async fn auto_register_waits_for_the_policy_to_pass() {
        let host = host(json!({"client_id": "app", "sub": "u1", "email": "u1@evil.com"}));
        let outcome = build_with(
            &host,
            CHAT,
            &mapping(UnregisteredJwtClientBehavior::AutoRegister),
        )
        .await;
        assert!(matches!(
            outcome,
            Err(Error::Jwt(JwtDenial::EmailDomainNotAllowed { .. }))
        ));
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "get jwt_key_mapping:client_id:app",
                "mapping client_id=app -",
                "managed_agent"
            ]
        );
    }

    /// A host that mints a key in project `p1`, owned by `owner` in team `kt`, for the JWT's `u1`.
    fn auto_registering(over_budget: Option<BudgetExceeded>) -> (ScriptedHost, JwtSettings) {
        let minted = MappedKey {
            key: Keyed {
                record: KeyRecord {
                    token: Some(KeyHash::new("minted")),
                    user_id: Some("owner".to_owned()),
                    team_id: Some("kt".to_owned()),
                    project_id: Some("p1".to_owned()),
                    ..KeyRecord::default()
                },
                row: "minted row".to_owned(),
            },
            user_email: None,
        };
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            keys: HashMap::from([("minted", minted)]),
            jwt_user_over_budget: over_budget,
            ..host(json!({"client_id": "app", "sub": "u1", "email": "u1@corp.com", "org": "o1"}))
        };
        let settings = JwtSettings {
            config: JwtAuthSettings {
                org_id_jwt_field: Some("org".into()),
                ..mapping(UnregisteredJwtClientBehavior::AutoRegister).config
            },
            ..mapping(UnregisteredJwtClientBehavior::AutoRegister)
        };
        (host, settings)
    }

    #[tokio::test]
    async fn auto_register_maps_the_authorized_identity() {
        let (host, settings) = auto_registering(None);
        let Ok(JwtOutcome::AutoRegistered(registered)) = build_with(&host, CHAT, &settings).await
        else {
            panic!("expected the auto-registered key");
        };
        assert_eq!(
            (registered.key.as_str(), registered.project.as_deref()),
            ("minted row", Some("project p1"))
        );
        let jwt = registered.jwt;
        assert_eq!(
            jwt.origin,
            KeyOrigin::AutoRegistered {
                minted: true,
                org_id: Some("o1".to_owned()),
            }
        );
        assert_eq!(jwt.user_email.as_deref(), Some("u1@corp.com"));
        assert_eq!(jwt.user.as_deref(), Some("u1"));
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "get jwt_key_mapping:client_id:app",
                "mapping client_id=app -",
                "managed_agent",
                "org o1",
                "resolve_user u1 team=-",
                "create_mapping client_id=app existing=-",
                "set jwt_key_mapping:client_id:app 300",
                "key_by_hash minted",
                "project p1",
                "jwt_user_model_budget u1 owner kt",
            ]
        );
    }

    #[tokio::test]
    async fn auto_registered_key_over_the_users_model_budget_is_denied_once_mapped() {
        let (host, settings) = auto_registering(Some(exceeded()));

        let outcome = build_with(&host, CHAT, &settings).await;

        assert_eq!(
            outcome.map_err(|denial| denial.public()),
            Err(Some(PublicDenial::BudgetExceeded(exceeded())))
        );
        assert_eq!(
            calls(&host).last().map(String::as_str),
            Some("jwt_user_model_budget u1 owner kt")
        );
    }

    /// A new team user's first request under `behavior`, with the key they own to reuse, if any.
    async fn first_request_of_a_new_team_user(
        route: &'static str,
        behavior: UnregisteredJwtClientBehavior,
        reusable_key: Option<&'static str>,
    ) -> (Result<JwtOutcome<Labels>, Error>, Vec<String>) {
        let (registering, _) = auto_registering(None);
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            userinfo: Some(
                json!({"client_id": "app", "sub": "u1", "email": "u1@corp.com", "groups": ["t1"]}),
            ),
            reusable_key,
            ..registering
        };
        let mapped = mapping(behavior);
        let settings = JwtSettings {
            config: JwtAuthSettings {
                team_ids_jwt_field: Some("groups".into()),
                virtual_key_claim_field: Some("sub".into()),
                auto_register_map_existing_key: reusable_key.is_some()
                    && matches!(behavior, UnregisteredJwtClientBehavior::AutoRegister),
                ..mapped.config.clone()
            },
            ..mapped
        };
        let outcome = build_with(&host, route, &settings).await;
        (outcome, calls(&host))
    }

    #[rstest]
    #[case::chat(CHAT, true)]
    #[case::fine_tuning_job_read_by_provider_id(FINE_TUNING_JOB_BY_PROVIDER_ID, false)]
    #[tokio::test]
    async fn auto_register_mints_a_team_key_only_on_a_route_that_joins_the_team(
        #[case] route: &'static str,
        #[case] registers: bool,
    ) {
        let (outcome, calls) = first_request_of_a_new_team_user(
            route,
            UnregisteredJwtClientBehavior::AutoRegister,
            None,
        )
        .await;

        assert_eq!(
            (
                matches!(outcome, Ok(JwtOutcome::AutoRegistered(_))),
                matches!(outcome, Ok(JwtOutcome::Jwt(_))),
                calls.contains(&"add_member u1 t1".to_owned()),
                calls.contains(&"create_mapping sub=u1 existing=-".to_owned()),
            ),
            (registers, !registers, registers, registers)
        );
    }

    #[rstest]
    #[case::auto_register_map_existing_key(UnregisteredJwtClientBehavior::AutoRegister)]
    #[case::link_only(UnregisteredJwtClientBehavior::LinkOnly)]
    #[tokio::test]
    async fn a_withheld_join_still_maps_the_key_the_user_already_owns(
        #[case] behavior: UnregisteredJwtClientBehavior,
    ) {
        let (outcome, calls) = first_request_of_a_new_team_user(
            FINE_TUNING_JOB_BY_PROVIDER_ID,
            behavior,
            Some("minted"),
        )
        .await;

        assert_eq!(
            (
                matches!(outcome, Ok(JwtOutcome::MappedKey(..))),
                calls.contains(&"add_member u1 t1".to_owned()),
                calls.contains(&"create_mapping sub=u1 existing=minted".to_owned()),
            ),
            (true, false, true)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_withheld_join_still_refuses_link_only_without_a_key_to_reuse() {
        let (outcome, _) = first_request_of_a_new_team_user(
            FINE_TUNING_JOB_BY_PROVIDER_ID,
            UnregisteredJwtClientBehavior::LinkOnly,
            None,
        )
        .await;

        assert!(matches!(outcome, Err(Error::Jwt(JwtDenial::NoEligibleKey))));
    }

    #[tokio::test]
    async fn auto_registered_admin_caches_the_sentinel_instead() {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(
                json!({"client_id": "app", "sub": "u1", "email": "u1@corp.com", "scope": "litellm_proxy_admin"}),
            )
        };
        let outcome = build_with(
            &host,
            "/key/info",
            &mapping(UnregisteredJwtClientBehavior::AutoRegister),
        )
        .await;
        assert!(matches!(
            outcome,
            Ok(JwtOutcome::Jwt(JwtIdentity {
                is_proxy_admin: true,
                ..
            }))
        ));
        assert_eq!(
            host.json_cache
                .lock()
                .unwrap()
                .get("jwt_key_mapping:client_id:app"),
            Some(&json!(PROXY_ADMIN_SENTINEL))
        );
        assert_eq!(
            calls(&host).last().map(String::as_str),
            Some("set jwt_key_mapping:client_id:app 300")
        );
    }

    #[tokio::test]
    async fn mapped_key_backfills_the_owners_email_and_skips_policy() {
        let key = KeyRecord {
            token: Some(KeyHash::new("h1")),
            user_id: Some("u1".to_owned()),
            ..KeyRecord::default()
        };
        let host = ScriptedHost {
            mappings: HashMap::from([("client_id=app -".to_owned(), "h1".to_owned())]),
            keys: HashMap::from([(
                "h1",
                MappedKey {
                    key: Keyed {
                        record: key.clone(),
                        row: "h1 row".to_owned(),
                    },
                    user_email: None,
                },
            )]),
            users: HashMap::from([(
                "u1",
                User {
                    user_email: Some("owner@corp.com".to_owned()),
                    ..user("u1", "internal_user", &[])
                },
            )]),
            ..host(json!({"client_id": "app", "sub": "u1", "email": "u1@evil.com", "end": ""}))
        };
        let settings = JwtSettings {
            config: JwtAuthSettings {
                custom_validate: Some("hooks.validate".to_owned()),
                end_user_id_jwt_field: Some("end".into()),
                ..mapping(UnregisteredJwtClientBehavior::Reject).config
            },
            ..mapping(UnregisteredJwtClientBehavior::Reject)
        };
        let Ok(JwtOutcome::MappedKey(mapped, jwt)) = build_with(&host, CHAT, &settings).await
        else {
            panic!("expected a mapped key");
        };
        assert_eq!(
            mapped,
            Keyed {
                record: key,
                row: "h1 row".to_owned()
            }
        );
        assert_eq!(
            (jwt.user_email.as_deref(), jwt.end_user_id, jwt.origin),
            (Some("owner@corp.com"), None, KeyOrigin::Mapping)
        );
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "get jwt_key_mapping:client_id:app",
                "mapping client_id=app -",
                "set jwt_key_mapping:client_id:app 300",
                "key_by_hash h1",
                "user u1 u1@evil.com",
            ]
        );
    }

    #[tokio::test]
    async fn managed_agents_cannot_use_a_mapping() {
        let host = ScriptedHost {
            managed: Some(agent(AgentMode::Delegated)),
            json_cache: HashMap::from([(
                "jwt_key_mapping:client_id:app".to_owned(),
                json!(NO_MAPPING_SENTINEL),
            )])
            .into(),
            ..host(json!({"client_id": "app"}))
        };
        let outcome = build_with(
            &host,
            CHAT,
            &mapping(UnregisteredJwtClientBehavior::FallbackTeamMapping),
        )
        .await;
        assert_eq!(outcome, Err(JwtDenial::ManagedAgentNeedsDirectJwt.into()));
        assert_eq!(calls(&host), ["managed_agent"]);
    }

    #[tokio::test]
    async fn scim_deactivated_user_is_denied_after_policy() {
        let host = ScriptedHost {
            users: HashMap::from([(
                "u1",
                User {
                    deactivated: true,
                    ..user("u1", "internal_user", &[])
                },
            )]),
            ..host(json!({"sub": "u1"}))
        };
        let outcome = build_with(&host, CHAT, &settings(config())).await;
        assert_eq!(
            outcome,
            Err(JwtDenial::UserDeactivated {
                user_id: Some("u1".to_owned()),
            }
            .into())
        );
        assert_eq!(calls(&host), ["managed_agent", "resolve_user u1 team=-"]);
    }

    /// A deactivated user is refused right after it is read, before its role and teams are synced
    /// or it is added to a team. It used to be refused after those writes.
    #[tokio::test]
    async fn a_deactivated_user_gets_no_membership_writes() {
        let host = ScriptedHost {
            teams: HashMap::from([("t2", team("t2"))]),
            users: HashMap::from([(
                "u1",
                User {
                    deactivated: true,
                    ..user("u1", "internal_user", &["t1"])
                },
            )]),
            ..host(json!({"sub": "u1", "roles": ["admins"], "groups": ["t2"]}))
        };
        let settings = settings(JwtAuthSettings {
            sync_user_role_and_teams: true,
            roles_jwt_field: Some("roles".into()),
            jwt_litellm_role_map: Some(Box::new([JwtLitellmRoleMap {
                jwt_role: "admin*".to_owned(),
                litellm_role: LitellmRole::ProxyAdmin,
            }])),
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });
        let denial = authorize_with(&host, request(CHAT), &settings, PROVISIONED).await;
        assert_eq!(
            denial,
            Err(JwtDenial::UserDeactivated {
                user_id: Some("u1".to_owned()),
            }
            .into())
        );
        assert_eq!(
            calls(&host),
            ["managed_agent", "team t2", "resolve_user u1 team=t2"]
        );
    }

    fn team_id_of(identity: &Result<JwtIdentity<Labels>, Error>) -> Result<Option<&str>, &Error> {
        identity
            .as_ref()
            .map(|identity| identity.team_id.as_deref())
    }

    /// A token whose team comes from its role: the `Team` role by mapping, the team in `oid`.
    fn rbac_team(config: JwtAuthSettings) -> JwtAuthSettings {
        JwtAuthSettings {
            roles_jwt_field: Some("roles".into()),
            role_mappings: Some(Box::new([RoleMapping {
                role: "team-role".to_owned(),
                internal_role: RbacRole::Team,
            }])),
            object_id_jwt_field: Some("oid".into()),
            ..config
        }
    }

    fn rbac_team_claims() -> Value {
        json!({"roles": ["team-role"], "oid": "t1"})
    }

    #[rstest]
    #[tokio::test]
    async fn verify_a_team_role_jwt_keeps_the_members_membership_without_the_team_row() {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(json!({"sub": "u1", "team": "t1", "oid": "t1"}))
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            object_id_jwt_field: Some("oid".into()),
            ..config()
        });

        let identity = authorize_with(&host, request(CHAT), &settings, None)
            .await
            .unwrap_or_else(|error| panic!("{error:?} {:?}", calls(&host)));

        assert_eq!(
            (identity.team_id.as_deref(), identity.affiliation.holder),
            (
                Some("t1"),
                Holder::Member {
                    user: Named::Stored("u1".to_owned()),
                    team: crate::Team::Unstored("t1".to_owned()),
                    membership: Some("membership u1 t1".to_owned()),
                }
            )
        );
    }

    #[tokio::test]
    async fn a_jwt_is_verified_even_when_userinfo_is_enabled() {
        let host = host(json!({"sub": "u1", "scope": "litellm_proxy_admin"}));
        let settings = settings(config());
        let denial = super::authorize_jwt(
            &host,
            &Token::new("a.b.c"),
            &request(CHAT),
            &settings,
            &policy(&settings),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            denial,
            Error::Jwt(JwtDenial::Verify(VerifyDenial::Malformed(_)))
        ));
        assert_eq!(host.calls(), [] as [&str; 0]);
    }

    #[rstest]
    #[case::mapped_model(true, "gpt-a", Ok(Some("u1")), &["managed_agent", "resolve_user u1 team=-"])]
    #[case::unmapped_model_is_denied_before_the_user_loads(
        true,
        "gpt-b",
        Err(JwtDenial::Rbac(RbacDenial::ScopeModel {
            model: "gpt-b".to_owned(),
            allowed: vec!["gpt-a".to_owned()],
        }).into()),
        &["managed_agent"]
    )]
    #[case::not_enforced(false, "gpt-b", Ok(Some("u1")), &["managed_agent", "resolve_user u1 team=-"])]
    #[tokio::test]
    async fn scope_mappings_gate_the_model(
        #[case] enforce_scope_based_access: bool,
        #[case] model: &'static str,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "scope": "read"}))
        };
        let settings = settings(JwtAuthSettings {
            enforce_scope_based_access,
            scope_mappings: Some(Box::new([ScopeMapping {
                scope: "read".to_owned(),
                models: Some(Box::new(["gpt-a".to_owned()])),
                routes: None,
            }])),
            ..config()
        });
        let request = JwtRequest {
            model: Model::Named(Some(model)),
            ..request(CHAT)
        };
        let identity = authorize_with(&host, request, &settings, None).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.user_id.as_deref()),
            expected.as_ref().map(|user| *user)
        );
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::member_team_outside_the_token(
        json!({"sub": "u1", "groups": ["t1"]}),
        None,
        "t2",
        CHAT,
        Ok(Some("t2"))
    )]
    #[case::existing_team_the_user_is_not_in(
        json!({"sub": "u1", "groups": ["t1"]}),
        None,
        "t9",
        CHAT,
        Err(JwtDenial::Team(TeamDenial::HeaderTeamNotMember { header_value: "t9".to_owned() }).into())
    )]
    #[case::route_outside_team_allowed_routes(
        json!({"sub": "u1", "groups": ["t1"]}),
        None,
        "t2",
        "/key/generate",
        Err(JwtDenial::Team(TeamDenial::HeaderTeamRouteNotAllowed {
            header_value: "t2".to_owned(),
            route: "/key/generate".to_owned(),
        }).into())
    )]
    #[case::fine_tuning_job_read_by_provider_id(
        json!({"sub": "u1", "groups": ["t1"]}),
        None,
        "t2",
        FINE_TUNING_JOB_BY_PROVIDER_ID,
        Ok(Some("t2"))
    )]
    #[case::default_team_is_not_a_claimed_team(
        json!({"sub": "u1"}),
        Some("t9"),
        "t9",
        CHAT,
        Err(JwtDenial::Team(TeamDenial::HeaderTeamNotMember { header_value: "t9".to_owned() }).into())
    )]
    #[tokio::test]
    async fn header_team_outside_the_token_must_be_a_db_membership_under_db_fallback(
        #[case] claims: Value,
        #[case] team_id_default: Option<&str>,
        #[case] header: &'static str,
        #[case] route: &'static str,
        #[case] expected: Result<Option<&str>, Error>,
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1")), ("t2", team("t2")), ("t9", team("t9"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t2"]))]),
            ..host(claims)
        };
        let settings = settings(JwtAuthSettings {
            fallback_to_db_teams: true,
            team_ids_jwt_field: Some("groups".into()),
            team_id_default: team_id_default.map(str::to_owned),
            ..config()
        });
        let request = JwtRequest {
            team_header: Some(header),
            ..request(route)
        };
        let identity = authorize_with(&host, request, &settings, None).await;
        assert_eq!(team_id_of(&identity), expected.as_ref().map(|team| *team));
        assert_eq!(
            calls(&host),
            [
                "managed_agent".to_owned(),
                format!("team {header}"),
                format!("team {header}"),
                format!("resolve_user u1 team={header}"),
            ]
        );
    }

    #[rstest]
    #[case::chat(CHAT)]
    #[case::fine_tuning_job_read_by_provider_id(FINE_TUNING_JOB_BY_PROVIDER_ID)]
    #[tokio::test]
    async fn a_token_with_several_teams_acts_as_the_first_one_a_team_route_allows(
        #[case] route: &'static str,
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1")), ("t2", team("t2"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "groups": ["t1", "t2"]}))
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });

        let identity = authorize_with(&host, request(route), &settings, None).await;

        assert_eq!(team_id_of(&identity), Ok(Some("t1")));
    }

    #[rstest]
    #[case::chat(CHAT, true)]
    #[case::fine_tuning_job_read_by_provider_id(FINE_TUNING_JOB_BY_PROVIDER_ID, false)]
    #[tokio::test]
    async fn a_user_joins_the_selected_team_only_on_a_route_the_team_routes_grant(
        #[case] route: &'static str,
        #[case] joins: bool,
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "groups": ["t1"]}))
        };
        let settings = settings(JwtAuthSettings {
            team_ids_jwt_field: Some("groups".into()),
            ..config()
        });

        let identity = authorize_with(&host, request(route), &settings, PROVISIONED).await;

        assert_eq!(team_id_of(&identity), Ok(Some("t1")));
        assert_eq!(calls(&host).contains(&"add_member u1 t1".to_owned()), joins);
    }

    #[rstest]
    #[tokio::test]
    async fn a_user_joins_a_singular_claim_team_on_a_route_outside_the_team_routes() {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1"))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "team": "t1"}))
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            ..config()
        });

        let identity = authorize_with(
            &host,
            request(GEMINI_GENERATE_CONTENT),
            &settings,
            PROVISIONED,
        )
        .await;

        assert_eq!(team_id_of(&identity), Ok(Some("t1")));
        assert!(calls(&host).contains(&"add_member u1 t1".to_owned()));
    }

    #[rstest]
    #[case::binds_without_a_db_membership(None, Ok(Some("t1")), &["managed_agent"])]
    #[case::header_cannot_swap_it(
        Some("t2"),
        Err(JwtDenial::Team(TeamDenial::HeaderTeamNotAllowed {
            header_value: "t2".to_owned(),
            allowed_team_ids: BTreeSet::new(),
        }).into()),
        &["managed_agent", "alias t2"]
    )]
    #[tokio::test]
    async fn rbac_team_is_pinned_under_db_fallback(
        #[case] header: Option<&'static str>,
        #[case] expected: Result<Option<&str>, Error>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team("t1")), ("t2", team("t2"))]),
            ..host(rbac_team_claims())
        };
        let settings = settings(rbac_team(JwtAuthSettings {
            fallback_to_db_teams: true,
            ..config()
        }));
        let request = JwtRequest {
            team_header: header,
            ..request(CHAT)
        };
        let identity = authorize_with(&host, request, &settings, None).await;
        assert_eq!(team_id_of(&identity), expected.as_ref().map(|team| *team));
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::default_team_is_ignored(
        JwtAuthSettings { team_id_default: Some("tdef".to_owned()), ..config() },
        json!({"sub": "u1"}),
        CHAT,
        Some("t1"),
        &["managed_agent", "resolve_user u1 team=-", "team t1", "membership u1 t1"]
    )]
    #[case::claimed_team_binds(
        JwtAuthSettings { team_id_jwt_field: Some("team".into()), ..config() },
        json!({"sub": "u1", "team": "t2"}),
        CHAT,
        Some("t2"),
        &["managed_agent", "team t2", "resolve_user u1 team=t2"]
    )]
    #[case::aliased_team_binds(
        JwtAuthSettings { team_alias_jwt_field: Some("team_name".into()), ..config() },
        json!({"sub": "u1", "team_name": "eng"}),
        CHAT,
        Some("t3"),
        &["managed_agent", "alias eng", "resolve_user u1 team=t3"]
    )]
    #[case::fine_tuning_job_read_by_provider_id_picks_the_member_team(
        config(),
        json!({"sub": "u1"}),
        FINE_TUNING_JOB_BY_PROVIDER_ID,
        Some("t1"),
        &["managed_agent", "resolve_user u1 team=-", "team t1", "membership u1 t1"]
    )]
    #[case::route_outside_team_allowed_routes_picks_no_team(
        JwtAuthSettings { team_allowed_routes: Box::new(["openai_routes".to_owned()]), ..config() },
        json!({"sub": "u1"}),
        "/key/info",
        None,
        &["managed_agent", "resolve_user u1 team=-", "team t1"]
    )]
    #[tokio::test]
    async fn db_team_fallback_is_only_for_a_token_without_a_team(
        #[case] config: JwtAuthSettings,
        #[case] claims: Value,
        #[case] route: &'static str,
        #[case] team_id: Option<&str>,
        #[case] expected_calls: &[&str],
    ) {
        let host = ScriptedHost {
            teams: HashMap::from([
                ("t1", team("t1")),
                ("t2", team("t2")),
                ("tdef", team("tdef")),
            ]),
            aliases: eng_alias_for_team_t3(),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(claims)
        };
        let settings = settings(JwtAuthSettings {
            fallback_to_db_teams: true,
            ..config
        });
        let identity = authorize_with(&host, request(route), &settings, None)
            .await
            .unwrap();
        assert_eq!(identity.team_id.as_deref(), team_id);
        assert_eq!(calls(&host), expected_calls);
    }

    #[rstest]
    #[case::is_a_team_the_header_may_name(json!({"sub": "u1", "team": "t2"}), Some("t2"))]
    #[case::wins_over_a_team_alias_claim(
        json!({"sub": "u1", "team": "t2", "team_name": "eng"}),
        None
    )]
    #[tokio::test]
    async fn a_singular_team_claim(#[case] claims: Value, #[case] header: Option<&'static str>) {
        let host = ScriptedHost {
            teams: HashMap::from([("t2", team("t2"))]),
            aliases: eng_alias_for_team_t3(),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(claims)
        };
        let settings = settings(JwtAuthSettings {
            team_id_jwt_field: Some("team".into()),
            team_alias_jwt_field: Some("team_name".into()),
            ..config()
        });
        let request = JwtRequest {
            team_header: header,
            ..request(CHAT)
        };

        let identity = authorize_with(&host, request, &settings, None).await;

        assert_eq!(team_id_of(&identity), Ok(Some("t2")));
    }

    #[rstest]
    #[case::header_team(
        JwtAuthSettings { team_ids_jwt_field: Some("groups".into()), ..config() },
        json!({"sub": "u1", "groups": ["t1"]}),
        Some("t1")
    )]
    #[case::rbac_team(rbac_team(config()), rbac_team_claims(), None)]
    #[case::db_fallback_team(
        JwtAuthSettings { fallback_to_db_teams: true, ..config() },
        json!({"sub": "u1"}),
        None
    )]
    #[tokio::test]
    async fn every_team_source_must_grant_an_auth_enforced_pass_through_route(
        #[case] config: JwtAuthSettings,
        #[case] claims: Value,
        #[case] header: Option<&'static str>,
        #[values(true, false)] granted: bool,
    ) {
        let grants = PassthroughGrants {
            allowed: granted.then(|| RouteList::Valid([CHAT.to_owned()].into())),
            denied: None,
        };
        let host = ScriptedHost {
            teams: HashMap::from([("t1", team_with("t1", grants))]),
            users: HashMap::from([("u1", user("u1", "internal_user", &["t1"]))]),
            ..host(claims)
        };
        let forwarded = [CHAT.to_owned()];
        let request = JwtRequest {
            team_header: header,
            auth_enforced_pass_through: true,
            forwarded_routes: ForwardedRoutes(&forwarded),
            ..request(CHAT)
        };
        let identity = authorize_with(&host, request, &settings(config), None).await;
        let denied: Error = JwtDenial::Team(TeamDenial::PassthroughRouteDenied {
            route: CHAT.to_owned(),
            denied_route: None,
        })
        .into();
        assert_eq!(
            team_id_of(&identity),
            if granted {
                Ok(Some("t1"))
            } else {
                Err(&denied)
            }
        );
    }

    const PLAIN_AGENT: RegisteredAgent = RegisteredAgent {
        agent_id: String::new(),
        identity_managed: false,
        has_identity: false,
        has_legacy_identity: false,
    };

    fn agent_settings() -> JwtSettings {
        settings(JwtAuthSettings {
            agent_id_jwt_field: Some("agent".into()),
            admin_allowed_routes: Box::new(["info_routes".to_owned()]),
            ..config()
        })
    }

    fn unregistered_agent() -> Error {
        JwtDenial::UnregisteredAgent {
            agent_id_jwt_field: Some("agent".into()),
            claim: "bot".to_owned(),
        }
        .into()
    }

    #[rstest]
    #[case::registered(Some(PLAIN_AGENT), Ok(Some("a-1")))]
    #[case::unregistered(None, Err(unregistered_agent()))]
    #[case::identity_managed(
        Some(RegisteredAgent { identity_managed: true, ..PLAIN_AGENT }),
        Err(unregistered_agent())
    )]
    #[case::bound_identity(
        Some(RegisteredAgent { has_identity: true, ..PLAIN_AGENT }),
        Err(unregistered_agent())
    )]
    #[case::legacy_identity(
        Some(RegisteredAgent { has_legacy_identity: true, ..PLAIN_AGENT }),
        Err(unregistered_agent())
    )]
    #[tokio::test]
    async fn agent_claim_only_names_an_agent_without_its_own_identity(
        #[case] registered: Option<RegisteredAgent>,
        #[case] expected: Result<Option<&str>, Error>,
        #[values("", "litellm_proxy_admin")] scope: &str,
    ) {
        let host = ScriptedHost {
            agents: registered
                .map(|agent| {
                    let agent = RegisteredAgent {
                        agent_id: "a-1".to_owned(),
                        ..agent
                    };
                    ("bot", agent)
                })
                .into_iter()
                .collect(),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "agent": "bot", "scope": scope}))
        };
        let identity = authorize_with(&host, request("/key/info"), &agent_settings(), None).await;
        assert_eq!(
            identity
                .as_ref()
                .map(|identity| identity.agent_id.as_deref()),
            expected.as_ref().map(|agent| *agent)
        );
        assert_eq!(
            calls(&host)[..2],
            ["managed_agent", "agent bot"],
            "the agent is resolved before any user read, admin or not"
        );
        assert_eq!(calls(&host).len() == 2, expected.is_err());
    }

    #[tokio::test]
    async fn org_alias_and_end_user_claims_reach_the_identity() {
        let host = ScriptedHost {
            orgs: HashMap::from([(
                "acme",
                Org {
                    organization_id: "o1".to_owned(),
                    row: "org o1".to_owned(),
                },
            )]),
            users: HashMap::from([("u1", user("u1", "internal_user", &[]))]),
            ..host(json!({"sub": "u1", "org_name": "acme", "end": "e1"}))
        };
        let settings = settings(JwtAuthSettings {
            org_alias_jwt_field: Some("org_name".into()),
            end_user_id_jwt_field: Some("end".into()),
            ..config()
        });
        let identity = authorize_with(&host, request(CHAT), &settings, None)
            .await
            .unwrap();
        assert_eq!(
            (identity.org_id.as_deref(), identity.end_user_id.as_deref()),
            (Some("o1"), Some("e1"))
        );
        assert_eq!(
            (identity.affiliation, identity.end_user),
            (
                Affiliation {
                    holder: Holder::User(Named::Stored("u1".to_owned())),
                    org: Some(Named::Stored("org o1".to_owned())),
                    project: None,
                },
                Some("end-user e1".to_owned())
            )
        );
        assert_eq!(
            calls(&host),
            [
                "managed_agent",
                "org_alias acme",
                "resolve_user u1 team=-",
                "end_user e1",
            ]
        );
    }

    #[tokio::test]
    async fn opaque_token_with_audience_override_skips_userinfo_and_fails_closed() {
        let host = host(json!({"sub": "u1", "scope": "litellm_proxy_admin"}));
        let settings = settings(config());
        let override_aud = vec!["api://att-billing-mcp".to_owned()];
        let denial = super::authorize_jwt(
            &host,
            &Token::new("opaque-token"),
            &request(CHAT),
            &settings,
            &policy(&settings),
            None,
            Some(&override_aud),
        )
        .await
        .unwrap_err();
        assert!(matches!(
            denial,
            Error::Jwt(JwtDenial::Verify(VerifyDenial::Malformed(_)))
        ));
        assert_eq!(host.calls(), [] as [&str; 0]);
    }

    #[rstest]
    #[case::matching_override_authorizes(
        vec!["api://att-billing-mcp".to_owned()],
        true
    )]
    #[case::empty_override_rejects_audience(vec![], false)]
    #[case::wrong_override_rejects_audience(
        vec!["api://other-mcp".to_owned()],
        false
    )]
    #[tokio::test]
    async fn audience_override_enforces_signed_jwt_audience_in_pipeline(
        #[case] audience_override: Vec<String>,
        #[case] expect_ok: bool,
    ) {
        use crate::error::TokenError;

        const JWKS_URL: &str = "https://idp/jwks";

        let (signed_jwt, jwks) = crate::authn::jwt::test_rs256_token_and_jwks(
            "k1",
            json!({
                "sub": "u1",
                "iss": "https://idp",
                "aud": "api://att-billing-mcp",
                "scope": "litellm_proxy_admin",
                "exp": 4_102_444_800_i64,
            }),
        );

        let host = ScriptedHost {
            fetched: std::collections::HashMap::from([(JWKS_URL.to_owned(), Some(jwks))]),
            ..ScriptedHost::default()
        };
        let settings = JwtSettings {
            public_key_urls: vec![JWKS_URL.to_owned()],
            ..settings(JwtAuthSettings {
                user_id_jwt_field: Some("sub".into()),
                ..JwtAuthSettings::default()
            })
        };

        let result = super::authorize_jwt(
            &host,
            &Token::new(signed_jwt),
            &request("/key/info"),
            &settings,
            &policy(&settings),
            None,
            Some(&audience_override),
        )
        .await;

        if expect_ok {
            assert!(result.is_ok(), "expected Ok, got {result:?}");
        } else {
            let denial = result.unwrap_err();
            assert!(
                matches!(
                    denial,
                    Error::Jwt(JwtDenial::Verify(VerifyDenial::Invalid(
                        TokenError::WrongAudience
                    )))
                ),
                "expected WrongAudience, got {denial:?}"
            );
            assert!(
                !host.calls().iter().any(|c| c.starts_with("resolve_user")),
                "identity lookups must not run on audience denial: {:?}",
                host.calls()
            );
        }
    }
}
