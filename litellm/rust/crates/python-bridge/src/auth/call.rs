use http::Method;
use jiff::Timestamp;
use litellm_config::RouteList;
use litellm_gateway_auth_core::{
    self as core, AgentIdentityFailure, BudgetExceeded, Error, Identity, JwtDenial, KeyHash, Model,
    Outcome, PublicDenial, Refreshed, Request, Token, VerifyDenial,
    authn::{
        jwt::{self, Expected, KeyMappingWrite, KeyOrigin, MappedJwt, MappedKey},
        key::{KeyRecord, Keyed},
    },
    identity::{
        jwt::{
            AgentMode, AliasRead, ClaimIdentity, IdentityRead, JwtIdentity, JwtMapping,
            ManagedAgent, ModelAccess, Org, Provisioning, RegisteredAgent, Team, TeamRead, User,
            UserRead,
        },
        key::{self as key_identity, KeyContext, KeyIdentity, Owner},
    },
    plan::Plan,
    routes::passthrough::{ForwardedRoutes, PassthroughGrants},
};
use litellm_host_python::{from_py, to_py};
use litellm_python_compat::repr::float_repr;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use serde_json::Value;

use super::passthrough::route_list;

use super::{
    convert::{py_method, py_optional_timestamp, py_timestamp, timestamp},
    host::{AuthHostCall, PyRow, PyRows, PythonAuthHost},
    settings::AuthSettings,
    stepper::Stepper,
};

fn presented_token(token: &Bound<'_, PyAny>) -> PyResult<Option<Token>> {
    Ok(token.extract::<Option<String>>()?.map(Token::new))
}

/// The request facts Python passes in, read from a frozen dataclass (`core.AuthRequest`).
#[derive(FromPyObject)]
pub(crate) struct RequestFacts {
    #[pyo3(attribute)]
    route: String,
    #[pyo3(attribute, from_py_with = py_method)]
    method: Option<Method>,
    #[pyo3(attribute, from_py_with = presented_token)]
    token: Option<Token>,
    #[pyo3(attribute)]
    model: Option<String>,
    #[pyo3(attribute)]
    end_user_id: Option<String>,
    #[pyo3(attribute)]
    team_header: Option<String>,
    #[pyo3(attribute)]
    is_llm_api_route: bool,
    #[pyo3(attribute)]
    runs_inference_checks: bool,
    #[pyo3(attribute)]
    auth_enforced_pass_through: bool,
    #[pyo3(attribute)]
    forwarded_routes: Vec<String>,
    #[pyo3(attribute)]
    is_info_route: bool,
    #[pyo3(attribute, from_py_with = py_timestamp)]
    now: Timestamp,
    #[pyo3(attribute)]
    pass_through_open: bool,
    #[pyo3(attribute)]
    from_custom_auth: bool,
}

impl RequestFacts {
    fn request(&self) -> Request<'_> {
        Request {
            route: &self.route,
            method: self.method.as_ref(),
            token: self.token.as_ref(),
            model: Model::Named(self.model.as_deref()),
            end_user_id: self.end_user_id.as_deref(),
            team_header: self.team_header.as_deref(),
            is_llm_api_route: self.is_llm_api_route,
            runs_inference_checks: self.runs_inference_checks,
            auth_enforced_pass_through: self.auth_enforced_pass_through,
            forwarded_routes: ForwardedRoutes(&self.forwarded_routes),
            is_info_route: self.is_info_route,
            pass_through_open: self.pass_through_open,
            from_custom_auth: self.from_custom_auth,
            now: self.now,
        }
    }
}

/// The key fields the core decides on, read from `facts.KeyFacts`.
#[derive(FromPyObject)]
pub(crate) struct KeyFacts {
    #[pyo3(attribute)]
    token: Option<String>,
    #[pyo3(attribute)]
    blocked: bool,
    #[pyo3(attribute, from_py_with = py_optional_timestamp)]
    expires: Option<Timestamp>,
    #[pyo3(attribute)]
    is_proxy_admin: bool,
    #[pyo3(attribute)]
    user_id: Option<String>,
    #[pyo3(attribute)]
    team_id: Option<String>,
    #[pyo3(attribute)]
    team_object_permission_id: Option<String>,
    #[pyo3(attribute)]
    org_id: Option<String>,
    #[pyo3(attribute)]
    project_id: Option<String>,
    #[pyo3(attribute, from_py_with = py_optional_timestamp)]
    last_refreshed_at: Option<Timestamp>,
}

impl From<KeyFacts> for KeyRecord {
    fn from(facts: KeyFacts) -> Self {
        Self {
            token: facts.token.map(KeyHash::new),
            blocked: facts.blocked,
            expires: facts.expires,
            is_proxy_admin: facts.is_proxy_admin,
            user_id: facts.user_id,
            team_id: facts.team_id,
            team_object_permission_id: facts.team_object_permission_id,
            org_id: facts.org_id,
            project_id: facts.project_id,
            last_refreshed_at: facts.last_refreshed_at,
        }
    }
}

/// `litellm.BudgetExceededError`, read as is.
#[derive(FromPyObject)]
pub(crate) struct BudgetFacts {
    #[pyo3(attribute)]
    current_cost: f64,
    #[pyo3(attribute)]
    max_budget: f64,
    #[pyo3(attribute)]
    message: String,
    #[pyo3(attribute)]
    entity_type: Option<String>,
    #[pyo3(attribute)]
    entity_id: Option<String>,
}

impl From<BudgetFacts> for BudgetExceeded {
    fn from(budget: BudgetFacts) -> Self {
        Self {
            current_cost: budget.current_cost,
            max_budget: budget.max_budget,
            message: budget.message,
            subject: None,
            entity_type: budget.entity_type,
            entity_id: budget.entity_id,
        }
    }
}

fn to_keyed(facts: KeyFacts, row: Py<PyAny>) -> Keyed<PyRow> {
    Keyed {
        record: facts.into(),
        row: PyRow::new(row),
    }
}

fn row(py: Python<'_>, row: &PyRow) -> Py<PyAny> {
    row.object(py)
}

fn rows(py: Python<'_>, row: Option<&PyRow>) -> Option<Py<PyAny>> {
    row.map(|row| row.object(py))
}

fn stored_row(py: Python<'_>, named: Option<&core::Named<PyRow>>) -> Option<Py<PyAny>> {
    rows(py, named.and_then(core::Named::as_stored))
}

/// `facts.TeamFacts`
#[derive(FromPyObject)]
pub(crate) struct TeamFacts {
    #[pyo3(attribute)]
    team_id: String,
    #[pyo3(attribute)]
    models: Option<Vec<String>>,
    #[pyo3(attribute, from_py_with = route_list)]
    allowed_passthrough_routes: Option<RouteList>,
    #[pyo3(attribute, from_py_with = route_list)]
    denied_passthrough_routes: Option<RouteList>,
    #[pyo3(attribute)]
    members: Vec<String>,
    #[pyo3(attribute)]
    roster: Option<Py<PyAny>>,
}

fn team(facts: TeamFacts, row: Py<PyAny>) -> Team<PyRow> {
    Team {
        team_id: facts.team_id,
        models: facts.models,
        passthrough: PassthroughGrants {
            allowed: facts.allowed_passthrough_routes,
            denied: facts.denied_passthrough_routes,
        },
        members: facts.members,
        row: PyRow::team(row, facts.roster),
    }
}

/// A team read: the team, or `facts.TeamMissing` / `facts.AliasMissing` naming why there is none.
#[derive(FromPyObject)]
pub(crate) enum TeamResponse {
    Found(TeamFacts),
    Missing(String),
}

/// `facts.UserFacts`
#[derive(FromPyObject)]
pub(crate) struct UserFacts {
    #[pyo3(attribute)]
    user_id: String,
    #[pyo3(attribute)]
    user_email: Option<String>,
    #[pyo3(attribute)]
    user_role: Option<String>,
    #[pyo3(attribute)]
    teams: Vec<String>,
    #[pyo3(attribute)]
    deactivated: bool,
}

/// `ManagedAgentContext`, read as is. The context itself is the row.
#[derive(FromPyObject)]
pub(crate) struct ManagedAgentFacts {
    #[pyo3(attribute)]
    mode: String,
    #[pyo3(attribute)]
    agent_id: String,
    #[pyo3(attribute)]
    user_id: Option<String>,
}

/// `AgentIdentityFailure`, read as is.
#[derive(FromPyObject)]
pub(crate) struct AgentFailureFacts {
    #[pyo3(attribute)]
    code: String,
    #[pyo3(attribute)]
    message: String,
}

/// `facts.RegisteredAgentFacts`
#[derive(FromPyObject)]
pub(crate) struct RegisteredAgentFacts {
    #[pyo3(attribute)]
    agent_id: String,
    #[pyo3(attribute)]
    identity_managed: bool,
    #[pyo3(attribute)]
    has_identity: bool,
    #[pyo3(attribute)]
    has_legacy_identity: bool,
}

/// The question Python answers next, or the call's result.
#[pyclass(frozen, name = "RustAuthStep", module = "litellm.rust_bridge._rust")]
pub(crate) enum AuthStep {
    ValidatedEndUserId {
        end_user_id: String,
    },
    PrefetchIdentity {
        token: Option<String>,
        end_user_id: Option<String>,
    },
    EndUser {
        end_user_id: Option<String>,
    },
    CachedKey {
        hash: String,
    },
    UiKey {
        token: String,
    },
    EvictKey {
        hash: String,
    },
    CachedTeam {
        team_id: String,
    },
    WithTeam {
        key: Py<PyAny>,
        team: Py<PyAny>,
    },
    DbKey {
        hash: String,
        end_user: Py<PyAny>,
    },
    WithTempBudget {
        key: Py<PyAny>,
    },
    NormalizeModel {
        key: Py<PyAny>,
    },
    PrefetchAuthObjects {
        key: Py<PyAny>,
        end_user: Py<PyAny>,
    },
    KeyOwner {
        user_id: String,
    },
    KeySkipsBudgetChecks {
        key: Py<PyAny>,
    },
    TeamMemberBudget {
        key: Py<PyAny>,
        owner: Option<Py<PyAny>>,
    },
    KeyBudgets {
        key: Py<PyAny>,
        owner: Option<Py<PyAny>>,
        runs_inference_checks: bool,
    },
    JwtUserModelBudget {
        user: Py<PyAny>,
        user_id: String,
        team_id: Option<String>,
    },
    KeyTeam {
        team_id: String,
    },
    ObjectPermission {
        id: String,
    },
    Project {
        project_id: String,
    },
    ProxyBudgetAlert {
        key: Py<PyAny>,
    },
    FetchJson {
        url: String,
    },
    FetchUserinfo {
        endpoint: String,
        token: String,
    },
    CachedDocument {
        key: String,
    },
    CacheDocument {
        key: String,
        value: Py<PyAny>,
        ttl_seconds: f64,
    },
    CachedKeyMapping {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
    },
    CacheKeyMapping {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
        value: Py<PyAny>,
        ttl_seconds: f64,
    },
    ForgetKeyMapping {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
    },
    Team {
        team_id: String,
        upsert: bool,
    },
    TeamByAlias {
        alias: String,
    },
    GrantingTeam {
        team_id: String,
    },
    BindTeamMember {
        team: Py<PyAny>,
        roster: Py<PyAny>,
        user_id: String,
    },
    LoadTeamMembership {
        user_id: String,
        team_id: String,
        for_key: bool,
    },
    TeamModelAccess {
        team: Py<PyAny>,
        model: String,
    },
    User {
        user_id: String,
        user_email: Option<String>,
        sso_user_id: Option<String>,
        upsert: bool,
        email_verified: Option<Py<PyAny>>,
    },
    ResolveUserIdentity {
        user_id: String,
        user_email: Option<String>,
        sso_user_id: Option<String>,
        upsert: bool,
        team_id: Option<String>,
        email_verified: Option<Py<PyAny>>,
    },
    SetUserRole {
        user: Py<PyAny>,
        role: String,
    },
    PatchTeamMembership {
        user: Py<PyAny>,
        add: Vec<String>,
        remove: Vec<String>,
    },
    AddTeamMember {
        user_id: String,
        team_id: String,
    },
    Org {
        org_id: String,
        for_key: bool,
    },
    OrgByAlias {
        alias: String,
    },
    JwtEndUser {
        end_user_id: String,
    },
    KeyMappingHash {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
    },
    KeyByHash {
        hash: String,
    },
    ReusableKeyHash {
        user_id: String,
        team_id: Option<String>,
    },
    CreateKeyMapping {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
        behavior: String,
        existing_hash: Option<String>,
        team_id: Option<String>,
        user_id: Option<String>,
        org_id: Option<String>,
        agent_id: Option<String>,
    },
    ManagedAgent {
        claims: Py<PyAny>,
    },
    RecordAgentAuthentication {
        agent: Py<PyAny>,
    },
    RegisteredAgent {
        claim: String,
    },
    DelegatedAgentTeam {
        user_id: Option<String>,
        agent_id: String,
        team_id: Option<String>,
        explicit_team: bool,
        allowed_team_ids: Option<Vec<String>>,
    },
    CustomValidate {
        claims: Py<PyAny>,
    },
    Done {
        outcome: Py<AuthOutcome>,
    },
}

/// How a call ended, by entry point.
enum Ended {
    Outcome(Outcome<PyRows>),
    KeyOrganization(Option<PyRow>),
    KeyMembership(Option<PyRow>),
    Verified(Result<jwt::Claims, Error>),
    Authorized(Result<Box<JwtIdentity<PyRows>>, Error>),
    Resolved(Result<ClaimIdentity<PyRow>, Error>),
    Mapped(Result<JwtMapping<PyRow>, Error>),
}

/// What a call ended with. Python projects an identity into `UserAPIKeyAuth` and maps a denial to
/// its public error, each in one place (`core.project`, `core.raise_denial`).
#[pyclass(frozen, name = "RustAuthOutcome", module = "litellm.rust_bridge._rust")]
pub(crate) struct AuthOutcome(Ended);

/// Which path authenticates the request, for the host's dispatch.
#[pyclass(
    frozen,
    eq,
    skip_from_py_object,
    name = "RustPlan",
    module = "litellm.rust_bridge._rust"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanView {
    Public,
    OAuth2Introspection,
    OAuth2Proxy,
    JwtWithOperatorCode,
    Jwt,
    PassThroughOpen,
    Key,
}

impl From<Plan> for PlanView {
    fn from(plan: Plan) -> Self {
        match plan {
            Plan::Public => Self::Public,
            Plan::OAuth2Introspection => Self::OAuth2Introspection,
            Plan::OAuth2Proxy => Self::OAuth2Proxy,
            Plan::JwtWithOperatorCode => Self::JwtWithOperatorCode,
            Plan::Jwt => Self::Jwt,
            Plan::PassThroughOpen => Self::PassThroughOpen,
            Plan::Key => Self::Key,
        }
    }
}

/// The path to run, or the license error for a path the proxy may not run.
#[derive(IntoPyObject)]
enum Planned {
    Plan(PlanView),
    Denial(DenialView),
}

/// The team values a virtual key carries, for `core.project`.
#[pyclass(frozen, name = "RustTeamGrant", module = "litellm.rust_bridge._rust")]
pub(crate) enum TeamGrantView {
    NoTeam(),
    Loaded {
        team: Py<PyAny>,
    },
    /// The key's own copy, with the object permission it names.
    KeyCopy {
        object_permission: Option<Py<PyAny>>,
    },
}

/// The rows a virtual key passed its checks with, which `core.project` converts.
#[pyclass(
    frozen,
    get_all,
    name = "RustKeyContext",
    module = "litellm.rust_bridge._rust"
)]
pub(crate) struct KeyContextView {
    key: Py<PyAny>,
    end_user: Py<PyAny>,
    owner: Option<Py<PyAny>>,
    /// A `RustTeamGrant` variant.
    team: Py<PyAny>,
    project: Option<Py<PyAny>>,
}

#[pymethods]
impl KeyContextView {
    #[new]
    #[pyo3(signature = (key, end_user, *, owner = None, team, project = None))]
    fn py_new(
        key: Py<PyAny>,
        end_user: Py<PyAny>,
        owner: Option<Py<PyAny>>,
        team: Bound<'_, TeamGrantView>,
        project: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            key,
            end_user,
            owner,
            team: team.into_any().unbind(),
            project,
        }
    }
}

impl KeyContextView {
    fn new(py: Python<'_>, context: &KeyContext<PyRows>) -> PyResult<Py<Self>> {
        let affiliation = &context.affiliation;
        let team = match affiliation.holder.team() {
            Some(core::Team::Unstored(_)) | None => TeamGrantView::NoTeam(),
            Some(core::Team::Row(team)) => TeamGrantView::Loaded {
                team: row(py, team),
            },
            Some(core::Team::KeyCopy(copy)) => TeamGrantView::KeyCopy {
                object_permission: rows(py, copy.object_permission.as_ref()),
            },
        };
        Py::new(
            py,
            Self {
                key: row(py, &context.key),
                end_user: row(py, &context.end_user),
                owner: stored_row(py, affiliation.holder.user()),
                team: team.into_pyobject(py)?.into_any().unbind(),
                project: stored_row(py, affiliation.project.as_ref()),
            },
        )
    }
}

/// Who the request authenticated as, for `core.project`.
#[pyclass(frozen, name = "RustIdentity", module = "litellm.rust_bridge._rust")]
pub(crate) enum IdentityView {
    NoMasterKey {
        token: Option<String>,
    },
    UserAuthRoute(),
    CachedAdmin {
        key: Py<PyAny>,
        end_user: Py<PyAny>,
    },
    MasterKey {
        hash: String,
        end_user: Py<PyAny>,
    },
    VirtualKey {
        context: Py<KeyContextView>,
    },
    /// A JWT mapped onto an existing virtual key that passed the key checks.
    MappedJwtKey {
        claims: Py<PyAny>,
        end_user_id: Option<String>,
        user_email: Option<String>,
        context: Py<KeyContextView>,
    },
    /// A JWT mapped onto a key written for it that passed the key checks. `org_id` is the JWT's
    /// and is set only for a key created for it. `user` is the user the policy loaded before the
    /// auto-registration.
    AutoRegisteredJwtKey {
        claims: Py<PyAny>,
        end_user_id: Option<String>,
        user_email: Option<String>,
        org_id: Option<String>,
        user: Option<Py<PyAny>>,
        context: Py<KeyContextView>,
    },
    /// A key auto-registered for a JWT that stands in for it without the key checks, with the
    /// key's project. `org_id` and `user` are as on `AutoRegisteredJwtKey`.
    AutoRegisteredJwt {
        claims: Py<PyAny>,
        end_user_id: Option<String>,
        user_email: Option<String>,
        org_id: Option<String>,
        user: Option<Py<PyAny>>,
        key: Py<PyAny>,
        project: Option<Py<PyAny>>,
    },
    /// A JWT's ids and the rows behind them: the outcome of a JWT that acts as itself, or
    /// `authorize_jwt`'s result.
    Jwt {
        claims: Py<PyAny>,
        is_proxy_admin: bool,
        user_id: Option<String>,
        user_email: Option<String>,
        team_id: Option<String>,
        org_id: Option<String>,
        end_user_id: Option<String>,
        agent_id: Option<String>,
        managed_agent: Option<Py<PyAny>>,
        user: Option<Py<PyAny>>,
        team: Option<Py<PyAny>>,
        membership: Option<Py<PyAny>>,
        org: Option<Py<PyAny>>,
        end_user: Option<Py<PyAny>>,
    },
}

/// The JWT's `org_id`, which only a key created for the JWT takes.
fn minted_org_id(origin: &KeyOrigin) -> Option<String> {
    match origin {
        KeyOrigin::AutoRegistered {
            minted: true,
            org_id,
        } => org_id.clone(),
        KeyOrigin::Mapping | KeyOrigin::AutoRegistered { minted: false, .. } => None,
    }
}

impl IdentityView {
    fn jwt(py: Python<'_>, jwt: &JwtIdentity<PyRows>) -> PyResult<Self> {
        Ok(Self::Jwt {
            claims: to_py(py, &jwt.claims)?,
            is_proxy_admin: jwt.is_proxy_admin,
            user_id: jwt.user_id.clone(),
            user_email: jwt.user_email.clone(),
            team_id: jwt.team_id.clone(),
            org_id: jwt.org_id.clone(),
            end_user_id: jwt.end_user_id.clone(),
            agent_id: jwt.agent_id.clone(),
            managed_agent: jwt.managed_agent.as_ref().map(|agent| row(py, &agent.row)),
            user: stored_row(py, jwt.affiliation.holder.user()),
            team: match jwt.affiliation.holder.team() {
                Some(core::Team::Row(team)) => Some(row(py, team)),
                Some(core::Team::Unstored(_) | core::Team::KeyCopy(_)) | None => None,
            },
            membership: rows(py, jwt.affiliation.holder.membership()),
            org: stored_row(py, jwt.affiliation.org.as_ref()),
            end_user: rows(py, jwt.end_user.as_ref()),
        })
    }

    fn mapped_jwt(
        py: Python<'_>,
        mapped: &MappedJwt<PyRow>,
        context: &KeyContext<PyRows>,
    ) -> PyResult<Self> {
        let claims = to_py(py, &mapped.claims)?;
        let end_user_id = mapped.end_user_id.clone();
        let user_email = mapped.user_email.clone();
        let context = KeyContextView::new(py, context)?;
        Ok(match &mapped.origin {
            KeyOrigin::Mapping => Self::MappedJwtKey {
                claims,
                end_user_id,
                user_email,
                context,
            },
            KeyOrigin::AutoRegistered { .. } => Self::AutoRegisteredJwtKey {
                claims,
                end_user_id,
                user_email,
                org_id: minted_org_id(&mapped.origin),
                user: rows(py, mapped.user.as_ref()),
                context,
            },
        })
    }

    fn new(py: Python<'_>, identity: &Identity<PyRows>) -> PyResult<Self> {
        Ok(match identity {
            Identity::Key(KeyIdentity::NoMasterKey { token }) => Self::NoMasterKey {
                token: token.as_ref().map(|token| token.expose().to_owned()),
            },
            Identity::Key(KeyIdentity::UserAuthRoute) => Self::UserAuthRoute(),
            Identity::Key(KeyIdentity::CachedAdmin { key, end_user }) => Self::CachedAdmin {
                key: row(py, key),
                end_user: row(py, end_user),
            },
            Identity::Key(KeyIdentity::MasterKey { hash, end_user }) => Self::MasterKey {
                hash: hash.as_str().to_owned(),
                end_user: row(py, end_user),
            },
            Identity::Key(KeyIdentity::VirtualKey(context)) => Self::VirtualKey {
                context: KeyContextView::new(py, context)?,
            },
            Identity::MappedJwtKey(mapped, context) => Self::mapped_jwt(py, mapped, context)?,
            Identity::Jwt(jwt) => Self::jwt(py, jwt)?,
            Identity::AutoRegisteredJwt(registered) => Self::AutoRegisteredJwt {
                claims: to_py(py, &registered.jwt.claims)?,
                end_user_id: registered.jwt.end_user_id.clone(),
                user_email: registered.jwt.user_email.clone(),
                org_id: minted_org_id(&registered.jwt.origin),
                user: rows(py, registered.jwt.user.as_ref()),
                key: row(py, &registered.key),
                project: rows(py, registered.project.as_ref()),
            },
        })
    }
}

/// `JWTIdentity`
#[pyclass(
    frozen,
    get_all,
    name = "RustClaimIdentity",
    module = "litellm.rust_bridge._rust"
)]
pub(crate) struct ClaimIdentityView {
    is_proxy_admin: bool,
    user_id: Option<String>,
    agent_id: Option<String>,
    user: Option<Py<PyAny>>,
}

/// What `_resolve_jwt_to_virtual_key` found. A `Key` is the one the host kept from `key_by_hash`.
#[pyclass(
    frozen,
    eq,
    skip_from_py_object,
    name = "RustJwtMapping",
    module = "litellm.rust_bridge._rust"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappingView {
    Key,
    Pending,
    Unmapped,
}

/// A denial as the exception the proxy raises for it; `core.raise_denial` only constructs it.
#[pyclass(frozen, name = "RustDenial", module = "litellm.rust_bridge._rust")]
pub(crate) enum DenialView {
    Proxy {
        status: u16,
        message: String,
        error_type: String,
        param: Option<String>,
    },
    Http {
        status: u16,
        detail: String,
    },
    InvalidVirtualKey {
        status: u16,
        detail: String,
    },
    ModelAccess {
        status: u16,
        detail: String,
        internal_message: String,
    },
    Plain {
        message: String,
    },
    BudgetExceeded {
        current_cost: f64,
        max_budget: f64,
        message: String,
        entity_type: Option<String>,
        entity_id: Option<String>,
    },
    TeamNotFound {
        team_id: String,
    },
    KeyNotFound {
        hash: String,
    },
    NoMatchingJwtPublicKey {
        message: String,
    },
    IdJagNotBearer {
        message: String,
    },
}

impl From<PublicDenial> for DenialView {
    fn from(denial: PublicDenial) -> Self {
        match denial {
            PublicDenial::Proxy {
                status,
                message,
                error_type,
                param,
            } => Self::Proxy {
                status,
                message,
                error_type: <&'static str>::from(error_type).to_owned(),
                param,
            },
            PublicDenial::Http { status, detail } => Self::Http { status, detail },
            PublicDenial::InvalidVirtualKey { status, detail } => {
                Self::InvalidVirtualKey { status, detail }
            }
            PublicDenial::ModelAccess {
                status,
                detail,
                internal_message,
            } => Self::ModelAccess {
                status,
                detail,
                internal_message,
            },
            PublicDenial::Plain { message } => Self::Plain { message },
            PublicDenial::BudgetExceeded(budget) => Self::BudgetExceeded {
                current_cost: budget.current_cost,
                max_budget: budget.max_budget,
                message: match &budget.subject {
                    Some(subject) => format!(
                        "Budget has been exceeded! {subject} Current cost: {}, Max budget: {}",
                        float_repr(budget.current_cost),
                        float_repr(budget.max_budget)
                    ),
                    None => budget.message,
                },
                entity_type: budget.entity_type,
                entity_id: budget.entity_id,
            },
            PublicDenial::TeamNotFound { team_id } => Self::TeamNotFound { team_id },
            PublicDenial::KeyNotFound { hash } => Self::KeyNotFound {
                hash: hash.as_str().to_owned(),
            },
            PublicDenial::NoMatchingJwtPublicKey { message } => {
                Self::NoMatchingJwtPublicKey { message }
            }
            PublicDenial::IdJagNotBearer { message } => Self::IdJagNotBearer { message },
        }
    }
}

#[pymethods]
impl AuthOutcome {
    #[getter]
    fn key_organization(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        match &self.0 {
            Ended::KeyOrganization(organization) => rows(py, organization.as_ref()),
            _ => None,
        }
    }

    #[getter]
    fn key_membership(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        match &self.0 {
            Ended::KeyMembership(membership) => rows(py, membership.as_ref()),
            _ => None,
        }
    }

    #[getter]
    fn is_denied(&self) -> bool {
        self.public_denial().is_some()
    }

    #[getter]
    fn identity(&self, py: Python<'_>) -> PyResult<Option<IdentityView>> {
        match &self.0 {
            Ended::Outcome(Outcome::Authenticated(identity)) => {
                IdentityView::new(py, identity).map(Some)
            }
            Ended::Authorized(Ok(identity)) => IdentityView::jwt(py, identity).map(Some),
            _ => Ok(None),
        }
    }

    #[getter]
    fn denial(&self) -> Option<DenialView> {
        self.public_denial().map(DenialView::from)
    }

    /// Whether the denial came before the credential authenticated, which keeps it out of the spend logs.
    #[getter]
    fn failed_authentication(&self) -> bool {
        match &self.0 {
            Ended::Outcome(Outcome::Denied(error, _))
            | Ended::Verified(Err(error))
            | Ended::Authorized(Err(error))
            | Ended::Resolved(Err(error))
            | Ended::Mapped(Err(error)) => error.failed_authentication(),
            _ => false,
        }
    }

    /// The key the request had resolved before it was denied, which labels the failure.
    #[getter]
    fn denied_key(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        match &self.0 {
            Ended::Outcome(Outcome::Denied(_, key)) => rows(py, key.as_ref()),
            _ => None,
        }
    }

    /// The verified claims, for `verify_jwt` and `verify_jwt_assertion`.
    #[getter]
    fn claims(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            Ended::Verified(Ok(claims)) => to_py(py, &claims.0).map(Some),
            _ => Ok(None),
        }
    }

    /// Whether an assertion was refused for what it is rather than for an unreachable JWKS.
    #[getter]
    fn assertion_rejected(&self) -> bool {
        matches!(
            &self.0,
            Ended::Verified(Err(Error::Jwt(JwtDenial::Verify(VerifyDenial::Assertion(
                _
            )))))
        )
    }

    #[getter]
    fn claim_identity(&self, py: Python<'_>) -> Option<ClaimIdentityView> {
        match &self.0 {
            Ended::Resolved(Ok(identity)) => Some(ClaimIdentityView {
                is_proxy_admin: identity.is_proxy_admin,
                user_id: identity.user_id.clone(),
                agent_id: identity.agent_id.clone(),
                user: rows(py, identity.user.as_ref()),
            }),
            _ => None,
        }
    }

    #[getter]
    fn mapping(&self) -> Option<MappingView> {
        match &self.0 {
            Ended::Mapped(Ok(JwtMapping::Key(_))) => Some(MappingView::Key),
            Ended::Mapped(Ok(JwtMapping::Pending)) => Some(MappingView::Pending),
            Ended::Mapped(Ok(JwtMapping::Unmapped)) => Some(MappingView::Unmapped),
            _ => None,
        }
    }

    /// The key a `Key` mapping names.
    #[getter]
    fn mapped_key(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        match &self.0 {
            Ended::Mapped(Ok(JwtMapping::Key(mapped))) => Some(row(py, &mapped.key.row)),
            _ => None,
        }
    }
}

impl AuthOutcome {
    fn public_denial(&self) -> Option<PublicDenial> {
        match &self.0 {
            Ended::Outcome(Outcome::Denied(error, _))
            | Ended::Verified(Err(error))
            | Ended::Authorized(Err(error))
            | Ended::Resolved(Err(error))
            | Ended::Mapped(Err(error)) => error.public(),
            _ => None,
        }
    }
}

fn role(role: litellm_config::LitellmRole) -> String {
    <&str>::from(role).to_owned()
}

impl AuthStep {
    fn for_call(py: Python<'_>, host_call: &AuthHostCall) -> PyResult<Self> {
        Ok(match host_call {
            AuthHostCall::ValidatedEndUserId { end_user_id, .. } => Self::ValidatedEndUserId {
                end_user_id: end_user_id.clone(),
            },
            AuthHostCall::PrefetchIdentity {
                token, end_user_id, ..
            } => Self::PrefetchIdentity {
                token: token.as_ref().map(|token| token.expose().to_owned()),
                end_user_id: end_user_id.clone(),
            },
            AuthHostCall::EndUser { end_user_id, .. } => Self::EndUser {
                end_user_id: end_user_id.clone(),
            },
            AuthHostCall::CachedKey { hash, .. } => Self::CachedKey {
                hash: hash.as_str().to_owned(),
            },
            AuthHostCall::UiKey { token, .. } => Self::UiKey {
                token: token.expose().to_owned(),
            },
            AuthHostCall::EvictKey { hash, .. } => Self::EvictKey {
                hash: hash.as_str().to_owned(),
            },
            AuthHostCall::CachedTeam { team_id, .. } => Self::CachedTeam {
                team_id: team_id.clone(),
            },
            AuthHostCall::WithTeam { key, team, .. } => Self::WithTeam {
                key: row(py, key),
                team: row(py, team),
            },
            AuthHostCall::DbKey { hash, end_user, .. } => Self::DbKey {
                hash: hash.as_str().to_owned(),
                end_user: row(py, end_user),
            },
            AuthHostCall::WithTempBudget { key, .. } => Self::WithTempBudget { key: row(py, key) },
            AuthHostCall::NormalizeModel { key, .. } => Self::NormalizeModel { key: row(py, key) },
            AuthHostCall::PrefetchAuthObjects { key, end_user, .. } => Self::PrefetchAuthObjects {
                key: row(py, key),
                end_user: row(py, end_user),
            },
            AuthHostCall::KeyOwner { user_id, .. } => Self::KeyOwner {
                user_id: user_id.clone(),
            },
            AuthHostCall::KeySkipsBudgetChecks { key, .. } => {
                Self::KeySkipsBudgetChecks { key: row(py, key) }
            }
            AuthHostCall::TeamMemberBudget { key, owner, .. } => Self::TeamMemberBudget {
                key: row(py, key),
                owner: rows(py, owner.as_ref()),
            },
            AuthHostCall::KeyBudgets {
                key,
                owner,
                runs_inference_checks,
                ..
            } => Self::KeyBudgets {
                key: row(py, key),
                owner: rows(py, owner.as_ref()),
                runs_inference_checks: *runs_inference_checks,
            },
            AuthHostCall::JwtUserModelBudget {
                user,
                user_id,
                team_id,
                ..
            } => Self::JwtUserModelBudget {
                user: row(py, user),
                user_id: user_id.clone(),
                team_id: team_id.clone(),
            },
            AuthHostCall::KeyTeam { team_id, .. } => Self::KeyTeam {
                team_id: team_id.clone(),
            },
            AuthHostCall::ObjectPermission { id, .. } => Self::ObjectPermission { id: id.clone() },
            AuthHostCall::Project { project_id, .. } => Self::Project {
                project_id: project_id.clone(),
            },
            AuthHostCall::ProxyBudgetAlert { key, .. } => {
                Self::ProxyBudgetAlert { key: row(py, key) }
            }
            AuthHostCall::FetchJson { url, .. } => Self::FetchJson { url: url.clone() },
            AuthHostCall::FetchUserinfo {
                endpoint, token, ..
            } => Self::FetchUserinfo {
                endpoint: endpoint.clone(),
                token: token.expose().to_owned(),
            },
            AuthHostCall::CachedDocument { key, .. } => Self::CachedDocument { key: key.clone() },
            AuthHostCall::CacheDocument {
                key, value, ttl, ..
            } => Self::CacheDocument {
                key: key.clone(),
                value: to_py(py, &**value)?,
                ttl_seconds: ttl.as_secs_f64(),
            },
            AuthHostCall::CachedKeyMapping { claim, .. } => Self::CachedKeyMapping {
                claim_field: claim.field.clone(),
                claim_value: claim.value.clone(),
                issuer: claim.issuer.clone(),
            },
            AuthHostCall::CacheKeyMapping {
                claim, value, ttl, ..
            } => Self::CacheKeyMapping {
                claim_field: claim.field.clone(),
                claim_value: claim.value.clone(),
                issuer: claim.issuer.clone(),
                value: to_py(py, &**value)?,
                ttl_seconds: ttl.as_secs_f64(),
            },
            AuthHostCall::ForgetKeyMapping { claim, .. } => Self::ForgetKeyMapping {
                claim_field: claim.field.clone(),
                claim_value: claim.value.clone(),
                issuer: claim.issuer.clone(),
            },
            AuthHostCall::Team {
                team_id, upsert, ..
            } => Self::Team {
                team_id: team_id.clone(),
                upsert: *upsert,
            },
            AuthHostCall::TeamByAlias { alias, .. } => Self::TeamByAlias {
                alias: alias.clone(),
            },
            AuthHostCall::GrantingTeam { team_id, .. } => Self::GrantingTeam {
                team_id: team_id.clone(),
            },
            AuthHostCall::BindTeamMember {
                team,
                roster,
                user_id,
                ..
            } => Self::BindTeamMember {
                team: team.object(py),
                roster: roster.clone_ref(py),
                user_id: user_id.clone(),
            },
            AuthHostCall::LoadTeamMembership {
                user_id,
                team_id,
                for_key,
                ..
            } => Self::LoadTeamMembership {
                user_id: user_id.clone(),
                team_id: team_id.clone(),
                for_key: *for_key,
            },
            AuthHostCall::TeamModelAccess { team, model, .. } => Self::TeamModelAccess {
                team: row(py, team),
                model: model.clone(),
            },
            AuthHostCall::User { lookup, .. } => Self::User {
                user_id: lookup.user_id.clone(),
                user_email: lookup.user_email.clone(),
                sso_user_id: lookup.sso_user_id.clone(),
                upsert: lookup.upsert,
                email_verified: lookup
                    .email_verified
                    .as_ref()
                    .map(|value| to_py(py, value))
                    .transpose()?,
            },
            AuthHostCall::ResolveUserIdentity {
                lookup, team_id, ..
            } => Self::ResolveUserIdentity {
                user_id: lookup.user_id.clone(),
                user_email: lookup.user_email.clone(),
                sso_user_id: lookup.sso_user_id.clone(),
                upsert: lookup.upsert,
                team_id: team_id.clone(),
                email_verified: lookup
                    .email_verified
                    .as_ref()
                    .map(|value| to_py(py, value))
                    .transpose()?,
            },
            AuthHostCall::SetUserRole {
                user,
                role: new_role,
                ..
            } => Self::SetUserRole {
                user: row(py, user),
                role: role(*new_role),
            },
            AuthHostCall::PatchTeamMembership {
                user, add, remove, ..
            } => Self::PatchTeamMembership {
                user: row(py, user),
                add: add.clone(),
                remove: remove.clone(),
            },
            AuthHostCall::AddTeamMember {
                user_id, team_id, ..
            } => Self::AddTeamMember {
                user_id: user_id.clone(),
                team_id: team_id.clone(),
            },
            AuthHostCall::Org {
                org_id, for_key, ..
            } => Self::Org {
                org_id: org_id.clone(),
                for_key: *for_key,
            },
            AuthHostCall::OrgByAlias { alias, .. } => Self::OrgByAlias {
                alias: alias.clone(),
            },
            AuthHostCall::JwtEndUser { end_user_id, .. } => Self::JwtEndUser {
                end_user_id: end_user_id.clone(),
            },
            AuthHostCall::KeyMappingHash {
                claim_field,
                claim_value,
                issuer,
                ..
            } => Self::KeyMappingHash {
                claim_field: claim_field.clone(),
                claim_value: claim_value.clone(),
                issuer: issuer.clone(),
            },
            AuthHostCall::KeyByHash { hash, .. } => Self::KeyByHash {
                hash: hash.as_str().to_owned(),
            },
            AuthHostCall::ReusableKeyHash {
                user_id, team_id, ..
            } => Self::ReusableKeyHash {
                user_id: user_id.clone(),
                team_id: team_id.clone(),
            },
            AuthHostCall::CreateKeyMapping { row, .. } => Self::CreateKeyMapping {
                claim_field: row.claim_field.clone(),
                claim_value: row.claim_value.clone(),
                issuer: row.issuer.clone(),
                behavior: row.behavior.to_owned(),
                existing_hash: row
                    .existing_hash
                    .as_ref()
                    .map(|hash| hash.as_str().to_owned()),
                team_id: row.team_id.clone(),
                user_id: row.user_id.clone(),
                org_id: row.org_id.clone(),
                agent_id: row.agent_id.clone(),
            },
            AuthHostCall::ManagedAgent { claims, .. } => Self::ManagedAgent {
                claims: to_py(py, claims)?,
            },
            AuthHostCall::RecordAgentAuthentication { agent, .. } => {
                Self::RecordAgentAuthentication {
                    agent: row(py, agent),
                }
            }
            AuthHostCall::RegisteredAgent { claim, .. } => Self::RegisteredAgent {
                claim: claim.clone(),
            },
            AuthHostCall::DelegatedAgentTeam { delegation, .. } => Self::DelegatedAgentTeam {
                user_id: delegation.user_id.clone(),
                agent_id: delegation.agent_id.clone(),
                team_id: delegation.team_id.clone(),
                explicit_team: delegation.explicit_team,
                allowed_team_ids: delegation.allowed_team_ids.clone(),
            },
            AuthHostCall::CustomValidate { claims, .. } => Self::CustomValidate {
                claims: to_py(py, claims)?,
            },
        })
    }
}

type Called = Result<AuthOutcome, Error>;

/// A denial ends the call with an outcome. A host failure makes `resume` raise instead, so
/// `core.drive` re-raises the host's own exception.
fn to_outcome<T>(result: Result<T, Error>, end: impl FnOnce(Result<T, Error>) -> Ended) -> Called {
    match result {
        Err(error) if error.is_host_failure() => Err(error),
        result => Ok(AuthOutcome(end(result))),
    }
}

/// One authentication call, driven from Python by `core.drive`: `resume()` returns the next
/// `RustAuthStep`, Python answers it with the method for its reply type, and resumes again until
/// `Done`. A step Python could not answer is reported with `fail`.
#[pyclass(frozen, name = "RustAuth", module = "litellm.rust_bridge._rust")]
pub(crate) struct AuthCall {
    stepper: Stepper<AuthHostCall, Called>,
}

fn call<F>(body: impl FnOnce(PythonAuthHost) -> F) -> AuthCall
where
    F: Future<Output = Called> + Send + 'static,
{
    AuthCall {
        stepper: Stepper::new(move |co| body(PythonAuthHost { co })),
    }
}

fn missing(kind: &str, value: &str) -> PyErr {
    PyValueError::new_err(format!(
        "auth host answered {kind} with an unknown reason: {value}"
    ))
}

fn found_row(row: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    row.ok_or_else(|| PyValueError::new_err("auth host answered a found team without its row"))
}

fn team_read(response: TeamResponse, row: Option<Py<PyAny>>) -> PyResult<TeamRead<PyRow>> {
    match response {
        TeamResponse::Found(facts) => Ok(TeamRead::Found(team(facts, found_row(row)?))),
        TeamResponse::Missing(reason) => match reason.as_str() {
            "absent" => Ok(TeamRead::Absent),
            "unreadable" => Ok(TeamRead::Unreadable),
            other => Err(missing("a team read", other)),
        },
    }
}

fn alias_read(response: TeamResponse, row: Option<Py<PyAny>>) -> PyResult<AliasRead<PyRow>> {
    match response {
        TeamResponse::Found(facts) => Ok(AliasRead::Found(team(facts, found_row(row)?))),
        TeamResponse::Missing(reason) => match reason.as_str() {
            "absent" => Ok(AliasRead::Absent),
            "ambiguous" => Ok(AliasRead::Ambiguous),
            "no_db" => Ok(AliasRead::NoDb),
            other => Err(missing("a team alias read", other)),
        },
    }
}

fn agent_mode(mode: &str) -> PyResult<AgentMode> {
    match mode {
        "autonomous" => Ok(AgentMode::Autonomous),
        "delegated" => Ok(AgentMode::Delegated),
        other => Err(PyValueError::new_err(format!(
            "unknown managed agent mode: {other}"
        ))),
    }
}

#[pymethods]
impl AuthCall {
    #[staticmethod]
    #[pyo3(signature = (key_org_id, team_org_id))]
    fn key_organization_id(
        key_org_id: Option<String>,
        team_org_id: Option<String>,
    ) -> Option<String> {
        key_identity::organization_id(key_org_id, team_org_id)
    }

    #[staticmethod]
    fn read_key_organization(org_id: String) -> AuthCall {
        call(move |host| async move {
            let organization = key_identity::organization(&host, &org_id).await?;
            Ok(AuthOutcome(Ended::KeyOrganization(organization)))
        })
    }

    #[staticmethod]
    fn read_key_membership(user_id: String, team_id: String) -> AuthCall {
        call(move |host| async move {
            let membership =
                key_identity::membership(&host, Some(&user_id), Some(&team_id)).await?;
            Ok(AuthOutcome(Ended::KeyMembership(membership)))
        })
    }

    #[staticmethod]
    fn plan(request: RequestFacts, settings: &AuthSettings) -> Planned {
        match core::plan(&request.request(), &settings.0) {
            Ok(plan) => Planned::Plan(plan.into()),
            Err(premium) => Planned::Denial(premium.public().into()),
        }
    }

    #[staticmethod]
    fn is_public_route(route: &str, settings: &AuthSettings) -> bool {
        core::is_public_route(route, &settings.0)
    }

    #[staticmethod]
    /// `key` is the credential the key path authenticates: the token the plan was made on, a key custom
    /// auth handed back, or one a pass-through endpoint read from its own header.
    fn authenticate_key(
        request: RequestFacts,
        key: Option<String>,
        settings: &AuthSettings,
    ) -> AuthCall {
        let (settings, key) = (settings.0.clone(), key.map(Token::new));
        call(move |host| async move {
            core::authenticate_key(&host, &request.request(), key.as_ref(), &settings)
                .await
                .map(|o| AuthOutcome(Ended::Outcome(o)))
        })
    }

    #[staticmethod]
    fn oauth2_introspection_applies(request: RequestFacts, settings: &AuthSettings) -> bool {
        core::oauth2_introspection_applies(&request.request(), &settings.0)
    }

    #[staticmethod]
    fn authenticate_jwt(request: RequestFacts, settings: &AuthSettings) -> AuthCall {
        let settings = settings.0.clone();
        call(move |host| async move {
            core::authenticate_jwt(&host, &request.request(), &settings)
                .await
                .map(|o| AuthOutcome(Ended::Outcome(o)))
        })
    }

    /// `JWTAuthManager.authorize_jwt`: `provisioning` applies the configured user and team upserts
    /// the way `auth_builder` does; the MCP token flows pass none.
    #[staticmethod]
    #[pyo3(signature = (request, settings, *, provisioning))]
    fn authorize_jwt(
        request: RequestFacts,
        settings: &AuthSettings,
        provisioning: bool,
    ) -> AuthCall {
        let settings = settings.0.clone();
        let provisioning = provisioning.then(|| Provisioning::from(&settings.jwt));
        call(move |host| async move {
            to_outcome(
                core::authorize_jwt(&host, &request.request(), &settings, provisioning)
                    .await
                    .map(Box::new),
                Ended::Authorized,
            )
        })
    }

    #[staticmethod]
    fn resolve_jwt_identity(request: RequestFacts, settings: &AuthSettings) -> AuthCall {
        let settings = settings.0.clone();
        call(move |host| async move {
            to_outcome(
                core::resolve_jwt_identity(&host, &request.request(), &settings).await,
                Ended::Resolved,
            )
        })
    }

    #[staticmethod]
    fn resolve_jwt_mapping(request: RequestFacts, settings: &AuthSettings) -> AuthCall {
        let settings = settings.0.clone();
        call(move |host| async move {
            to_outcome(
                core::resolve_jwt_mapping(&host, &request.request(), &settings).await,
                Ended::Mapped,
            )
        })
    }

    #[staticmethod]
    fn verify_jwt(token: String, now: f64, settings: &AuthSettings) -> AuthCall {
        let (jwt, token) = (settings.0.jwt.clone(), Token::new(token));
        call(move |host| async move {
            to_outcome(
                jwt::verify(&host, &token, &jwt, timestamp(now)).await,
                Ended::Verified,
            )
        })
    }

    #[staticmethod]
    #[pyo3(signature = (token, now, settings, *, audience, required_claims))]
    fn verify_jwt_assertion(
        token: String,
        now: f64,
        settings: &AuthSettings,
        audience: Vec<String>,
        required_claims: Vec<String>,
    ) -> AuthCall {
        let (jwt, token) = (settings.0.jwt.clone(), Token::new(token));
        let expected = Expected {
            audience,
            required_claims,
        };
        call(move |host| async move {
            to_outcome(
                jwt::verify_assertion(&host, &token, &expected, &jwt, timestamp(now)).await,
                Ended::Verified,
            )
        })
    }

    fn resume(&self, py: Python<'_>) -> PyResult<AuthStep> {
        match self
            .stepper
            .resume(|host_call| AuthStep::for_call(py, host_call))?
        {
            Ok(step) => step,
            Err(Ok(outcome)) => Ok(AuthStep::Done {
                outcome: Py::new(py, outcome)?,
            }),
            Err(Err(_)) => Err(PyRuntimeError::new_err("auth call lost its host")),
        }
    }

    /// The host step raised. The core sees a host error: it skips the steps whose failure the proxy
    /// tolerated and otherwise ends the call, and `core.drive` re-raises the exception.
    fn fail(&self) -> PyResult<()> {
        self.stepper.respond("a failure", |host_call| {
            drop(host_call);
            Ok(())
        })
    }

    fn reply_done(&self) -> PyResult<()> {
        self.stepper
            .respond("a completed step", |host_call| match host_call {
                AuthHostCall::EvictKey { reply, .. }
                | AuthHostCall::ProxyBudgetAlert { reply, .. }
                | AuthHostCall::CacheDocument { reply, .. }
                | AuthHostCall::CacheKeyMapping { reply, .. }
                | AuthHostCall::ForgetKeyMapping { reply, .. }
                | AuthHostCall::NormalizeModel { reply, .. }
                | AuthHostCall::PrefetchIdentity { reply, .. }
                | AuthHostCall::PrefetchAuthObjects { reply, .. }
                | AuthHostCall::AddTeamMember { reply, .. } => {
                    reply.send(());
                    Ok(())
                }
                AuthHostCall::TeamMemberBudget { reply, .. }
                | AuthHostCall::KeyBudgets { reply, .. }
                | AuthHostCall::JwtUserModelBudget { reply, .. } => {
                    reply.send(Ok(()));
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// A budget step, or the end user's budget, refused the request with this
    /// `litellm.BudgetExceededError`.
    fn budget_exceeded(&self, error: BudgetFacts) -> PyResult<()> {
        let exceeded = BudgetExceeded::from(error);
        self.stepper
            .respond("an exceeded budget", |host_call| match host_call {
                AuthHostCall::TeamMemberBudget { reply, .. }
                | AuthHostCall::KeyBudgets { reply, .. }
                | AuthHostCall::JwtUserModelBudget { reply, .. } => {
                    reply.send(Err(exceeded));
                    Ok(())
                }
                AuthHostCall::EndUser { reply, .. } => {
                    reply.send(Err(exceeded));
                    Ok(())
                }
                other => Err(other),
            })
    }

    fn reply_bool(&self, found: bool) -> PyResult<()> {
        self.stepper
            .respond("a yes or no", |host_call| match host_call {
                AuthHostCall::CustomValidate { reply, .. }
                | AuthHostCall::KeySkipsBudgetChecks { reply, .. } => {
                    reply.send(found);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// A row the host built: the end user, a key with team values or prepared for the checks, or a
    /// user with its role or teams synced.
    fn row(&self, row: Py<PyAny>) -> PyResult<()> {
        let row = PyRow::new(row);
        self.stepper.respond("a row", |host_call| match host_call {
            AuthHostCall::EndUser { reply, .. } => {
                reply.send(Ok(row));
                Ok(())
            }
            AuthHostCall::WithTeam { reply, .. }
            | AuthHostCall::SetUserRole { reply, .. }
            | AuthHostCall::PatchTeamMembership { reply, .. }
            | AuthHostCall::JwtEndUser { reply, .. } => {
                reply.send(row);
                Ok(())
            }
            other => Err(other),
        })
    }

    /// A row read by id, or nothing when there is none.
    #[pyo3(signature = (row = None))]
    fn found_row(&self, row: Option<Py<PyAny>>) -> PyResult<()> {
        let row = row.map(PyRow::new);
        self.stepper
            .respond("a row or nothing", |host_call| match host_call {
                AuthHostCall::KeyTeam { reply, .. }
                | AuthHostCall::ObjectPermission { reply, .. }
                | AuthHostCall::Project { reply, .. }
                | AuthHostCall::LoadTeamMembership { reply, .. } => {
                    reply.send(row);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// A key and the fields the core decides on, or no key.
    #[pyo3(signature = (facts = None, row = None))]
    fn key(&self, facts: Option<KeyFacts>, row: Option<Py<PyAny>>) -> PyResult<()> {
        let key = match (facts, row) {
            (Some(facts), Some(row)) => Some(to_keyed(facts, row)),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "a key is answered with both its facts and its row",
                ));
            }
        };
        self.stepper
            .respond("a key", |host_call| match (host_call, key) {
                (
                    AuthHostCall::CachedKey { reply, .. }
                    | AuthHostCall::UiKey { reply, .. }
                    | AuthHostCall::DbKey { reply, .. },
                    key,
                ) => {
                    reply.send(key);
                    Ok(())
                }
                (AuthHostCall::WithTempBudget { reply, .. }, Some(key)) => {
                    reply.send(key);
                    Ok(())
                }
                (other, _) => Err(other),
            })
    }

    #[pyo3(signature = (row = None, *, deactivated = false))]
    fn key_owner(&self, row: Option<Py<PyAny>>, deactivated: bool) -> PyResult<()> {
        let owner = row.map(|row| Owner {
            deactivated,
            row: PyRow::new(row),
        });
        self.stepper
            .respond("a key owner", |host_call| match host_call {
                AuthHostCall::KeyOwner { reply, .. } => {
                    reply.send(owner);
                    Ok(())
                }
                other => Err(other),
            })
    }

    #[pyo3(signature = (row = None, *, refreshed_at = None))]
    fn cached_team(&self, row: Option<Py<PyAny>>, refreshed_at: Option<f64>) -> PyResult<()> {
        let team = row.map(|row| Refreshed {
            at: refreshed_at.map(timestamp),
            row: PyRow::new(row),
        });
        self.stepper
            .respond("a cached team", |host_call| match host_call {
                AuthHostCall::CachedTeam { reply, .. } => {
                    reply.send(team);
                    Ok(())
                }
                other => Err(other),
            })
    }

    #[pyo3(signature = (value = None))]
    fn json(&self, value: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        let value: Option<Value> = value
            .filter(|value| !value.is_none())
            .map(|value| from_py(&value))
            .transpose()?;
        self.stepper
            .respond("a JSON document", |host_call| match host_call {
                AuthHostCall::FetchJson { reply, .. }
                | AuthHostCall::FetchUserinfo { reply, .. }
                | AuthHostCall::CachedDocument { reply, .. }
                | AuthHostCall::CachedKeyMapping { reply, .. } => {
                    reply.send(value);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// A `get_team_object` read: the team and its row, or a `facts.TeamMissing`.
    #[pyo3(signature = (read, row = None))]
    fn team(&self, read: TeamResponse, row: Option<Py<PyAny>>) -> PyResult<()> {
        let read = team_read(read, row)?;
        self.stepper.respond("a team", |host_call| match host_call {
            AuthHostCall::Team { reply, .. }
            | AuthHostCall::GrantingTeam { reply, .. }
            | AuthHostCall::BindTeamMember { reply, .. } => {
                reply.send(read);
                Ok(())
            }
            other => Err(other),
        })
    }

    /// A `get_team_object_by_alias` read: the team and its row, or a `facts.AliasMissing`.
    #[pyo3(signature = (read, row = None))]
    fn team_alias(&self, read: TeamResponse, row: Option<Py<PyAny>>) -> PyResult<()> {
        let read = alias_read(read, row)?;
        self.stepper
            .respond("a team alias", |host_call| match host_call {
                AuthHostCall::TeamByAlias { reply, .. } => {
                    reply.send(read);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// `can_team_access_model`, which the host still decides.
    #[pyo3(signature = (*, allowed))]
    fn model_access(&self, allowed: bool) -> PyResult<()> {
        let access = if allowed {
            ModelAccess::Allowed
        } else {
            ModelAccess::Denied
        };
        self.stepper
            .respond("a team model access", |host_call| match host_call {
                AuthHostCall::TeamModelAccess { reply, .. } => {
                    reply.send(access);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// A `get_user_object` read with its row; `None` is its `UserNotFoundError`. A
    /// `resolve_identity` read also names the user's membership of the team it was asked about.
    #[pyo3(signature = (user = None, row = None, *, membership = None))]
    fn user(
        &self,
        user: Option<UserFacts>,
        row: Option<Py<PyAny>>,
        membership: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let read = match (user, row) {
            (Some(user), Some(row)) => UserRead::Found(User {
                user_id: user.user_id,
                user_email: user.user_email,
                user_role: user.user_role,
                teams: user.teams,
                deactivated: user.deactivated,
                row: PyRow::new(row),
            }),
            (None, None) => UserRead::Absent,
            _ => {
                return Err(PyValueError::new_err(
                    "a user is answered with both its facts and its row",
                ));
            }
        };
        let membership = membership.map(PyRow::new);
        self.stepper
            .respond("a user", |host_call| match (host_call, membership) {
                (AuthHostCall::User { reply, .. }, None) => {
                    reply.send(read);
                    Ok(())
                }
                (AuthHostCall::ResolveUserIdentity { reply, .. }, membership) => {
                    reply.send(IdentityRead {
                        user: read,
                        membership,
                    });
                    Ok(())
                }
                (other, _) => Err(other),
            })
    }

    #[pyo3(signature = (org_id = None, row = None))]
    fn org(&self, org_id: Option<String>, row: Option<Py<PyAny>>) -> PyResult<()> {
        let org = match (org_id, row) {
            (Some(organization_id), Some(row)) => Some(Org {
                organization_id,
                row: PyRow::new(row),
            }),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "an org is answered with both its id and its row",
                ));
            }
        };
        self.stepper.respond("an org", |host_call| match host_call {
            AuthHostCall::Org { reply, .. } | AuthHostCall::OrgByAlias { reply, .. } => {
                reply.send(org);
                Ok(())
            }
            other => Err(other),
        })
    }

    /// A key hash, a team id or an end-user id, or nothing.
    #[pyo3(signature = (value = None))]
    fn text(&self, value: Option<String>) -> PyResult<()> {
        self.stepper.respond(
            "a key hash, team id or end-user id",
            |host_call| match host_call {
                AuthHostCall::KeyMappingHash { reply, .. }
                | AuthHostCall::ReusableKeyHash { reply, .. } => {
                    reply.send(value.map(KeyHash::new));
                    Ok(())
                }
                AuthHostCall::DelegatedAgentTeam { reply, .. }
                | AuthHostCall::ValidatedEndUserId { reply, .. } => {
                    reply.send(value);
                    Ok(())
                }
                other => Err(other),
            },
        )
    }

    #[pyo3(signature = (facts = None, row = None, *, user_email = None))]
    fn mapped_key(
        &self,
        facts: Option<KeyFacts>,
        row: Option<Py<PyAny>>,
        user_email: Option<String>,
    ) -> PyResult<()> {
        let mapped = match (facts, row) {
            (Some(facts), Some(row)) => Some(MappedKey {
                key: to_keyed(facts, row),
                user_email,
            }),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "a mapped key is answered with both its facts and its row",
                ));
            }
        };
        self.stepper
            .respond("a mapped key", |host_call| match host_call {
                AuthHostCall::KeyByHash { reply, .. } => {
                    reply.send(mapped);
                    Ok(())
                }
                other => Err(other),
            })
    }

    /// The mapping write: the hash it maps to, `conflict` when a concurrent request won the
    /// unique race, and no hash when the winner's mapping was removed before it could be read.
    #[pyo3(signature = (*, token_hash, conflict))]
    fn key_mapping(&self, token_hash: Option<String>, conflict: bool) -> PyResult<()> {
        let write = match (token_hash, conflict) {
            (Some(hash), false) => KeyMappingWrite::Created(KeyHash::new(hash)),
            (Some(hash), true) => KeyMappingWrite::Conflict(KeyHash::new(hash)),
            (None, true) => KeyMappingWrite::ConflictVanished,
            (None, false) => {
                return Err(PyValueError::new_err("a created key mapping names its key"));
            }
        };
        self.stepper
            .respond("a key mapping write", |host_call| match host_call {
                AuthHostCall::CreateKeyMapping { reply, .. } => {
                    reply.send(write);
                    Ok(())
                }
                other => Err(other),
            })
    }

    #[pyo3(signature = (agent = None))]
    fn managed_agent(&self, agent: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        let agent = agent
            .map(|agent| {
                let facts: ManagedAgentFacts = agent.extract()?;
                agent_mode(&facts.mode).map(|mode| ManagedAgent {
                    mode,
                    agent_id: facts.agent_id,
                    user_id: facts.user_id,
                    row: PyRow::new(agent.unbind()),
                })
            })
            .transpose()?;
        self.stepper
            .respond("a managed agent", |host_call| match host_call {
                AuthHostCall::ManagedAgent { reply, .. } => {
                    reply.send(agent);
                    Ok(())
                }
                other => Err(other),
            })
    }

    #[pyo3(signature = (failure = None))]
    fn agent_failure(&self, failure: Option<AgentFailureFacts>) -> PyResult<()> {
        let failure = failure.map(|failure| AgentIdentityFailure {
            policy_unavailable: failure.code == "policy_unavailable",
            message: failure.message,
        });
        self.stepper.respond(
            "an agent authentication record",
            |host_call| match host_call {
                AuthHostCall::RecordAgentAuthentication { reply, .. } => {
                    reply.send(failure);
                    Ok(())
                }
                other => Err(other),
            },
        )
    }

    #[pyo3(signature = (agent = None))]
    fn registered_agent(&self, agent: Option<RegisteredAgentFacts>) -> PyResult<()> {
        let agent = agent.map(|agent| RegisteredAgent {
            agent_id: agent.agent_id,
            identity_managed: agent.identity_managed,
            has_identity: agent.has_identity,
            has_legacy_identity: agent.has_legacy_identity,
        });
        self.stepper
            .respond("a registered agent", |host_call| match host_call {
                AuthHostCall::RegisteredAgent { reply, .. } => {
                    reply.send(agent);
                    Ok(())
                }
                other => Err(other),
            })
    }
}

#[cfg(test)]
mod tests {
    use litellm_gateway_auth_core::authn::jwt::KeyOrigin;
    use pyo3::{Python, prelude::PyAnyMethods, types::PyString};
    use rstest::rstest;

    use super::{AuthCall, AuthStep, minted_org_id};

    #[rstest]
    #[case::found(true)]
    #[case::absent(false)]
    fn key_affiliation_returns_the_host_row_or_its_absence(#[case] found: bool) {
        Python::initialize();
        Python::attach(|py| {
            let call = AuthCall::read_key_organization("key-org".to_owned());
            assert!(matches!(
                call.resume(py).unwrap(),
                AuthStep::Org { org_id, for_key: true } if org_id == "key-org"
            ));
            let row = PyString::new(py, "the stored organization");
            call.org(
                found.then(|| "key-org".to_owned()),
                found.then(|| row.clone().into_any().unbind()),
            )
            .unwrap();
            let AuthStep::Done { outcome } = call.resume(py).unwrap() else {
                panic!("expected the organization outcome");
            };
            assert_eq!(
                outcome
                    .borrow(py)
                    .key_organization(py)
                    .map(|value| value.bind(py).is(&row)),
                found.then_some(true)
            );
        });
    }

    fn auto_registered(minted: bool) -> KeyOrigin {
        KeyOrigin::AutoRegistered {
            minted,
            org_id: Some("jwt-org".to_owned()),
        }
    }

    #[rstest]
    #[case::created_for_the_jwt(auto_registered(true), Some("jwt-org"))]
    #[case::reused_for_the_jwt(auto_registered(false), None)]
    #[case::mapped_by_an_admin(KeyOrigin::Mapping, None)]
    fn only_a_key_created_for_the_jwt_takes_its_org(
        #[case] origin: KeyOrigin,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(minted_org_id(&origin).as_deref(), expected);
    }
}
