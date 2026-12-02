use litellm_config::{RbacRole, RolePermissions, ScopeMapping};

use super::{RoutePolicy, Target};
use crate::{
    Error, JwtDenial, RbacDenial, Rows,
    authn::jwt::{Claims, JwtSettings, managed_issuer_is_trusted},
    identity::{
        Caller, CallerKind,
        jwt::{AgentMode, UserInfo, claims},
    },
    routes::RouteAllowlist,
};

/// A model list, which names each model it allows exactly.
#[derive(Clone, Copy, Debug)]
struct ModelAllowlist<'a>(&'a [String]);

impl<'a> ModelAllowlist<'a> {
    fn permits(self, model: &str) -> bool {
        self.0.iter().any(|allowed| allowed == model)
    }

    fn entries(self) -> &'a [String] {
        self.0
    }
}

impl JwtSettings {
    /// The first `role_permissions` entry for the role decides.
    fn permissions_of(&self, role: RbacRole) -> Option<&RolePermissions> {
        self.role_permissions
            .iter()
            .find(|permissions| permissions.role == role)
    }

    /// `get_role_based_models`
    fn role_models(&self, role: RbacRole) -> Option<ModelAllowlist<'_>> {
        self.permissions_of(role)?
            .models
            .as_deref()
            .map(ModelAllowlist)
    }

    /// `get_role_based_routes`
    fn role_routes(&self, role: RbacRole) -> Option<RouteAllowlist<'_>> {
        let routes = self.permissions_of(role)?.routes.as_deref()?;
        Some(self.route_groups.allowlist(routes))
    }

    /// `allowed_routes_check` for `PROXY_ADMIN`
    fn admin_routes(&self) -> RouteAllowlist<'_> {
        self.route_groups
            .allowlist(&self.config.admin_allowed_routes)
    }

    /// `litellm_jwtauth.team_allowed_routes`
    pub(crate) fn team_routes(&self) -> RouteAllowlist<'_> {
        self.route_groups
            .allowlist(&self.config.team_allowed_routes)
    }

    /// The gate `auth_builder` puts on `check_scope_based_access`: `enforce_scope_based_access` and
    /// a non-empty `scope_mappings`.
    fn enforced_scope_mappings(&self) -> Option<&[ScopeMapping]> {
        self.config
            .scope_mappings
            .as_deref()
            .filter(|mappings| self.config.enforce_scope_based_access && !mappings.is_empty())
    }
}

/// `JWTAuthManager.can_rbac_role_call_route`
fn can_role_call_route(
    role: RbacRole,
    route: &str,
    settings: &JwtSettings,
) -> Result<(), RbacDenial> {
    let Some(allowed) = settings.role_routes(role) else {
        return Ok(());
    };
    if allowed.permits(route) {
        return Ok(());
    }
    Err(RbacDenial::RoleRoute {
        role,
        route: route.to_owned(),
        allowed: allowed.entries().into(),
    })
}

/// `JWTAuthManager.can_rbac_role_call_model`
fn can_role_call_model(
    role: RbacRole,
    model: Option<&str>,
    settings: &JwtSettings,
) -> Result<(), RbacDenial> {
    let (Some(allowed), Some(model)) = (settings.role_models(role), model) else {
        return Ok(());
    };
    if allowed.permits(model) {
        return Ok(());
    }
    Err(RbacDenial::RoleModel {
        role,
        model: model.to_owned(),
        allowed: allowed.entries().into(),
    })
}

/// `JWTAuthManager.check_scope_based_access` over [`JwtSettings::enforced_scope_mappings`]: the
/// models of every mapping whose scope the token has.
pub fn check_scope_based_access(
    mappings: &[ScopeMapping],
    scopes: &[String],
    model: Option<&str>,
) -> Result<(), RbacDenial> {
    let Some(model) = model.filter(|model| !model.is_empty()) else {
        return Ok(());
    };
    let allowed: Vec<String> = mappings
        .iter()
        .filter(|mapping| scopes.contains(&mapping.scope))
        .flat_map(|mapping| {
            mapping
                .models
                .as_deref()
                .unwrap_or_default()
                .iter()
                .cloned()
        })
        .collect();
    if ModelAllowlist(&allowed).permits(model) {
        return Ok(());
    }
    Err(RbacDenial::ScopeModel {
        model: model.to_owned(),
        allowed,
    })
}

/// `JWTAuthManager.check_rbac_role`: with `enforce_rbac`, the role's models, then its routes.
pub fn check_rbac_role(
    role: Option<RbacRole>,
    model: Option<&str>,
    route: &str,
    settings: &JwtSettings,
) -> Result<(), RbacDenial> {
    if !settings.config.enforce_rbac {
        return Ok(());
    }
    let role = role.ok_or(RbacDenial::UnmatchedRole)?;
    can_role_call_model(role, model, settings)?;
    can_role_call_route(role, route, settings)
}

/// The role's models and the scope mappings on the model the host resolved the request to, for a
/// request whose name [`RoutePolicy::credential`] left to the host as `Model::ResolvedLater`. A
/// token that maps to no role was refused there.
pub fn check_resolved_model(
    claims: &Claims,
    model: &str,
    settings: &JwtSettings,
) -> Result<(), Error> {
    if settings.config.enforce_rbac
        && let Some(role) = claims::rbac_role(claims, settings)?
    {
        can_role_call_model(role, Some(model), settings)?;
    }
    if let Some(mappings) = settings.enforced_scope_mappings() {
        check_scope_based_access(mappings, &claims::scopes(claims)?, Some(model))?;
    }
    Ok(())
}

/// The route half of `JWTAuthManager.check_admin_access`, for a token that has the admin scope.
pub fn check_admin_route(route: &str, settings: &JwtSettings) -> Result<(), RbacDenial> {
    let allowed = settings.admin_routes();
    if allowed.permits(route) {
        return Ok(());
    }
    Err(RbacDenial::AdminRoute {
        route: route.to_owned(),
        allowed: allowed.actual_routes(),
    })
}

impl RoutePolicy<'_> {
    /// What the credential alone may call: a managed agent's issuer and routes, then the RBAC
    /// role's models and routes, the scope mappings and a proxy admin's routes.
    pub(crate) fn credential<R: Rows>(
        &self,
        caller: &Caller<R>,
        target: &Target<'_>,
    ) -> Result<(), Error> {
        if caller.agent.is_some() {
            if !managed_issuer_is_trusted(&caller.issuer, self.jwt) {
                return Err(JwtDenial::ManagedIssuerUntrusted.into());
            }
            if !self
                .jwt
                .route_groups
                .managed_agent_route_allowed(target.route, target.method)
            {
                return Err(JwtDenial::ManagedRouteNotAllowed.into());
            }
        }
        if caller.kind == CallerKind::ManagedAgent(AgentMode::Autonomous) {
            return Ok(());
        }
        let mappings = self.jwt.enforced_scope_mappings();
        let model = match self.jwt.config.enforce_rbac || mappings.is_some() {
            true => target.model.checked_on_credential()?,
            false => None,
        };
        check_rbac_role(caller.rbac_role, model, target.route, self.jwt)?;
        if let Some(mappings) = mappings {
            check_scope_based_access(mappings, &caller.scopes, model)?;
        }
        if caller.kind == CallerKind::ProxyAdmin {
            check_admin_route(target.route, self.jwt)?;
        }
        Ok(())
    }

    /// `user_allowed_email_domain` for any caller that claims an email.
    pub(crate) fn claimed_email(&self, info: &UserInfo) -> Result<(), JwtDenial> {
        if info.valid_user_email != Some(false) {
            return Ok(());
        }
        Err(JwtDenial::EmailDomainNotAllowed {
            user_email: info.user_email.clone(),
            allowed_domain: self.jwt.config.user_allowed_email_domain.clone(),
        })
    }

    /// The email domain rule where `auth_builder` runs it, which never applies to a proxy admin or
    /// a managed agent.
    pub(crate) fn email_domain<R: Rows>(
        &self,
        caller: &Caller<R>,
        info: &UserInfo,
    ) -> Result<(), JwtDenial> {
        match caller.kind {
            CallerKind::Jwt => self.claimed_email(info),
            CallerKind::ProxyAdmin | CallerKind::ManagedAgent(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use litellm_config::{JwtAuthSettings, RolePermissions, ScopeMapping};
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        Model, authn::key::KeySettings, routes::passthrough::ForwardedRoutes,
        test_support::route_groups, testing::Labels,
    };

    fn defaults() -> JwtSettings {
        JwtSettings {
            route_groups: route_groups(),
            ..JwtSettings::default()
        }
    }

    fn strings(items: &[&str]) -> Box<[String]> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn scope_mappings() -> Box<[ScopeMapping]> {
        Box::new([
            ScopeMapping {
                scope: "read".to_owned(),
                models: Some(strings(&["gpt-a"])),
                routes: None,
            },
            ScopeMapping {
                scope: "write".to_owned(),
                models: Some(strings(&["gpt-b"])),
                routes: None,
            },
        ])
    }

    fn settings() -> JwtSettings {
        JwtSettings {
            config: JwtAuthSettings {
                enforce_rbac: true,
                ..JwtAuthSettings::default()
            },
            role_permissions: Box::new([
                RolePermissions {
                    role: RbacRole::Team,
                    models: Some(strings(&["gpt-a"])),
                    routes: Some(strings(&["openai_routes", "/custom/*"])),
                },
                RolePermissions {
                    role: RbacRole::Team,
                    models: None,
                    routes: None,
                },
                RolePermissions {
                    role: RbacRole::InternalUser,
                    models: None,
                    routes: None,
                },
            ]),
            ..defaults()
        }
    }

    #[rstest]
    #[case::allowed(RbacRole::Team, Some("gpt-a"), "/chat/completions", Ok(()))]
    #[case::group_template(RbacRole::Team, Some("gpt-a"), "/openai/deployments/my-model/chat/completions", Ok(()))]
    #[case::wildcard(RbacRole::Team, None, "/custom/x/y", Ok(()))]
    #[case::unlisted_role_is_unrestricted(RbacRole::ProxyAdmin, Some("anything"), "/key/generate", Ok(()))]
    #[case::role_without_lists(RbacRole::InternalUser, Some("anything"), "/key/generate", Ok(()))]
    #[case::empty_model_is_still_a_model(
        RbacRole::Team,
        Some(""),
        "/chat/completions",
        Err(RbacDenial::RoleModel { role: RbacRole::Team, model: String::new(), allowed: strings(&["gpt-a"]) })
    )]
    #[case::model_checked_before_route(
        RbacRole::Team,
        Some("gpt-x"),
        "/key/generate",
        Err(RbacDenial::RoleModel { role: RbacRole::Team, model: "gpt-x".to_owned(), allowed: strings(&["gpt-a"]) })
    )]
    #[case::route(
        RbacRole::Team,
        None,
        "/key/generate",
        Err(RbacDenial::RoleRoute {
            role: RbacRole::Team,
            route: "/key/generate".to_owned(),
            allowed: strings(&["openai_routes", "/custom/*"]),
        })
    )]
    fn rbac_role_checks_models_then_routes(
        #[case] role: RbacRole,
        #[case] model: Option<&str>,
        #[case] route: &str,
        #[case] expected: Result<(), RbacDenial>,
    ) {
        assert_eq!(
            check_rbac_role(Some(role), model, route, &settings()),
            expected
        );
    }

    #[test]
    fn rbac_requires_a_role_when_enforced() {
        assert_eq!(
            check_rbac_role(None, None, "/chat/completions", &settings()),
            Err(RbacDenial::UnmatchedRole)
        );
    }

    #[test]
    fn rbac_off_allows_anything() {
        let settings = JwtSettings {
            config: JwtAuthSettings::default(),
            ..settings()
        };
        assert_eq!(
            check_rbac_role(None, Some("gpt-x"), "/key/generate", &settings),
            Ok(())
        );
    }

    #[rstest]
    #[case::no_model(&[], None, Ok(()))]
    #[case::empty_model(&[], Some(""), Ok(()))]
    #[case::scope_grants(&["write"], Some("gpt-b"), Ok(()))]
    #[case::other_scope(
        &["read", "other"],
        Some("gpt-b"),
        Err(RbacDenial::ScopeModel { model: "gpt-b".to_owned(), allowed: vec!["gpt-a".to_owned()] })
    )]
    fn scope_based_access(
        #[case] scopes: &[&str],
        #[case] model: Option<&str>,
        #[case] expected: Result<(), RbacDenial>,
    ) {
        let scopes: Vec<String> = scopes.iter().map(|scope| (*scope).to_owned()).collect();
        assert_eq!(
            check_scope_based_access(&scope_mappings(), &scopes, model),
            expected
        );
    }

    fn resolved_model_settings(
        enforce_rbac: bool,
        enforce_scope_based_access: bool,
    ) -> JwtSettings {
        JwtSettings {
            config: JwtAuthSettings {
                enforce_rbac,
                enforce_scope_based_access,
                scope_mappings: Some(scope_mappings()),
                team_id_jwt_field: Some("team".into()),
                ..JwtAuthSettings::default()
            },
            ..settings()
        }
    }

    #[rstest]
    #[case::role_and_scope_allow(true, true, json!({"team": "t", "scope": "read"}), "gpt-a", Ok(()))]
    #[case::role_denies(
        true,
        false,
        json!({"team": "t"}),
        "gpt-b",
        Err(RbacDenial::RoleModel { role: RbacRole::Team, model: "gpt-b".to_owned(), allowed: strings(&["gpt-a"]) }.into())
    )]
    #[case::role_not_enforced(false, false, json!({"team": "t"}), "gpt-b", Ok(()))]
    #[case::no_role_is_left_to_the_first_check(true, false, json!({}), "gpt-b", Ok(()))]
    #[case::scope_denies(
        false,
        true,
        json!({"scope": "read"}),
        "gpt-b",
        Err(RbacDenial::ScopeModel { model: "gpt-b".to_owned(), allowed: vec!["gpt-a".to_owned()] }.into())
    )]
    #[case::scope_not_enforced(false, false, json!({"scope": "read"}), "gpt-b", Ok(()))]
    #[case::role_allows_scope_denies(
        true,
        true,
        json!({"team": "t", "scope": "write"}),
        "gpt-a",
        Err(RbacDenial::ScopeModel { model: "gpt-a".to_owned(), allowed: vec!["gpt-b".to_owned()] }.into())
    )]
    fn resolved_model_is_checked_against_role_and_scope_models(
        #[case] enforce_rbac: bool,
        #[case] enforce_scope_based_access: bool,
        #[case] token: Value,
        #[case] model: &str,
        #[case] expected: Result<(), Error>,
    ) {
        let Value::Object(token) = token else {
            panic!("claims are an object")
        };
        assert_eq!(
            check_resolved_model(
                &Claims(token),
                model,
                &resolved_model_settings(enforce_rbac, enforce_scope_based_access)
            ),
            expected
        );
    }

    #[rstest]
    #[case::named_role_denies(
        true,
        Some(RbacRole::Team),
        Model::Named(Some("gpt-b")),
        Err(RbacDenial::RoleModel { role: RbacRole::Team, model: "gpt-b".to_owned(), allowed: strings(&["gpt-a"]) }.into())
    )]
    #[case::resolved_later_role_is_left_to_the_host(true, Some(RbacRole::Team), Model::ResolvedLater("gpt-b"), Ok(()))]
    #[case::named_scope_denies(
        false,
        None,
        Model::Named(Some("gpt-b")),
        Err(RbacDenial::ScopeModel { model: "gpt-b".to_owned(), allowed: vec!["gpt-a".to_owned()] }.into())
    )]
    #[case::resolved_later_scope_is_left_to_the_host(false, None, Model::ResolvedLater("gpt-b"), Ok(()))]
    #[case::resolved_later_still_needs_a_role(
        true,
        None,
        Model::ResolvedLater("gpt-a"),
        Err(RbacDenial::UnmatchedRole.into())
    )]
    fn a_model_the_host_resolves_later_skips_only_the_role_and_scope_models(
        #[case] enforce_rbac: bool,
        #[case] rbac_role: Option<RbacRole>,
        #[case] model: Model<'_>,
        #[case] expected: Result<(), Error>,
    ) {
        let (key, jwt) = (
            KeySettings::default(),
            resolved_model_settings(enforce_rbac, !enforce_rbac),
        );
        let caller = Caller::<Labels> {
            kind: CallerKind::Jwt,
            rbac_role,
            scopes: vec!["read".to_owned()],
            agent: None,
            agent_id: None,
            issuer: serde_json::Value::Null,
        };
        let target = Target {
            route: "/chat/completions",
            method: None,
            model,
            forwarded_routes: ForwardedRoutes::default(),
            auth_enforced_pass_through: false,
        };

        assert_eq!(
            RoutePolicy::new(&key, &jwt).credential(&caller, &target),
            expected
        );
    }

    #[rstest]
    #[case::enforced(true, Some(scope_mappings()), true)]
    #[case::not_enforced(false, Some(scope_mappings()), false)]
    #[case::no_mappings(true, None, false)]
    #[case::empty_mappings(true, Some(Box::default()), false)]
    fn scope_mappings_are_enforced_only_when_on_and_present(
        #[case] enforce_scope_based_access: bool,
        #[case] scope_mappings: Option<Box<[ScopeMapping]>>,
        #[case] enforced: bool,
    ) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                enforce_scope_based_access,
                scope_mappings,
                ..JwtAuthSettings::default()
            },
            ..defaults()
        };
        assert_eq!(settings.enforced_scope_mappings().is_some(), enforced);
    }

    #[rstest]
    #[case::enforced_rbac(
        JwtAuthSettings { enforce_rbac: true, ..JwtAuthSettings::default() },
        Err(Error::NeedsPython)
    )]
    #[case::enforced_scope_mappings(
        JwtAuthSettings {
            enforce_scope_based_access: true,
            scope_mappings: Some(scope_mappings()),
            ..JwtAuthSettings::default()
        },
        Err(Error::NeedsPython)
    )]
    #[case::neither(JwtAuthSettings::default(), Ok(()))]
    fn a_model_the_host_has_not_read_declines_only_under_a_check_that_reads_it(
        #[case] config: JwtAuthSettings,
        #[case] expected: Result<(), Error>,
    ) {
        let (key, jwt) = (
            KeySettings::default(),
            JwtSettings {
                config,
                ..settings()
            },
        );
        let caller = Caller::<Labels> {
            kind: CallerKind::Jwt,
            rbac_role: Some(RbacRole::InternalUser),
            scopes: vec!["read".to_owned()],
            agent: None,
            agent_id: None,
            issuer: serde_json::Value::Null,
        };
        let target = Target {
            route: "/chat/completions",
            method: None,
            model: Model::Unread,
            forwarded_routes: ForwardedRoutes::default(),
            auth_enforced_pass_through: false,
        };

        assert_eq!(
            RoutePolicy::new(&key, &jwt).credential(&caller, &target),
            expected
        );
    }

    #[rstest]
    #[case::management("/key/generate", true)]
    #[case::spend("/spend/logs", true)]
    #[case::not_openai("/chat/completions", false)]
    fn default_admin_routes(#[case] route: &str, #[case] expected: bool) {
        assert_eq!(defaults().admin_routes().permits(route), expected);
    }

    #[rstest]
    #[case::openai("/chat/completions", true)]
    #[case::mcp("/mcp/tools/list", true)]
    #[case::exact("/v1/messages", true)]
    #[case::not_management("/key/generate", false)]
    fn default_team_routes(#[case] route: &str, #[case] expected: bool) {
        assert_eq!(defaults().team_routes().permits(route), expected);
    }

    #[rstest]
    #[case::listed(false, "/chat/completions", true)]
    #[case::pass_through_exempt(true, "/my-pass-through", true)]
    #[case::unlisted(false, "/my-pass-through", false)]
    fn team_route(
        #[case] auth_enforced_pass_through: bool,
        #[case] route: &str,
        #[case] expected: bool,
    ) {
        let (key, jwt) = (KeySettings::default(), defaults());
        let target = Target {
            route,
            method: None,
            model: Model::Named(None),
            forwarded_routes: ForwardedRoutes::default(),
            auth_enforced_pass_through,
        };
        assert_eq!(
            RoutePolicy::new(&key, &jwt)
                .team_eligibility(&target)
                .route_allowed(),
            expected
        );
    }

    #[test]
    fn admin_route_denial_lists_expanded_routes() {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                admin_allowed_routes: strings(&["/a", "/b/*"]),
                ..JwtAuthSettings::default()
            },
            ..defaults()
        };
        assert_eq!(check_admin_route("/b/c", &settings), Ok(()));
        assert_eq!(
            check_admin_route("/c", &settings).map_err(|denial| denial.public()),
            Err(crate::PublicDenial::Plain {
                message: "Admin not allowed to access this route. Route=/c, Allowed Routes=[\"/a\",\"/b/*\"]".to_owned()
            })
        );
    }

    #[test]
    fn admin_route_denial_expands_groups() {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                admin_allowed_routes: strings(&["master_key_only_routes"]),
                ..JwtAuthSettings::default()
            },
            ..defaults()
        };
        assert_eq!(
            check_admin_route("/c", &settings),
            Err(RbacDenial::AdminRoute {
                route: "/c".to_owned(),
                allowed: vec![
                    "/global/spend/reset".to_owned(),
                    "/memory-usage-in-mem-cache".to_owned(),
                    "/memory-usage-in-mem-cache-items".to_owned(),
                ],
            })
        );
    }

    /// The RFC 8693 exchange authorizes the IdP JWT against `POST /token`, so the default team
    /// allowlist must cover it or a multi-team claim never binds a team there.
    #[rstest]
    #[case::default_allowlist(None, true)]
    #[case::empty_allowlist(Some(vec![]), false)]
    fn team_role_reaches_the_token_endpoint_only_under_the_default_allowlist(
        #[case] team_allowed_routes: Option<Vec<String>>,
        #[case] allowed: bool,
    ) {
        let config = JwtAuthSettings::default();
        let settings = JwtSettings {
            config: JwtAuthSettings {
                team_allowed_routes: team_allowed_routes
                    .map_or_else(|| config.team_allowed_routes.clone(), Vec::into_boxed_slice),
                ..config
            },
            ..defaults()
        };

        assert_eq!(settings.team_routes().permits("/token"), allowed);
    }
}
