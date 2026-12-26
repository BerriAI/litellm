use std::collections::HashSet;

use http::Method;

use super::TeamEligibility;
use crate::{
    KeyDenial, Model,
    authn::{
        jwt::{JwtRequest, JwtSettings},
        key::KeySettings,
    },
    routes::passthrough::{ForwardedRoutes, PassthroughRequest},
};

/// What a request asks to call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target<'a> {
    pub(crate) route: &'a str,
    pub(crate) method: Option<&'a Method>,
    pub(crate) model: Model<'a>,
    pub(crate) forwarded_routes: ForwardedRoutes<'a>,
    /// `RouteChecks.is_auth_enforced_pass_through_route(route, method)`
    pub(crate) auth_enforced_pass_through: bool,
    /// `RouteChecks.open_pass_through_routes(route, request)`
    pub(crate) open_pass_through_routes: ForwardedRoutes<'a>,
}

impl<'a> From<&JwtRequest<'a>> for Target<'a> {
    fn from(request: &JwtRequest<'a>) -> Self {
        Self {
            route: request.route,
            method: request.method,
            model: request.model,
            forwarded_routes: request.forwarded_routes,
            auth_enforced_pass_through: request.auth_enforced_pass_through,
            open_pass_through_routes: request.open_pass_through_routes,
        }
    }
}

/// The route rules: `master_key_only_routes`, the admin, team and role allowlists, the scope
/// mappings and the managed-agent routes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoutePolicy<'a> {
    pub(super) master_key_only_routes: &'a HashSet<String>,
    pub(super) jwt: &'a JwtSettings,
}

impl<'a> RoutePolicy<'a> {
    pub(crate) fn new(key: &'a KeySettings, jwt: &'a JwtSettings) -> Self {
        Self {
            master_key_only_routes: &key.master_key_only_routes,
            jwt,
        }
    }

    /// `master_key_only_routes`, which only the master key may call.
    pub(crate) fn key_credential(
        &self,
        presented_master_key: bool,
        route: &str,
    ) -> Result<(), KeyDenial> {
        if presented_master_key || !self.master_key_only_routes.contains(route) {
            return Ok(());
        }
        Err(KeyDenial::MasterKeyOnlyRoute {
            route: route.to_owned(),
        })
    }

    /// What a team has to allow for this target, which identity's team selection reads.
    pub(crate) fn team_eligibility(&self, target: &Target<'a>) -> TeamEligibility<'a> {
        TeamEligibility {
            route_allowed: target.auth_enforced_pass_through
                || self.jwt.team_routes().lists_for_team(target.route),
            passthrough: PassthroughRequest {
                route: target.route,
                auth_enforced: target.auth_enforced_pass_through,
                forwarded_routes: target.forwarded_routes,
                jwt_team_allowed_routes: Some(self.jwt.team_routes()),
            },
            open_pass_through_routes: target.open_pass_through_routes,
        }
    }

    /// Whether the caller may be added to the selected team for this target. Only a route the
    /// team routes list for picking a team and do not grant, a fine-tuning job read by the
    /// provider's id, is left out, so every other request still gets its member limits.
    pub(crate) fn team_grants_route(&self, target: &Target<'_>) -> bool {
        let routes = self.jwt.team_routes();
        target.auth_enforced_pass_through
            || !routes.lists_for_team(target.route)
            || routes.permits(target.route)
    }
}
