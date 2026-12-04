//! The built-in provider passthrough (design §8.18.9, UD-28): `/{provider}/{path}` is served by a
//! deployment of the model group the request names. The base URL and the credential come from
//! the deployment alone, the caller's own never go upstream.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use litellm_domain::admission::models::Resolution;
use litellm_domain::ids::{OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::provider::{exact_path, headers, methods, route_of};
use litellm_domain::passthrough::route::PassthroughRoute;
use litellm_domain::passthrough::usage::{Exchange, Handler, parser};
use litellm_domain::router::policy::Endpoint;
use litellm_ports::config::DeploymentRow;
use rust_decimal::Decimal;
use url::Url;

use super::{
    FlatCost, PassthroughRequest, PassthroughResponse, PassthroughService, PassthroughTarget,
    UsageSpec, invalid,
};
use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::inference::check_wildcard;
use crate::router::{group_deployments, group_row};

/// The deployment that serves a request of `handler` for `org`: among the deployments of the
/// handler's provider that have a URL endpoint, the organization's own private one before a
/// platform one, then the heavier weight, then the lower id.
fn deployment_of(
    rows: &[DeploymentRow],
    org: OrgId,
    handler: Handler,
) -> Option<(&DeploymentRow, &Url)> {
    rows.iter()
        .filter(|row| row.provider == handler.catalog_provider())
        .filter_map(|row| match &row.endpoint {
            Endpoint::Url { base_url } => Some((row, base_url)),
            Endpoint::K8sService(_) => None,
        })
        .min_by_key(|(row, _)| (row.owner_org != Some(org), Reverse(row.weight), row.id))
}

/// The base of the deployment with the part of its path that the caller's path repeats removed:
/// the deployment `https://host/v1` serves `/openai/v1/models` at `https://host/v1/models`.
fn rebased(base: &Url, suffix: &str) -> Url {
    let mut url = base.clone();
    let held = base.path().trim_end_matches('/');
    let repeated = suffix
        .strip_prefix(held)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'));
    if !held.is_empty() && repeated {
        url.set_path("");
    }
    url
}

/// The base of a deployment for a provider that serves one fixed path (`exact`, `/v1/systemone`): the
/// deployment base without a trailing `/v1` (read as the server root) followed by that path, so the
/// request reaches `{base}/v1/systemone` however the base is written.
fn rooted(base: &Url, exact: &str) -> Url {
    let mut url = base.clone();
    let held = base.path().trim_end_matches('/');
    let root = held.strip_suffix("/v1").unwrap_or(held);
    url.set_path(&format!("{root}{exact}"));
    url
}

impl PassthroughService {
    /// The largest request body a provider passthrough reads.
    pub fn provider_body_limit(&self) -> usize {
        self.p.cfg.default_body_limit
    }

    /// Serves a request of a built-in provider route for `principal`. The model group comes from
    /// the request; a request that names no model the handler can read is refused.
    pub async fn call_provider(
        &self,
        principal: &Principal,
        handler: Handler,
        req: PassthroughRequest,
    ) -> Result<PassthroughResponse, AppError> {
        let prefix = route_of(&req.path)
            .filter(|(found, _)| *found == handler)
            .map(|(_, prefix)| prefix)
            .filter(|_| methods(handler).contains(&req.method))
            .ok_or(AppError::NotFound)?;
        if req.body.len() > self.provider_body_limit() {
            return Err(AppError::PayloadTooLarge {
                limit_bytes: self.provider_body_limit(),
            });
        }
        let target = self.provider_target(principal, handler, prefix, &req)?;
        self.call(super::Caller::Keyed(principal), &target, req)
            .await
    }

    fn provider_target(
        &self,
        principal: &Principal,
        handler: Handler,
        prefix: &str,
        req: &PassthroughRequest,
    ) -> Result<PassthroughTarget, AppError> {
        let snapshot = self.p.snapshot.load();
        let model = parser(handler)
            .request_model(&Exchange {
                method: req.method,
                path: &req.path,
                query: req.query.as_deref(),
                request_headers: &req.headers,
                request_body: &req.body,
                request_truncated: false,
                status: 0,
            })
            .ok_or_else(|| invalid("the request does not name a model"))?;
        let resolved = match resolve_requested_model(&snapshot, principal, &model) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        let row = group_row(&snapshot, principal, resolved.group).ok_or(AppError::ModelNotFound)?;
        let settings = row
            .settings
            .as_ref()
            .ok_or(AppError::ModelUnavailable { group: row.id })?;
        check_wildcard(&snapshot, principal, row, settings, &resolved)?;
        let deployments = group_deployments(&snapshot, principal, row.id);
        let (deployment, base) =
            deployment_of(&deployments, principal.org, handler).ok_or(AppError::ModelNotFound)?;
        let Some(credential) = deployment.credential_id else {
            tracing::error!(
                event = "passthrough_provider_deployment_without_credential",
                deployment = %deployment.id
            );
            return Err(AppError::ModelUnavailable { group: row.id });
        };
        let suffix = req.path.strip_prefix(prefix).unwrap_or_default();
        Ok(PassthroughTarget {
            id: PassthroughEndpointId::new(deployment.id.ulid()),
            org: deployment.owner_org,
            route: match exact_path(handler) {
                Some(exact) => PassthroughRoute::configured(
                    &format!("{prefix}{exact}"),
                    methods(handler),
                    false,
                ),
                None => PassthroughRoute::configured(prefix, methods(handler), true),
            }
            .map_err(|_| AppError::Internal("the provider route is not valid"))?,
            base: match exact_path(handler) {
                Some(exact) => rooted(base, exact),
                None => rebased(base, suffix),
            },
            credential: Some(credential),
            auth: super::EndpointAuth::Required,
            cost: FlatCost {
                per_request: Decimal::ZERO,
                max_per_request: None,
            },
            usage: UsageSpec::Provider(handler),
            body_limit: self.provider_body_limit(),
            allow_streaming: true,
            allowed_headers: BTreeSet::new(),
            provider_headers: headers(handler),
            deployment: Some(deployment.id),
            group: Some(row.id),
            response_id_fields: Vec::new(),
        })
    }
}
