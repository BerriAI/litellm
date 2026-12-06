//! The registry of configured endpoints (design §8.18.9): validation of what is written, and the
//! reload that turns the stored rows into the route table.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::ids::{OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::headers::ProviderHeaderDecl;
use litellm_domain::passthrough::route::{PassthroughRoute, RouteError};
use litellm_domain::passthrough::usage::{JsonPathError, JsonUsageSpec};
use litellm_ports::clock::IdGen;
use litellm_ports::passthrough::{
    EndpointAuth, EndpointDraft, EndpointRow, PassthroughRepo, PassthroughStoreError,
};
use rust_decimal::Decimal;
use url::{Host, Url};

use super::routes::RouteTable;
use super::{FlatCost, PassthroughTarget, UsageSpec};

const DENIED_HOSTS: [&str; 3] = ["metadata.google.internal", "metadata", "instance-data"];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error(transparent)]
    Route(#[from] RouteError),
    #[error("the target is not acceptable: {0}")]
    Target(&'static str),
    #[error(
        "an endpoint without authentication is a gateway-wide endpoint of a platform admin that injects no credential and costs nothing"
    )]
    AuthNone,
    #[error("an organization's endpoint requires authentication")]
    OrgEndpointNeedsAuth,
    #[error("the credential does not exist or belongs to another owner")]
    CredentialNotOwned,
    #[error("the cost settings are not acceptable: {0}")]
    Cost(&'static str),
    /// An endpoint with a usage parser settles on what the response says, so it is always capped
    /// at a positive `max_cost_per_request`: a reported cost (ruling 78) or a priced parse never
    /// settles above it, and an unpriced or unknown model settles at it, never at 0 (ruling 106).
    #[error("an endpoint with a usage parser needs a max_cost_per_request above 0")]
    UsageParserUncapped,
    #[error("a header name is not valid")]
    HeaderName,
    #[error("the usage parser is not acceptable: {0}")]
    UsageParser(#[from] JsonPathError),
    #[error("the path is already used by another endpoint of the owner")]
    PathTaken,
    #[error("the endpoint changed since it was read")]
    Conflict,
    #[error("no such endpoint")]
    NotFound,
    #[error("only a platform admin acts on the gateway-wide endpoints")]
    PlatformAdminOnly,
    #[error("the registry is unavailable: {0}")]
    Store(String),
}

impl From<PassthroughStoreError> for ConfigError {
    fn from(error: PassthroughStoreError) -> ConfigError {
        match error {
            PassthroughStoreError::PathTaken => ConfigError::PathTaken,
            PassthroughStoreError::Conflict => ConfigError::Conflict,
            PassthroughStoreError::NotFound => ConfigError::NotFound,
            PassthroughStoreError::Db(detail) | PassthroughStoreError::Corrupt(detail) => {
                tracing::error!(event = "passthrough_registry_failed", %detail);
                ConfigError::Store("storage failed".to_owned())
            }
        }
    }
}

fn check_target(target: &str) -> Result<Url, ConfigError> {
    let url = Url::parse(target).map_err(|_| ConfigError::Target("not an absolute url"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(ConfigError::Target("scheme"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ConfigError::Target("userinfo"));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(ConfigError::Target("query or fragment"));
    }
    let verdict = match url.host() {
        Some(Host::Domain(name))
            if DENIED_HOSTS.contains(&name.trim_end_matches('.').to_ascii_lowercase().as_str()) =>
        {
            Err("host")
        }
        Some(_) => Ok(()),
        None => Err("host"),
    };
    verdict.map(|()| url).map_err(ConfigError::Target)
}

fn check_headers(names: &[String]) -> Result<BTreeSet<String>, ConfigError> {
    names
        .iter()
        .map(|name| {
            let lower = name.to_ascii_lowercase();
            let valid = !lower.is_empty()
                && lower
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b));
            valid.then_some(lower).ok_or(ConfigError::HeaderName)
        })
        .collect()
}

/// What an endpoint written as `draft` must satisfy, whoever writes it.
pub fn validate(draft: &EndpointDraft) -> Result<Url, ConfigError> {
    PassthroughRoute::configured(&draft.path, &draft.methods, draft.include_subpath)?;
    let url = check_target(&draft.target)?;
    check_headers(&draft.allowed_headers)?;
    if let Some(spec) = &draft.usage_parser {
        JsonUsageSpec::from_value(spec)?;
        if !draft
            .max_cost_per_request
            .is_some_and(|max| max > Decimal::ZERO)
        {
            return Err(ConfigError::UsageParserUncapped);
        }
    }
    if draft.cost_per_request.is_sign_negative() && !draft.cost_per_request.is_zero() {
        return Err(ConfigError::Cost("negative cost_per_request"));
    }
    if draft
        .max_cost_per_request
        .is_some_and(|max| max < draft.cost_per_request)
    {
        return Err(ConfigError::Cost(
            "max_cost_per_request below cost_per_request",
        ));
    }
    match (draft.auth, draft.org) {
        (EndpointAuth::None, Some(_)) => return Err(ConfigError::OrgEndpointNeedsAuth),
        (EndpointAuth::None, None)
            if draft.credential.is_some()
                || draft.cost_per_request != Decimal::ZERO
                || draft
                    .max_cost_per_request
                    .is_some_and(|m| m != Decimal::ZERO) =>
        {
            return Err(ConfigError::AuthNone);
        }
        _ => {}
    }
    Ok(url)
}

impl PassthroughTarget {
    /// The target of a stored endpoint. `default_body_limit` applies to an endpoint without its
    /// own.
    pub fn from_row(
        row: &EndpointRow,
        default_body_limit: usize,
    ) -> Result<PassthroughTarget, ConfigError> {
        let d = &row.draft;
        let base = validate(d)?;
        let limit = match d.body_limit_bytes {
            Some(bytes) => usize::try_from(bytes)
                .map_err(|_| ConfigError::Cost("body_limit_bytes out of range"))?,
            None => default_body_limit,
        };
        Ok(PassthroughTarget {
            id: row.id,
            org: d.org,
            route: PassthroughRoute::configured(&d.path, &d.methods, d.include_subpath)?,
            base,
            credential: d.credential,
            auth: d.auth,
            cost: FlatCost {
                per_request: d.cost_per_request,
                max_per_request: d.max_cost_per_request,
            },
            usage: match &d.usage_parser {
                Some(spec) => UsageSpec::Jsonpath(Arc::new(JsonUsageSpec::from_value(spec)?)),
                None => UsageSpec::None,
            },
            body_limit: limit,
            allow_streaming: d.allow_streaming,
            allowed_headers: check_headers(&d.allowed_headers)?,
            provider_headers: ProviderHeaderDecl::default(),
            deployment: None,
            group: None,
            response_id_fields: Vec::new(),
            cloud: None,
            priced_model: None,
        })
    }
}

/// The gateway-wide endpoints (`None`) belong to platform admins; an organization's are written by
/// whoever the admin API authorized for that organization.
fn check_scope(by_platform_admin: bool, scope: Option<OrgId>) -> Result<(), ConfigError> {
    if scope.is_none() && !by_platform_admin {
        return Err(ConfigError::PlatformAdminOnly);
    }
    Ok(())
}

/// Writes of the registry and the reload of the route table from it.
pub struct PassthroughConfigService {
    repo: Arc<dyn PassthroughRepo>,
    table: Arc<RouteTable>,
    ids: Arc<dyn IdGen>,
    default_body_limit: usize,
}

impl PassthroughConfigService {
    pub fn new(
        repo: Arc<dyn PassthroughRepo>,
        table: Arc<RouteTable>,
        ids: Arc<dyn IdGen>,
        default_body_limit: usize,
    ) -> PassthroughConfigService {
        PassthroughConfigService {
            repo,
            table,
            ids,
            default_body_limit,
        }
    }

    /// The endpoints of the owner scope `scope` (`None`: the gateway-wide ones).
    pub async fn list(
        &self,
        by_platform_admin: bool,
        scope: Option<OrgId>,
    ) -> Result<Vec<EndpointRow>, ConfigError> {
        check_scope(by_platform_admin, scope)?;
        let rows = self.repo.live().await?;
        Ok(rows
            .into_iter()
            .filter(|row| row.draft.org == scope)
            .collect())
    }

    /// Creates an endpoint (`existing` `None`) or replaces one at its version. An endpoint without
    /// authentication is written by a platform admin only.
    pub async fn upsert(
        &self,
        by_platform_admin: bool,
        existing: Option<(PassthroughEndpointId, u64)>,
        draft: EndpointDraft,
    ) -> Result<EndpointRow, ConfigError> {
        validate(&draft)?;
        check_scope(by_platform_admin, draft.org)?;
        if draft.auth == EndpointAuth::None && !by_platform_admin {
            return Err(ConfigError::AuthNone);
        }
        if let Some(credential) = draft.credential {
            match self.repo.credential_owner(credential).await? {
                Some(owner) if owner == draft.org => {}
                _ => return Err(ConfigError::CredentialNotOwned),
            }
        }
        let (id, version) = match existing {
            Some((id, version)) => (id, Some(version)),
            None => (PassthroughEndpointId::new(self.ids.ulid()), None),
        };
        let row = self.repo.write(id, version, &draft).await?;
        self.reload().await?;
        Ok(row)
    }

    /// Deletes the endpoint `id` of the owner scope `scope`; an endpoint of another owner and a
    /// missing one are both `NotFound`.
    pub async fn delete(
        &self,
        by_platform_admin: bool,
        scope: Option<OrgId>,
        id: PassthroughEndpointId,
        version: u64,
    ) -> Result<(), ConfigError> {
        check_scope(by_platform_admin, scope)?;
        self.repo.delete(id, scope, version).await?;
        self.reload().await
    }

    /// Rebuilds the route table from the stored endpoints. A row that no longer validates is
    /// logged and left out: its route is not served.
    pub async fn reload(&self) -> Result<(), ConfigError> {
        let rows = self.repo.live().await?;
        let targets: Vec<Arc<PassthroughTarget>> = rows
            .iter()
            .filter_map(|row| match PassthroughTarget::from_row(row, self.default_body_limit) {
                Ok(target) => Some(Arc::new(target)),
                // A row stored before ruling 106 required the cap: not served until it is capped.
                Err(error @ ConfigError::UsageParserUncapped) => {
                    tracing::warn!(event = "passthrough_endpoint_uncapped", endpoint = %row.id, %error);
                    None
                }
                Err(error) => {
                    tracing::error!(event = "passthrough_endpoint_invalid", endpoint = %row.id, %error);
                    None
                }
            })
            .collect();
        tracing::debug!(
            event = "passthrough_routes_loaded",
            stored = rows.len(),
            served = targets.len()
        );
        for warning in self.table.replace(targets) {
            tracing::warn!(event = "passthrough_route_ignored", ?warning);
        }
        Ok(())
    }
}
