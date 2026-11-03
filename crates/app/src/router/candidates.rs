//! The facts about a model group's deployments that do not change while one request is being
//! routed (design §8.3 steps ① and ④): authorization, reachable protocol and bridge, catalog
//! window and price, and the instance-local load figures.

use std::borrow::Cow;

use litellm_domain::admission::scopes::allowed_models;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::{Price, When};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::money::UnitPrice;
use litellm_domain::router::health::Admission;
use litellm_domain::router::policy::{CAPTURE_PLACEHOLDER, Endpoint, K8sEndpoint, K8sScheme};
use litellm_domain::router::select::CandidateFacts;
use litellm_ports::config::{DeploymentRow, Grantee, ModelGroupRow};
use litellm_ports::health::HealthKey;
use litellm_ports::provider::{DeploymentView, Protocol, ProviderId, ProviderRegistry};
use rust_decimal::Decimal;
use url::Url;

use super::RouteRequest;
use crate::auth::Principal;
use crate::bridge::{Bridge, select_target};
use crate::config::Snapshot;

/// A model group as one organization sees it, with the deployments of the scope it lives in.
pub(super) struct GroupView<'a> {
    pub(super) row: &'a ModelGroupRow,
    deployments: &'a [DeploymentRow],
}

impl GroupView<'_> {
    /// How many deployments of the group are enabled.
    pub(super) fn enabled_deployments(&self) -> usize {
        self.deployments
            .iter()
            .filter(|row| row.model_group_id == self.row.id && row.enabled)
            .count()
    }
}

/// The local load figures of one deployment.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct LocalStats {
    pub(super) in_flight: u64,
    pub(super) ewma_latency_ms: Option<u64>,
}

/// One deployment of the group with everything selection needs except its current health.
pub(super) struct Candidate<'a> {
    pub(super) facts: CandidateFacts,
    pub(super) row: &'a DeploymentRow,
    pub(super) key: HealthKey,
    pub(super) target: Option<(Protocol, Option<Bridge>)>,
}

/// The group `id` among the gateway-wide groups and `org`'s private ones. A private group of
/// another organization does not exist for `org`.
pub(super) fn find_group(
    snapshot: &Snapshot,
    org: OrgId,
    id: ModelGroupId,
) -> Option<GroupView<'_>> {
    let global = snapshot
        .global
        .model_groups
        .iter()
        .find(|group| group.id == id)
        .map(|row| GroupView {
            row,
            deployments: &snapshot.global.deployments,
        });
    global.or_else(|| {
        let config = snapshot.orgs.get(&org)?;
        let row = config.model_groups.iter().find(|group| group.id == id)?;
        Some(GroupView {
            row,
            deployments: &config.deployments,
        })
    })
}

/// Whether `principal` may use `group` (§6.3): its own organization's private groups, or a global
/// group granted to its organization, team or project, and in both cases a group that every
/// `allowed_models` layer of its chain admits.
pub(super) fn authorized(
    snapshot: &Snapshot,
    principal: &Principal,
    group: &ModelGroupRow,
) -> bool {
    let visible = match group.owner_org {
        Some(owner) => owner == principal.org,
        None => granted(snapshot, principal, group.id),
    };
    visible && allowed_models(&principal.facts).is_none_or(|allowed| allowed.contains(&group.id))
}

fn granted(snapshot: &Snapshot, principal: &Principal, group: ModelGroupId) -> bool {
    snapshot.orgs.get(&principal.org).is_some_and(|config| {
        config.grants.iter().any(|grant| {
            grant.model_group_id == group
                && match grant.grantee {
                    Grantee::Org(org) => org == principal.org,
                    Grantee::Team(team) => team == principal.team,
                    Grantee::Project(project) => Some(project) == principal.project,
                }
        })
    })
}

/// The deployments of the group that this request may still try, in snapshot order.
pub(super) fn build<'a>(
    snapshot: &Snapshot,
    req: &RouteRequest<'_>,
    group: &GroupView<'a>,
    providers: &ProviderRegistry,
    local: impl Fn(DeploymentId) -> LocalStats,
) -> Vec<Candidate<'a>> {
    group
        .deployments
        .iter()
        .filter(|row| row.model_group_id == group.row.id && !req.excluded.contains(&row.id))
        .map(|row| candidate(snapshot, req, row, providers, local(row.id)))
        .collect()
}

fn candidate<'a>(
    snapshot: &Snapshot,
    req: &RouteRequest<'_>,
    row: &'a DeploymentRow,
    providers: &ProviderRegistry,
    local: LocalStats,
) -> Candidate<'a> {
    let captured = req.group.captured.as_deref();
    let model = upstream_model(row, captured);
    let entry = snapshot
        .catalog
        .as_deref()
        .and_then(|catalog| catalog.entry(&model));
    let target =
        service_url(row).and_then(|url| reachable(providers, row, captured, &url, req.protocol));
    let facts = CandidateFacts {
        deployment: row.id,
        credential: row.credential_id,
        provider_family: row.provider.clone(),
        authorized: row.owner_org.is_none_or(|owner| owner == req.principal.org)
            && req
                .controls
                .deployment_id
                .is_none_or(|pinned| pinned == row.id),
        enabled: row.enabled,
        health: Admission::Admit,
        capacity_ok: true,
        protocols_reachable: target.is_some(),
        tags: row.tags.clone(),
        region: row.region.clone(),
        context_window: entry.and_then(|entry| entry.capabilities.max_input_tokens),
        weight: row.weight,
        in_flight: local.in_flight,
        ewma_latency_ms: local.ewma_latency_ms,
        remaining_rpm: None,
        remaining_tpm: None,
        unit_cost: entry.and_then(unit_cost),
    };
    Candidate {
        facts,
        row,
        key: HealthKey {
            deployment: row.id,
            captured: req.group.captured.clone(),
            org: Some(req.principal.org),
        },
        target,
    }
}

/// The model the deployment calls: the template of a wildcard group with the captured name put in.
fn upstream_model(row: &DeploymentRow, captured: Option<&str>) -> String {
    captured.map_or_else(
        || row.upstream_model.clone(),
        |model| row.upstream_model.replace(CAPTURE_PLACEHOLDER, model),
    )
}

/// The base URL of a URL endpoint, or the Service URL of a K8s endpoint (pods are chosen later,
/// by the connection layer). `None` when the Service address is not a URL.
fn service_url(row: &DeploymentRow) -> Option<Cow<'_, Url>> {
    match &row.endpoint {
        Endpoint::Url { base_url } => Some(Cow::Borrowed(base_url)),
        Endpoint::K8sService(service) => k8s_url(service).map(Cow::Owned),
    }
}

fn k8s_url(service: &K8sEndpoint) -> Option<Url> {
    let scheme = match service.scheme {
        K8sScheme::Http => "http",
        K8sScheme::Https => "https",
    };
    let raw = format!(
        "{scheme}://{}:{}{}",
        service.service_host, service.port, service.path_prefix
    );
    Url::parse(&raw)
        .inspect_err(|error| {
            tracing::error!(%error, service_host = %service.service_host, "k8s service address is not a url");
        })
        .ok()
}

/// The protocol to call the deployment with and the bridge that gets there, `None` when its
/// adapter is not registered or neither serves nor bridges the request's protocol.
fn reachable(
    providers: &ProviderRegistry,
    row: &DeploymentRow,
    captured: Option<&str>,
    base_url: &Url,
    protocol: Protocol,
) -> Option<(Protocol, Option<Bridge>)> {
    let ports = providers.get(&ProviderId(row.provider.clone()))?;
    let view = DeploymentView {
        row,
        captured_model: captured,
        base_url,
        provider_params: &row.params.provider,
    };
    select_target(protocol, ports.provider().capabilities(&view).native)
}

/// Input plus output price of one token, for the `lowest_cost` strategy.
fn unit_cost(entry: &CatalogEntry) -> Option<Decimal> {
    let rate = |meter: Meter| {
        entry
            .lowered
            .prices
            .get(&Price::online(meter, When::default()))
            .map(|price: UnitPrice| price.per_unit())
    };
    let input = rate(Meter::Input(InputUnit::Token(TokenKind::Text)));
    let output = rate(Meter::Output(OutputUnit::Token(TokenKind::Text)));
    match (input, output) {
        (None, None) => None,
        (input, output) => input
            .unwrap_or_default()
            .checked_add(output.unwrap_or_default()),
    }
}
