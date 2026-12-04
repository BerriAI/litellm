//! The facts about a model group's deployments that do not change while one request is being
//! routed (design §8.3 steps ① and ④): authorization, reachable protocol and bridge, catalog
//! window and price, and the instance-local load figures.

use std::borrow::Cow;

use litellm_domain::admission::scopes::allowed_models;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::{Price, When};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::managed::placement::catalog_serves;
use litellm_domain::money::UnitPrice;
use litellm_domain::router::health::Admission;
use litellm_domain::router::policy::Endpoint;
use litellm_domain::router::select::CandidateFacts;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::config::{DeploymentRow, Grantee, ModelGroupRow};
use litellm_ports::health::HealthKey;
use litellm_ports::provider::{
    DeploymentView, Protocol, ProviderId, ProviderRegistry, signature_family, upstream_model_of,
};
use rust_decimal::Decimal;
use url::Url;

use super::load::LocalStats;
use super::{DeploymentNeeds, RouteRequest};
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

    /// The enabled deployments of the group that `org` may use.
    pub(super) fn enabled(&self, org: OrgId) -> impl Iterator<Item = &DeploymentRow> {
        self.deployments.iter().filter(move |row| {
            row.model_group_id == self.row.id
                && row.enabled
                && row.owner_org.is_none_or(|owner| owner == org)
        })
    }

    /// The deployment `id` if it belongs to the group.
    pub(super) fn deployment(&self, id: DeploymentId) -> Option<&DeploymentRow> {
        self.deployments
            .iter()
            .find(|row| row.id == id && row.model_group_id == self.row.id)
    }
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

/// Whether `principal` may route to `row` given who owns its credential: a credential owned by a
/// user is used only for that user's own keys.
pub(super) fn credential_owner_allows(
    snapshot: &Snapshot,
    principal: &Principal,
    row: &DeploymentRow,
) -> bool {
    let Some(credential) = row.credential_id else {
        return true;
    };
    let credentials = match row.owner_org {
        None => Some(&snapshot.global.credentials),
        Some(org) => snapshot.orgs.get(&org).map(|config| &config.credentials),
    };
    let Some(found) =
        credentials.and_then(|rows| rows.iter().find(|candidate| candidate.id == credential))
    else {
        return false;
    };
    found
        .owner_user_id
        .is_none_or(|user| principal.user == Some(user))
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
        .filter(|row| {
            row.model_group_id == group.row.id
                && !req.excluded.contains(&row.id)
                && credential_owner_allows(snapshot, req.principal, row)
        })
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
    let model = upstream_model_of(row, captured);
    let entry = snapshot
        .catalog_for(row.owner_org)
        .and_then(|catalog| catalog.entry(&model));
    let (target, family) = match service_url(row) {
        Some(url) => reachable(providers, row, captured, &url, req.protocol),
        None => (None, row.provider.clone()),
    };
    let facts = CandidateFacts {
        deployment: row.id,
        credential: row.credential_id,
        provider_family: family,
        authorized: row.owner_org.is_none_or(|owner| owner == req.principal.org)
            && req
                .controls
                .deployment_id
                .is_none_or(|pinned| pinned == row.id),
        enabled: row.enabled,
        health: Admission::Admit,
        capacity_ok: true,
        protocols_reachable: target.is_some()
            && meets(req.controls.needs, row, providers, target.as_ref())
            && catalog_admits(req.controls.needs, entry)
            && req.resources.allows(row.id),
        tags: row.tags.clone(),
        region: row.region.clone(),
        context_window: entry.and_then(|entry| entry.capabilities.max_input_tokens),
        weight: row.weight,
        in_flight: local.in_flight,
        ewma_latency_ms: local.ewma_latency_ms,
        remaining_rpm: None,
        remaining_tpm: None,
        unit_cost: entry.and_then(unit_cost),
        lar1_type: row.lar1_type.clone(),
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

/// The base URL of a URL endpoint, or the Service URL of a K8s endpoint (pods are chosen later,
/// by the connection layer). `None` when the Service address is not a URL.
fn service_url(row: &DeploymentRow) -> Option<Cow<'_, Url>> {
    match &row.endpoint {
        Endpoint::Url { base_url } => Some(Cow::Borrowed(base_url)),
        Endpoint::K8sService(service) => service
            .service_url()
            .inspect_err(|error| {
                tracing::error!(%error, service_host = %service.service_host, "k8s service address is not a url");
            })
            .ok()
            .map(Cow::Owned),
    }
}

/// The protocol to call the deployment with and the bridge that gets there (`None` when its
/// adapter is not registered or neither serves nor bridges the request's protocol), and the
/// signature family of the deployment.
fn reachable(
    providers: &ProviderRegistry,
    row: &DeploymentRow,
    captured: Option<&str>,
    base_url: &Url,
    protocol: Protocol,
) -> (Option<(Protocol, Option<Bridge>)>, String) {
    let view = DeploymentView {
        row,
        captured_model: captured,
        base_url,
        provider_params: &row.params.provider,
        flags: None,
    };
    let target = providers
        .get(&ProviderId(row.provider.clone()))
        .and_then(|ports| select_target(protocol, ports.provider().capabilities(&view).native));
    (target, signature_family(&view))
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

/// Whether the catalog entry of the deployment's model contradicts the endpoint family of the
/// request (§8.18.2). A request without a family, or a model the catalog does not know, is not
/// refused here.
fn catalog_admits(needs: DeploymentNeeds, entry: Option<&CatalogEntry>) -> bool {
    match (needs.family, entry) {
        (Some(family), Some(entry)) => catalog_serves(
            entry.capabilities.mode.as_deref(),
            &entry.capabilities.supported_endpoints,
            family,
        ),
        _ => true,
    }
}

/// Whether the deployment declares what the request needs of it. Compact is served only over
/// the native protocol: a bridge would not carry the compaction call.
fn meets(
    needs: DeploymentNeeds,
    row: &DeploymentRow,
    providers: &ProviderRegistry,
    target: Option<&(Protocol, Option<Bridge>)>,
) -> bool {
    let compact = !needs.compact
        || (row.params.compact
            && target.is_some_and(|(_, bridge)| bridge.is_none())
            && providers
                .get(&ProviderId(row.provider.clone()))
                .is_some_and(|ports| ports.families.compact.is_some()));
    let realtime = needs.family != Some(EndpointFamily::Realtime)
        || providers
            .get(&ProviderId(row.provider.clone()))
            .is_some_and(|ports| ports.families.realtime.is_some());
    compact
        && realtime
        && (!needs.conversation_store || row.params.conversation_store)
        && (!needs.webrtc || row.params.webrtc_allowed)
}
