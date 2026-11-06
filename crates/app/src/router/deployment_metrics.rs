//! Per-deployment gauges read at scrape time (design §8.9, plan Task 33): the breaker state and
//! capacity of every enabled deployment in the published snapshot, the state read from the
//! shared health store on each scrape so that it is the state now and not the last write.
//!
//! An organization's private deployments carry `org_private` in every label unless the
//! organization is whitelisted, and all of them together are one series holding the worst state.

use std::collections::BTreeSet;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_domain::router::health::HealthState;
use litellm_ports::config::{DeploymentRow, ModelGroupRow};
use litellm_ports::health::{HealthKey, HealthStore};
use litellm_ports::telemetry::{GaugeSample, ScrapeSource};

use crate::config::{Snapshot, SnapshotHandle};

pub(super) const ORG_PRIVATE: &str = "org_private";
const UNKNOWN: &str = "unknown";

struct Labels {
    deployment: String,
    model_group: String,
    provider: String,
}

impl Labels {
    fn folded() -> Labels {
        Labels {
            deployment: ORG_PRIVATE.to_owned(),
            model_group: ORG_PRIVATE.to_owned(),
            provider: ORG_PRIVATE.to_owned(),
        }
    }

    fn pairs(&self) -> Vec<(&'static str, String)> {
        vec![
            ("deployment", self.deployment.clone()),
            ("model_group", self.model_group.clone()),
            ("provider", self.provider.clone()),
        ]
    }
}

/// An enabled deployment. `labels` is `None` for one that folds into the `org_private` series.
struct Member {
    key: HealthKey,
    labels: Option<Labels>,
    rpm: Option<u64>,
    tpm: Option<u64>,
}

fn members_of<'a>(
    deployments: &'a [DeploymentRow],
    groups: &'a [ModelGroupRow],
    whitelist: &'a BTreeSet<OrgId>,
) -> impl Iterator<Item = Member> + 'a {
    deployments
        .iter()
        .filter(|deployment| deployment.enabled)
        .map(move |deployment| {
            let listed = deployment
                .owner_org
                .is_none_or(|org| whitelist.contains(&org));
            let labels = listed.then(|| Labels {
                deployment: deployment.id.to_string(),
                model_group: groups
                    .iter()
                    .find(|group| group.id == deployment.model_group_id)
                    .map_or_else(|| UNKNOWN.to_owned(), |group| group.name.clone()),
                provider: deployment.provider.clone(),
            });
            Member {
                key: HealthKey {
                    deployment: deployment.id,
                    captured: None,
                    org: None,
                },
                labels,
                rpm: deployment.rpm,
                tpm: deployment.tpm,
            }
        })
}

fn members(snapshot: &Snapshot, whitelist: &BTreeSet<OrgId>) -> Vec<Member> {
    let global = members_of(
        &snapshot.global.deployments,
        &snapshot.global.model_groups,
        whitelist,
    );
    let orgs = snapshot
        .orgs
        .values()
        .flat_map(|org| members_of(&org.deployments, &org.model_groups, whitelist));
    global.chain(orgs).collect()
}

/// The deployment-level breaker state of every enabled deployment, read in one store call.
struct DeploymentHealth {
    health: Arc<dyn HealthStore>,
    snapshot: SnapshotHandle,
    org_whitelist: BTreeSet<OrgId>,
}

impl DeploymentHealth {
    async fn read(&self) -> Vec<(Member, HealthState)> {
        let members = members(&self.snapshot.load(), &self.org_whitelist);
        if members.is_empty() {
            return Vec::new();
        }
        let keys: Vec<HealthKey> = members.iter().map(|member| member.key.clone()).collect();
        match self.health.snapshot(&keys).await {
            Ok(states) if states.len() == members.len() => {
                members.into_iter().zip(states).collect()
            }
            Ok(states) => {
                tracing::warn!(
                    asked = members.len(),
                    answered = states.len(),
                    "deployment_health_scrape_mismatch"
                );
                Vec::new()
            }
            Err(error) => {
                tracing::warn!(%error, "deployment_health_scrape_failed");
                Vec::new()
            }
        }
    }
}

/// One sample per named deployment and one for the folded series, which takes the largest value.
fn series(
    read: &[(Member, HealthState)],
    name: &'static str,
    value: impl Fn(&Member, HealthState) -> Option<f64>,
) -> Vec<GaugeSample> {
    let named = read.iter().filter_map(|(member, state)| {
        let labels = member.labels.as_ref()?;
        Some(GaugeSample {
            name,
            labels: labels.pairs(),
            value: value(member, *state)?,
        })
    });
    let folded = read
        .iter()
        .filter(|(member, _)| member.labels.is_none())
        .filter_map(|(member, state)| value(member, *state))
        .reduce(f64::max)
        .map(|value| GaugeSample {
            name,
            labels: Labels::folded().pairs(),
            value,
        });
    named.chain(folded).collect()
}

/// `litellm_deployment_state`: 0 healthy, 1 probing (partial outage), 2 cooling down (complete
/// outage), the values of the gauge of the same name in the Python gateway (OD-10).
pub struct DeploymentStateSource {
    view: DeploymentHealth,
}

impl DeploymentStateSource {
    pub fn new(
        health: Arc<dyn HealthStore>,
        snapshot: SnapshotHandle,
        org_whitelist: BTreeSet<OrgId>,
    ) -> DeploymentStateSource {
        DeploymentStateSource {
            view: DeploymentHealth {
                health,
                snapshot,
                org_whitelist,
            },
        }
    }
}

fn state_value(state: HealthState) -> f64 {
    match state {
        HealthState::Healthy => 0.0,
        HealthState::Probing => 1.0,
        HealthState::CoolingDown { .. } => 2.0,
    }
}

impl ScrapeSource for DeploymentStateSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let read = self.view.read().await;
            series(&read, "litellm_deployment_state", |_, state| {
                Some(state_value(state))
            })
        })
    }
}

/// `litellm_deployment_tpm_limit` and `litellm_deployment_rpm_limit` (only where the capacity is
/// known, and not for the folded organization series, which has no meaningful sum) and
/// `litellm_deployment_cooled_down`.
pub struct DeploymentCapacitySource {
    view: DeploymentHealth,
}

impl DeploymentCapacitySource {
    pub fn new(
        health: Arc<dyn HealthStore>,
        snapshot: SnapshotHandle,
        org_whitelist: BTreeSet<OrgId>,
    ) -> DeploymentCapacitySource {
        DeploymentCapacitySource {
            view: DeploymentHealth {
                health,
                snapshot,
                org_whitelist,
            },
        }
    }
}

fn limit(member: &Member, limit: Option<u64>) -> Option<f64> {
    member.labels.as_ref().and(limit).map(|limit| limit as f64)
}

impl ScrapeSource for DeploymentCapacitySource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let read = self.view.read().await;
            let tpm = series(&read, "litellm_deployment_tpm_limit", |member, _| {
                limit(member, member.tpm)
            });
            let rpm = series(&read, "litellm_deployment_rpm_limit", |member, _| {
                limit(member, member.rpm)
            });
            let cooled = series(&read, "litellm_deployment_cooled_down", |_, state| {
                Some(f64::from(matches!(state, HealthState::CoolingDown { .. })))
            });
            [tpm, rpm, cooled].concat()
        })
    }
}
