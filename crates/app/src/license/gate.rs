//! The feature gate (§8.17.5): management writes are classified and refused or audited, and
//! runtime use of an unlicensed feature is counted, skipped or blocked.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::license::feature::{FeatureId, UnlicensedBehavior};
use litellm_domain::license::gate::{
    Entitlement, GatedConfig, WriteClass, classify_write, entitled, write_allowed,
};
use litellm_ports::clock::IdGen;
use litellm_ports::license::{
    FeatureAlert, FeatureAlertKind, GatedWrite, GatedWriteVerdict, LicenseRepo,
};
use litellm_ports::tenancy::Actor;
use moka::sync::Cache;

use super::{LicenseError, LicenseHandle};
use crate::admin::tenancy::audit_entry;

const ALERT_DEDUP_TTL: Duration = Duration::from_secs(3600);
const ALERT_DEDUP_CAPACITY: u64 = 10_000;

/// What a runtime use of a feature may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeDecision {
    Allowed,
    Skip,
    Block,
}

/// The runtime side of the gate, which request-path components take instead of a `Gate` with its
/// repository and id generator types.
pub trait RuntimeGate: Send + Sync {
    fn runtime(&self, f: FeatureId, scope_key: &str) -> RuntimeDecision;
}

impl<R, G> RuntimeGate for Gate<R, G>
where
    R: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    fn runtime(&self, f: FeatureId, scope_key: &str) -> RuntimeDecision {
        Gate::runtime(self, f, scope_key)
    }
}

/// The object a gated write touches, for the audit record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedObject {
    pub kind: &'static str,
    pub id: String,
    pub org: Option<OrgId>,
}

/// A configuration that uses a feature the license does not grant (§8.17.15 `gated-configs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedConfigEntry {
    pub feature: FeatureId,
    pub owner_org: Option<OrgId>,
    pub object_kind: &'static str,
    pub object_id: String,
    pub summary: String,
}

/// Lists the configurations of one owner (or of all, for `None`) that use gated features.
pub trait GatedConfigSource: Send + Sync {
    fn gated_configs(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<GatedConfigEntry>, LicenseError>> + Send;
}

/// Process-wide `blocked_total` and `skipped_total` per feature.
#[derive(Debug)]
pub struct GateCounters {
    blocked: Vec<AtomicU64>,
    skipped: Vec<AtomicU64>,
}

impl Default for GateCounters {
    fn default() -> GateCounters {
        let zeros = || (0..FeatureId::COUNT).map(|_| AtomicU64::new(0)).collect();
        GateCounters {
            blocked: zeros(),
            skipped: zeros(),
        }
    }
}

impl GateCounters {
    fn slot(counters: &[AtomicU64], f: FeatureId) -> Option<&AtomicU64> {
        counters.get(f as usize)
    }

    fn count(counters: &[AtomicU64], f: FeatureId) -> u64 {
        Self::slot(counters, f).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    fn by_feature(counters: &[AtomicU64]) -> BTreeMap<&'static str, u64> {
        FeatureId::ALL
            .into_iter()
            .map(|f| (f.id(), Self::count(counters, f)))
            .filter(|(_, n)| *n > 0)
            .collect()
    }

    pub fn blocked_total(&self, f: FeatureId) -> u64 {
        Self::count(&self.blocked, f)
    }

    pub fn skipped_total(&self, f: FeatureId) -> u64 {
        Self::count(&self.skipped, f)
    }

    /// Features with a non-zero count.
    pub fn blocked_by_feature(&self) -> BTreeMap<&'static str, u64> {
        Self::by_feature(&self.blocked)
    }

    pub fn skipped_by_feature(&self) -> BTreeMap<&'static str, u64> {
        Self::by_feature(&self.skipped)
    }

    fn add(counters: &[AtomicU64], f: FeatureId) {
        if let Some(c) = Self::slot(counters, f) {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct Inner<R, G> {
    handle: LicenseHandle,
    repo: R,
    ids: G,
    counters: Arc<GateCounters>,
    alerted: Vec<Cache<String, ()>>,
}

pub struct Gate<R, G> {
    inner: Arc<Inner<R, G>>,
}

impl<R, G> Clone for Gate<R, G> {
    fn clone(&self) -> Self {
        Gate {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<R, G> Gate<R, G>
where
    R: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    pub fn new(handle: LicenseHandle, repo: R, ids: G, counters: Arc<GateCounters>) -> Self {
        let alerted = (0..FeatureId::COUNT)
            .map(|_| {
                Cache::builder()
                    .time_to_live(ALERT_DEDUP_TTL)
                    .max_capacity(ALERT_DEDUP_CAPACITY)
                    .build()
            })
            .collect();
        Gate {
            inner: Arc::new(Inner {
                handle,
                repo,
                ids,
                counters,
                alerted,
            }),
        }
    }

    /// Whether the license does not grant `f` at this moment.
    pub fn is_unlicensed(&self, f: FeatureId) -> bool {
        entitled(&self.inner.handle.load(), f) != Entitlement::Entitled
    }

    /// Classifies a management write to feature `f`'s configuration. Without the entitlement a
    /// `Create` or `Expand` is refused (and audited); narrowing writes pass and are audited.
    pub async fn check_write(
        &self,
        actor: &Actor,
        f: FeatureId,
        before: Option<&GatedConfig>,
        after: Option<&GatedConfig>,
        object: &GatedObject,
    ) -> Result<WriteClass, LicenseError> {
        let entitlement = entitled(&self.inner.handle.load(), f);
        let class = classify_write(f, before, after);
        if write_allowed(entitlement, class) {
            if entitlement != Entitlement::Entitled && narrows(class) {
                self.audit(actor, GatedWriteVerdict::Narrowed, f, class, object)
                    .await?;
            }
            return Ok(class);
        }
        if let Err(error) = self
            .audit(actor, GatedWriteVerdict::Denied, f, class, object)
            .await
        {
            tracing::error!(%error, feature = f.id(), "failed to audit a denied gated write");
        }
        Err(LicenseError::LicenseRequired { feature: f })
    }

    /// The runtime decision for feature `f` used under `scope_key`. An unlicensed `block_request`
    /// or `skip_with_alert` feature is counted and alerted at most once per hour and scope;
    /// `deny_new_config` features keep running their existing configuration.
    pub fn runtime(&self, f: FeatureId, scope_key: &str) -> RuntimeDecision {
        let evaluation = self.inner.handle.load();
        let Entitlement::Unlicensed { behavior } = entitled(&evaluation, f) else {
            return RuntimeDecision::Allowed;
        };
        let (decision, kind, counters) = match behavior {
            UnlicensedBehavior::DenyNewConfig => return RuntimeDecision::Allowed,
            UnlicensedBehavior::BlockRequest => (
                RuntimeDecision::Block,
                FeatureAlertKind::Blocked,
                &self.inner.counters.blocked,
            ),
            UnlicensedBehavior::SkipWithAlert => (
                RuntimeDecision::Skip,
                FeatureAlertKind::Skipped,
                &self.inner.counters.skipped,
            ),
        };
        GateCounters::add(counters, f);
        if let Some(seen) = self.inner.alerted.get(f as usize)
            && !seen.contains_key(scope_key)
        {
            self.alert_once(seen, kind, f, scope_key, evaluation.t_eval);
        }
        decision
    }

    async fn audit(
        &self,
        actor: &Actor,
        verdict: GatedWriteVerdict,
        f: FeatureId,
        class: WriteClass,
        object: &GatedObject,
    ) -> Result<(), LicenseError> {
        let audit = audit_entry(actor, EventId::new(self.inner.ids.ulid()));
        let write = GatedWrite {
            verdict,
            feature: f,
            class,
            object_kind: object.kind,
            object_id: object.id.clone(),
            org: object.org,
        };
        self.inner.repo.record_gated_write(&audit, &write).await?;
        Ok(())
    }

    /// Writes the alert unless this scope already raised one this hour. A failed write is not
    /// retried before the entry expires, so a failing database is not hit once per request.
    fn alert_once(
        &self,
        seen: &Cache<String, ()>,
        kind: FeatureAlertKind,
        f: FeatureId,
        scope_key: &str,
        t_eval: Timestamp,
    ) {
        if !seen.entry(scope_key.to_owned()).or_insert(()).is_fresh() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(feature = f.id(), "no runtime to write a license alert");
            seen.invalidate(scope_key);
            return;
        };
        let alert = FeatureAlert {
            kind,
            feature: f,
            scope_key: scope_key.to_owned(),
            dedup_key: format!(
                "{}:{}:{scope_key}:{}",
                kind.alert_type(),
                f.id(),
                t_eval.strftime("%Y-%m-%dT%H")
            ),
        };
        let inner = Arc::clone(&self.inner);
        runtime.spawn(async move {
            if let Err(error) = inner.repo.record_feature_alert(&alert).await {
                tracing::warn!(%error, feature = alert.feature.id(), "failed to write a license alert");
            }
        });
    }
}

fn narrows(class: WriteClass) -> bool {
    matches!(
        class,
        WriteClass::Narrow | WriteClass::Disable | WriteClass::Delete
    )
}

impl<T: GatedConfigSource> GatedConfigSource for Arc<T> {
    fn gated_configs(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<GatedConfigEntry>, LicenseError>> + Send {
        T::gated_configs(self, org)
    }
}

impl<A: GatedConfigSource, B: GatedConfigSource> GatedConfigSource for (A, B) {
    async fn gated_configs(
        &self,
        org: Option<OrgId>,
    ) -> Result<Vec<GatedConfigEntry>, LicenseError> {
        let mut entries = self.0.gated_configs(org).await?;
        entries.extend(self.1.gated_configs(org).await?);
        Ok(entries)
    }
}
