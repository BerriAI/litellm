//! `litellm_deployment_state` and the capacity gauges (plan Task 33, D1, OD-10): read from the
//! real Redis breaker at scrape time, labelled by deployment, group and provider only, with an
//! organization's private deployments folded into one series.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::router::deployment_metrics::{DeploymentCapacitySource, DeploymentStateSource};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::cooldown::{FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::health::{
    CooldownOpened, FailureSample, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
    ProbeResult,
};
use litellm_ports::telemetry::{GaugeSample, ScrapeSource, ServiceMetrics};

use crate::app::router::fixture::{FlakyStore, Fx, World};

const PROBE_TTL: Duration = Duration::from_secs(30);

fn key(deployment: DeploymentId) -> HealthKey {
    HealthKey {
        deployment,
        captured: None,
        org: None,
    }
}

pub(super) async fn cool(store: &dyn HealthStore, deployment: DeploymentId, cooldown_ms: u64) {
    let report = HealthReport {
        key: key(deployment),
        delta: MinuteStats {
            requests: 1,
            failures: 1,
        },
        tokens: 0,
        failures: vec![FailureSample {
            status: 429,
            class: FailureClass::RateLimited,
            single: false,
            lone: false,
            allowed_fails: None,
            cooldown_ms,
        }],
        probe: None,
    };
    store.report(&[report]).await.unwrap();
}

fn named<'a>(samples: &'a [GaugeSample], name: &str) -> Vec<&'a GaugeSample> {
    samples
        .iter()
        .filter(|sample| sample.name == name)
        .collect()
}

fn label<'a>(sample: &'a GaugeSample, name: &str) -> &'a str {
    sample
        .labels
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, value)| value.as_str())
        .unwrap_or_else(|| panic!("no label {name} in {sample:?}"))
}

fn value_of(samples: &[GaugeSample], name: &str, deployment: DeploymentId) -> Option<f64> {
    let id = deployment.to_string();
    named(samples, name)
        .into_iter()
        .find(|sample| label(sample, "deployment") == id)
        .map(|sample| sample.value)
}

pub(super) struct Rig {
    pub(super) fx: Fx,
    pub(super) source: DeploymentStateSource,
    pub(super) capacity: DeploymentCapacitySource,
}

pub(super) async fn start(world: World, case: &str, whitelist: BTreeSet<OrgId>) -> Rig {
    let snapshot = world.publish().await;
    let fx = world.start(case).await;
    let store: Arc<dyn HealthStore> = fx.store.clone();
    Rig {
        source: DeploymentStateSource::new(Arc::clone(&store), snapshot.clone(), whitelist.clone()),
        capacity: DeploymentCapacitySource::new(store, snapshot, whitelist),
        fx,
    }
}

pub(super) fn group(world: &mut World, name: &str) -> ModelGroupId {
    world.group(name, Default::default())
}

#[tokio::test]
async fn gauge_follows_the_redis_breaker_not_a_cached_write() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let d = world.deployment(g, "openai");
    let t = start(world, "dep_state_follows", BTreeSet::new()).await;
    let state = |samples: Vec<GaugeSample>| value_of(&samples, "litellm_deployment_state", d);

    assert_eq!(state(t.source.collect().await), Some(0.0));

    cool(t.fx.store.as_ref(), d, 400).await;
    assert_eq!(state(t.source.collect().await), Some(2.0));

    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(t.fx.store.try_probe(&key(d), PROBE_TTL).await.unwrap());
    assert_eq!(
        t.fx.store.snapshot(&[key(d)]).await.unwrap()[0],
        HealthState::Probing
    );
    assert_eq!(state(t.source.collect().await), Some(1.0));

    let succeeded = HealthReport {
        key: key(d),
        delta: MinuteStats {
            requests: 0,
            failures: 0,
        },
        tokens: 0,
        failures: Vec::new(),
        probe: Some(ProbeResult::Succeeded),
    };
    t.fx.store.report(&[succeeded]).await.unwrap();
    assert_eq!(state(t.source.collect().await), Some(0.0));
}

#[tokio::test]
async fn the_registry_exposes_the_state_gauge_on_every_scrape() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let d = world.deployment(g, "openai");
    let t = start(world, "dep_state_scrape", BTreeSet::new()).await;
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.register_source("deployment_state", Arc::new(t.source));
    let line = format!(
        r#"litellm_deployment_state{{deployment="{d}",model_group="chat",provider="openai"}}"#
    );

    let before = registry.scrape().await;
    assert!(before.contains(&format!("{line} 0\n")), "{before}");
    cool(t.fx.store.as_ref(), d, 60_000).await;
    let after = registry.scrape().await;
    assert!(after.contains(&format!("{line} 2\n")), "{after}");
}

#[tokio::test]
async fn org_private_deployments_fold_into_one_series() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let public = world.deployment(g, "openai");
    let secret = world.private_group(None, "secret-alias");
    let a = world.deployment(secret, "tenant-provider-a");
    let b = world.deployment(secret, "tenant-provider-b");
    let org = world.org;
    let t = start(world, "dep_state_fold", BTreeSet::new()).await;
    cool(t.fx.store.as_ref(), a, 60_000).await;

    let samples = t.source.collect().await;
    let series = named(&samples, "litellm_deployment_state");
    assert_eq!(series.len(), 2, "{series:?}");
    assert_eq!(
        value_of(&samples, "litellm_deployment_state", public),
        Some(0.0)
    );
    let folded = series
        .iter()
        .find(|sample| label(sample, "deployment") == "org_private")
        .expect("the folded series");
    assert_eq!(label(folded, "model_group"), "org_private");
    assert_eq!(label(folded, "provider"), "org_private");
    assert_eq!(folded.value, 2.0, "the worst state of the folded ones");
    let text = format!("{series:?}");
    for private in [
        a.to_string(),
        b.to_string(),
        org.to_string(),
        "secret-alias".to_owned(),
        "tenant-provider-a".to_owned(),
    ] {
        assert!(!text.contains(&private), "{private} leaked: {text}");
    }
}

#[tokio::test]
async fn a_whitelisted_organization_keeps_its_own_series() {
    let mut world = World::new();
    let secret = world.private_group(None, "secret-alias");
    let a = world.deployment(secret, "tenant-provider-a");
    let org = world.org;
    let t = start(world, "dep_state_listed", BTreeSet::from([org])).await;

    let samples = t.source.collect().await;
    let series = named(&samples, "litellm_deployment_state");
    assert_eq!(series.len(), 1, "{series:?}");
    assert_eq!(label(series[0], "deployment"), a.to_string());
    assert_eq!(label(series[0], "model_group"), "secret-alias");
    assert_eq!(label(series[0], "provider"), "tenant-provider-a");
}

#[tokio::test]
async fn label_set_is_exactly_deployment_group_provider() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    world.deployment_with(g, "openai", |d| {
        d.rpm = Some(10);
        d.tpm = Some(1000);
    });
    let t = start(world, "dep_state_labels", BTreeSet::new()).await;

    let mut samples = t.source.collect().await;
    samples.extend(t.capacity.collect().await);
    assert_eq!(samples.len(), 4, "{samples:?}");
    for sample in &samples {
        let names: Vec<&str> = sample.labels.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            ["deployment", "model_group", "provider"],
            "{}",
            sample.name
        );
    }
}

#[tokio::test]
async fn disabled_deployments_are_absent() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let off = world.deployment_with(g, "openai", |d| {
        d.enabled = false;
        d.rpm = Some(10);
        d.tpm = Some(1000);
    });
    let on = world.deployment(g, "anthropic");
    let t = start(world, "dep_state_disabled", BTreeSet::new()).await;

    let mut samples = t.source.collect().await;
    samples.extend(t.capacity.collect().await);
    for name in [
        "litellm_deployment_state",
        "litellm_deployment_cooled_down",
        "litellm_deployment_rpm_limit",
        "litellm_deployment_tpm_limit",
    ] {
        assert_eq!(value_of(&samples, name, off), None, "{name}");
    }
    assert_eq!(
        value_of(&samples, "litellm_deployment_state", on),
        Some(0.0)
    );
}

#[tokio::test]
async fn capacity_source_gives_limits_where_known_and_the_cooldown_flag() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let sized = world.deployment_with(g, "openai", |d| {
        d.rpm = Some(120);
        d.tpm = Some(50_000);
    });
    let unknown = world.deployment(g, "anthropic");
    let t = start(world, "dep_capacity", BTreeSet::new()).await;

    let samples = t.capacity.collect().await;
    assert_eq!(
        value_of(&samples, "litellm_deployment_rpm_limit", sized),
        Some(120.0)
    );
    assert_eq!(
        value_of(&samples, "litellm_deployment_tpm_limit", sized),
        Some(50_000.0)
    );
    assert_eq!(
        value_of(&samples, "litellm_deployment_rpm_limit", unknown),
        None
    );
    assert_eq!(
        value_of(&samples, "litellm_deployment_tpm_limit", unknown),
        None
    );
    assert_eq!(
        value_of(&samples, "litellm_deployment_cooled_down", sized),
        Some(0.0)
    );

    cool(t.fx.store.as_ref(), sized, 60_000).await;
    let cooled = t.capacity.collect().await;
    assert_eq!(
        value_of(&cooled, "litellm_deployment_cooled_down", sized),
        Some(1.0)
    );
    assert_eq!(
        value_of(&cooled, "litellm_deployment_cooled_down", unknown),
        Some(0.0)
    );
}

/// The real store, counting how often the scrape asks for states.
struct Counting {
    inner: Arc<FlakyStore>,
    snapshots: AtomicUsize,
}

impl HealthStore for Counting {
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>> {
        self.snapshots.fetch_add(1, Ordering::SeqCst);
        self.inner.snapshot(keys)
    }

    fn report<'a>(
        &'a self,
        batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>> {
        self.inner.report(batch)
    }

    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>> {
        self.inner.usage(keys)
    }

    fn try_probe<'a>(
        &'a self,
        k: &'a HealthKey,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>> {
        self.inner.try_probe(k, ttl)
    }

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        self.inner.affinity_get(key, group)
    }

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        self.inner.affinity_set(key, group, deployment, ttl)
    }
}

#[tokio::test]
async fn scrape_reads_one_batch_not_one_call_per_deployment() {
    let mut world = World::new();
    let g = group(&mut world, "chat");
    let ids: Vec<DeploymentId> = (0..5).map(|_| world.deployment(g, "openai")).collect();
    let snapshot = world.publish().await;
    let fx = world.start("dep_state_batch").await;
    let counting = Arc::new(Counting {
        inner: fx.store.clone(),
        snapshots: AtomicUsize::new(0),
    });
    let source = DeploymentStateSource::new(counting.clone(), snapshot, BTreeSet::new());

    let samples = source.collect().await;
    assert_eq!(named(&samples, "litellm_deployment_state").len(), ids.len());
    assert_eq!(counting.snapshots.load(Ordering::SeqCst), 1);
}

#[test]
fn service_families_of_the_registry_render() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.deployment_cooldown_opened("openai");
    registry.deployment_cooldown_opened("openai");
    registry.k8s_pods("01TESTDEPLOYMENT", 3);
    registry.k8s_pods("01TESTDEPLOYMENT", 4);
    registry.k8s_dns_error();

    let text = registry.render();
    assert!(
        text.contains("litellm_deployment_cooldowns_total{provider=\"openai\"} 2\n"),
        "{text}"
    );
    assert!(
        text.contains("lgw_k8s_pods{deployment=\"01TESTDEPLOYMENT\"} 4\n"),
        "{text}"
    );
    assert!(text.contains("lgw_k8s_dns_errors_total 1\n"), "{text}");
}
