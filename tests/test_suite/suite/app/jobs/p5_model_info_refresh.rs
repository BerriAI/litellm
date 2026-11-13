//! The upstream model info refresh (plan P5 Task 11, design §8.16): a local loop that lists the
//! models of the deployments whose provider spec declares `remote_model_info`, over the real
//! compat adapter and a recording upstream whose replies are written here.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::jobs::{MODEL_INFO_PERIOD, ModelInfoCache, ModelInfoRefresh, RefreshReport};
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::{Endpoint, RoutingPolicy};
use litellm_infra_http::UrlPolicy;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec};
use litellm_infra_providers_compat::validate::validate;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{ProviderRegistry, ResolvedCredentials};
use litellm_ports::telemetry::{LoopMetrics, LoopName};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::app::router::fixture::{World, url};
use crate::infra_providers::p5_services::BASE;
use crate::infra_providers::wire::{FixedClock, RealCatalog, header, http, loopback};
use crate::support::{bounded, capture_logs};

const REMOTE: &str = "\n[model_listing]\nkind = \"openai_models\"\nremote_model_info = true\n";
const LISTING: &str = "\n[model_listing]\nkind = \"openai_models\"\n";

#[derive(Default)]
struct RecordedLoops {
    successes: std::sync::Mutex<Vec<(LoopName, jiff::Timestamp)>>,
    failures: std::sync::Mutex<Vec<LoopName>>,
}

impl LoopMetrics for RecordedLoops {
    fn success(&self, name: LoopName, at: jiff::Timestamp) {
        self.successes.lock().unwrap().push((name, at));
    }

    fn failure(&self, name: LoopName) {
        self.failures.lock().unwrap().push(name);
    }
}

struct Fixed;

impl CredentialResolver for Fixed {
    fn resolve<'a>(
        &'a self,
        _: &'a DeploymentRow,
        _: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(std::future::ready(Ok(header("authorization", "Bearer k"))))
    }
}

fn adapter(id: &str, listing: &str, policy: UrlPolicy) -> CompatAdapter {
    let text = format!("{BASE}{listing}").replace("id = \"mistral\"", &format!("id = \"{id}\""));
    let spec = validate(
        ProviderSpec::from_toml(&text).unwrap(),
        &KnownIds::default(),
        &[],
        builtin_registry(),
    )
    .unwrap();
    CompatAdapter::new(
        CompatDeps {
            http: http(),
            global_policy: policy,
            quirks: builtin_registry(),
            prices: Arc::new(RealCatalog),
            clock: Arc::new(FixedClock),
            estimate_margin_permille: 100,
            ids: Arc::new(UlidGen),
        },
        Arc::new(spec),
    )
    .unwrap()
}

fn registry(policy: &UrlPolicy) -> Arc<ProviderRegistry> {
    Arc::new(
        ProviderRegistry::new([
            adapter("acme", REMOTE, policy.clone()).ports(),
            adapter("plain", LISTING, policy.clone()).ports(),
        ])
        .unwrap(),
    )
}

fn models(ids: &[&str]) -> Reply {
    let data: Vec<_> = ids
        .iter()
        .map(|id| json!({"id": id, "object": "model", "created": 1, "owned_by": "acme"}))
        .collect();
    Reply::json(200, &json!({"object": "list", "data": data}))
}

fn deployment(world: &mut World, provider: &str, upstream: &RecordingServer) -> DeploymentId {
    let group = world.group(&format!("{provider}-group"), RoutingPolicy::default());
    let base = format!("{}/v1", upstream.base_url());
    world.deployment_with(group, provider, |row| {
        row.endpoint = Endpoint::Url {
            base_url: url(&base),
        };
    })
}

async fn refresher(
    world: &World,
    policy: &UrlPolicy,
    cache: &Arc<ModelInfoCache>,
) -> ModelInfoRefresh {
    refresher_reporting(world, policy, cache, Arc::default()).await
}

async fn refresher_reporting(
    world: &World,
    policy: &UrlPolicy,
    cache: &Arc<ModelInfoCache>,
    metrics: Arc<RecordedLoops>,
) -> ModelInfoRefresh {
    ModelInfoRefresh {
        snapshot: world.publish().await,
        providers: registry(policy),
        credentials: Arc::new(Fixed),
        cache: Arc::clone(cache),
        metrics,
    }
}

fn ids(cache: &ModelInfoCache, deployment: DeploymentId) -> Option<Vec<String>> {
    cache.models(deployment).map(|ids| ids.to_vec())
}

#[test]
fn the_period_is_the_design_default() {
    assert_eq!(MODEL_INFO_PERIOD, Duration::from_secs(300));
}

#[tokio::test]
async fn only_deployments_declaring_remote_model_info_are_refreshed() {
    bounded(async {
        let declared = RecordingServer::start().await.unwrap();
        let undeclared = RecordingServer::start().await.unwrap();
        declared.queue(models(&["alpha", "beta"]));
        undeclared.queue(models(&["gamma"]));
        let mut world = World::new();
        let wanted = deployment(&mut world, "acme", &declared);
        let other = deployment(&mut world, "plain", &undeclared);
        let cache = Arc::new(ModelInfoCache::default());
        let job = refresher(&world, &loopback(), &cache).await;

        let report = job.refresh_once().await;

        assert_eq!(
            report,
            RefreshReport {
                refreshed: 1,
                failed: 0
            }
        );
        assert_eq!(
            ids(&cache, wanted),
            Some(vec!["alpha".to_owned(), "beta".to_owned()])
        );
        assert_eq!(cache.models(other), None);
        assert_eq!(declared.requests().len(), 1);
        assert_eq!(declared.requests()[0].path, "/v1/models");
        assert!(undeclared.requests().is_empty());
    })
    .await;
}

#[tokio::test]
async fn refresh_failure_keeps_the_previous_cache_and_logs() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&["alpha"]));
        upstream.queue(Reply::json(500, &json!({"error": "down"})));
        let mut world = World::new();
        let id = deployment(&mut world, "acme", &upstream);
        let cache = Arc::new(ModelInfoCache::default());
        let job = refresher(&world, &loopback(), &cache).await;

        assert_eq!(job.refresh_once().await.refreshed, 1);
        let report = job.refresh_once().await;

        assert_eq!(
            report,
            RefreshReport {
                refreshed: 0,
                failed: 1
            }
        );
        assert_eq!(ids(&cache, id), Some(vec!["alpha".to_owned()]));
        let text = logs.text();
        let line = text
            .lines()
            .find(|line| line.contains("model_info_refresh_failed"))
            .unwrap_or_else(|| panic!("{text}"));
        assert!(line.contains("WARN") && line.contains("acme"), "{line}");
    })
    .await;
}

#[tokio::test]
async fn a_deployment_that_is_gone_loses_its_entry() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&["alpha"]));
        let mut world = World::new();
        let id = deployment(&mut world, "acme", &upstream);
        let cache = Arc::new(ModelInfoCache::default());
        refresher(&world, &loopback(), &cache)
            .await
            .refresh_once()
            .await;
        assert!(ids(&cache, id).is_some());

        let empty = World::new();
        let report = refresher(&empty, &loopback(), &cache)
            .await
            .refresh_once()
            .await;

        assert_eq!(
            report,
            RefreshReport {
                refreshed: 0,
                failed: 0
            }
        );
        assert!(cache.is_empty());
    })
    .await;
}

#[tokio::test]
async fn what_an_upstream_lists_is_sanitized_before_it_is_cached() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&[
            "good-model",
            "bad model\n",
            "",
            "good-model",
            "also/ok:1",
        ]));
        let mut world = World::new();
        let id = deployment(&mut world, "acme", &upstream);
        let cache = Arc::new(ModelInfoCache::default());

        refresher(&world, &loopback(), &cache)
            .await
            .refresh_once()
            .await;

        assert_eq!(
            ids(&cache, id),
            Some(vec!["also/ok:1".to_owned(), "good-model".to_owned()])
        );
    })
    .await;
}

#[tokio::test]
async fn refresh_request_goes_through_url_policy() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&["alpha"]));
        let mut world = World::new();
        let id = deployment(&mut world, "acme", &upstream);
        let cache = Arc::new(ModelInfoCache::default());
        let job = refresher(&world, &UrlPolicy::public_only(), &cache).await;

        let report = job.refresh_once().await;

        assert_eq!(
            report,
            RefreshReport {
                refreshed: 0,
                failed: 1
            }
        );
        assert_eq!(cache.models(id), None);
        assert!(
            upstream.requests().is_empty(),
            "nothing reached the internal address"
        );
    })
    .await;
}

#[tokio::test]
async fn refresh_job_is_per_instance_not_leader_only() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&["alpha"]));
        let mut world = World::new();
        let id = deployment(&mut world, "acme", &upstream);
        let cache = Arc::new(ModelInfoCache::default());
        let job = refresher(&world, &loopback(), &cache).await;
        let stop = CancellationToken::new();
        let running = tokio::spawn(job.run(MODEL_INFO_PERIOD, stop.clone()));

        while cache.models(id).is_none() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        stop.cancel();
        running.await.unwrap();

        assert_eq!(ids(&cache, id), Some(vec!["alpha".to_owned()]));
    })
    .await;
}

#[tokio::test]
async fn a_pass_without_failures_reports_its_last_success() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(models(&["alpha"]));
        let mut world = World::new();
        deployment(&mut world, "acme", &upstream);
        let metrics = Arc::new(RecordedLoops::default());
        let job = refresher_reporting(
            &world,
            &loopback(),
            &Default::default(),
            Arc::clone(&metrics),
        )
        .await;
        let before = jiff::Timestamp::now();

        job.refresh_once().await;

        let successes = metrics.successes.lock().unwrap();
        assert_eq!(successes.len(), 1);
        let (name, at) = successes[0];
        assert_eq!(name, LoopName::ModelInfoRefresh);
        assert!(before <= at && at <= jiff::Timestamp::now());
        assert!(metrics.failures.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_pass_with_a_failed_listing_reports_a_failure_and_no_success() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(Reply::json(500, &json!({"error": "down"})));
        let mut world = World::new();
        deployment(&mut world, "acme", &upstream);
        let metrics = Arc::new(RecordedLoops::default());
        let job = refresher_reporting(
            &world,
            &loopback(),
            &Default::default(),
            Arc::clone(&metrics),
        )
        .await;

        job.refresh_once().await;

        assert_eq!(
            *metrics.failures.lock().unwrap(),
            vec![LoopName::ModelInfoRefresh]
        );
        assert!(metrics.successes.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_pass_with_nothing_to_list_is_a_success() {
    bounded(async {
        let world = World::new();
        let metrics = Arc::new(RecordedLoops::default());
        let job = refresher_reporting(
            &world,
            &loopback(),
            &Default::default(),
            Arc::clone(&metrics),
        )
        .await;

        job.refresh_once().await;

        assert_eq!(metrics.successes.lock().unwrap().len(), 1);
        assert!(metrics.failures.lock().unwrap().is_empty());
    })
    .await;
}
