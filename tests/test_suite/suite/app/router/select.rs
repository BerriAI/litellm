//! Candidate selection through `Router::route` (plan Task 16; design §8.3): authorization,
//! health, protocol and bridge, catalog facts, probe rights, and what attempts feed back.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use litellm_app::SystemClock;
use litellm_app::bridge::Bridge;
use litellm_app::router::health::HealthView;
use litellm_app::router::{AttemptOutcome, RouterError};
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::admission::scopes::AllowedModels;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, ProjectId, TeamId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::{CooldownPolicy, K8sScheme};
use litellm_domain::router::strategy::Strategy;
use litellm_domain::router::unavailable::Unavailable;
use litellm_ports::config::Grantee;
use litellm_ports::provider::Protocol;
use ulid::Ulid;

use super::fixture::{Fx, World, ask, away_from_minute_end, gid, k8s, routing};
use crate::support::bounded;

#[tokio::test]
async fn unauthorized_never_chosen() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![1, 2, 3, 4];
        let g = w.group("gpt", Default::default());
        let own = w.deployment(g, "openai");
        w.deployment_with(g, "openai", |row| {
            row.owner_org = Some(OrgId::new(Ulid::new()));
            row.weight = 1000;
        });
        let fx = w.start("router_unauthorized_deployment").await;

        for _ in 0..4 {
            assert_eq!(fx.chosen(g).await, own);
        }
    })
    .await;
}

#[tokio::test]
async fn groups_are_authorized_by_ownership_grant_and_allowed_models() {
    bounded(async {
        let mut w = World::new();
        let other_team = TeamId::new(Ulid::new());
        let other_project = ProjectId::new(Ulid::new());
        w.project = Some(ProjectId::new(Ulid::new()));
        let own_project = w.project.unwrap();

        let ungranted = w.ungranted_group("ungranted", Default::default());
        let by_team = w.ungranted_group("by-team", Default::default());
        let by_other_team = w.ungranted_group("by-other-team", Default::default());
        let by_project = w.ungranted_group("by-project", Default::default());
        let by_other_project = w.ungranted_group("by-other-project", Default::default());
        w.grant(by_team, Grantee::Team(w.team));
        w.grant(by_other_team, Grantee::Team(other_team));
        w.grant(by_project, Grantee::Project(own_project));
        w.grant(by_other_project, Grantee::Project(other_project));
        let own_private = w.private_group(None, "own-private");
        let foreign_private = w.private_group(Some(OrgId::new(Ulid::new())), "foreign-private");
        let all = [
            ungranted,
            by_team,
            by_other_team,
            by_project,
            by_other_project,
            own_private,
            foreign_private,
        ];
        for group in all {
            w.deployment(group, "openai");
        }
        let fx = w.start("router_group_authorization").await;

        for allowed in [by_team, by_project, own_private] {
            assert_eq!(
                fx.route(&ask(allowed))
                    .await
                    .unwrap()
                    .deployment
                    .model_group_id,
                allowed
            );
        }
        for refused in [
            ungranted,
            by_other_team,
            by_other_project,
            foreign_private,
            gid(),
        ] {
            assert_eq!(
                fx.route(&ask(refused)).await.unwrap_err(),
                RouterError::NoAuthorizedCandidate
            );
        }

        let mut w = World::new();
        let allowed = w.group("allowed", Default::default());
        let denied = w.group("denied", Default::default());
        w.deployment(allowed, "openai");
        w.deployment(denied, "openai");
        w.allowed = AllowedModels::Only(BTreeSet::from([allowed]));
        let fx = w.start("router_allowed_models").await;
        assert!(fx.route(&ask(allowed)).await.is_ok());
        assert_eq!(
            fx.route(&ask(denied)).await.unwrap_err(),
            RouterError::NoAuthorizedCandidate
        );
    })
    .await;
}

#[tokio::test]
async fn deployment_pin_narrows_to_one_deployment_of_the_group() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let other = w.group("other", Default::default());
        w.deployment(g, "openai");
        let second = w.deployment(g, "openai");
        let foreign = w.deployment(other, "openai");
        let fx = w.start("router_pin").await;

        let mut pinned = ask(g);
        pinned.controls.deployment_id = Some(second);
        assert_eq!(fx.route(&pinned).await.unwrap().deployment.id, second);

        pinned.controls.deployment_id = Some(foreign);
        assert_eq!(
            fx.route(&pinned).await.unwrap_err(),
            RouterError::NoAuthorizedCandidate
        );
    })
    .await;
}

#[tokio::test]
async fn a_group_without_decodable_settings_is_unavailable_even_when_pinned() {
    bounded(async {
        let mut w = World::new();
        let g = w.unavailable_group("broken");
        let d = w.deployment(g, "openai");
        let fx = w.start("router_unavailable_group").await;

        let mut pinned = ask(g);
        pinned.controls.deployment_id = Some(d);
        let expected = RouterError::Unavailable(Unavailable {
            status: 503,
            retry_after_s: 0,
        });
        assert_eq!(fx.route(&ask(g)).await.unwrap_err(), expected);
        assert_eq!(fx.route(&pinned).await.unwrap_err(), expected);
    })
    .await;
}

#[tokio::test]
async fn disabled_and_cooling_filtered() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2];
        let g = w.group("gpt", Default::default());
        w.deployment_with(g, "openai", |row| row.enabled = false);
        let cooling = w.deployment(g, "openai");
        let healthy = w.deployment(g, "openai");
        let fx = w.start("router_disabled_cooling").await;
        fx.cool(cooling, 30_000).await;
        assert!(matches!(
            fx.state(cooling).await,
            HealthState::CoolingDown { .. }
        ));

        for _ in 0..3 {
            assert_eq!(fx.chosen(g).await, healthy);
        }
    })
    .await;
}

#[tokio::test]
async fn all_cooling_without_fallback_is_429_or_503() {
    bounded(async {
        let mut w = World::new();
        let cooling = w.group("all-cooling", Default::default());
        let first = w.deployment(cooling, "openai");
        let second = w.deployment(cooling, "openai");
        let mixed = w.group("mixed", Default::default());
        let recovering = w.deployment(mixed, "openai");
        w.deployment_with(mixed, "openai", |row| row.enabled = false);
        let off = w.group("all-disabled", Default::default());
        w.deployment_with(off, "openai", |row| row.enabled = false);
        let empty = w.group("empty", Default::default());
        let spent = w.group("spent", Default::default());
        let only = w.deployment(spent, "openai");
        let fx = w.start("router_all_unavailable").await;
        fx.cool(first, 10_000).await;
        fx.cool(second, 30_000).await;
        fx.cool(recovering, 20_000).await;

        let RouterError::Unavailable(all_cooling) = fx.route(&ask(cooling)).await.unwrap_err()
        else {
            panic!("expected Unavailable");
        };
        assert_eq!(all_cooling.status, 429);
        assert!(
            (9..=10).contains(&all_cooling.retry_after_s),
            "{all_cooling:?}"
        );

        let RouterError::Unavailable(mixed_out) = fx.route(&ask(mixed)).await.unwrap_err() else {
            panic!("expected Unavailable");
        };
        assert_eq!(mixed_out.status, 503);
        assert!(
            (19..=20).contains(&mixed_out.retry_after_s),
            "{mixed_out:?}"
        );

        for group in [off, empty] {
            assert_eq!(
                fx.route(&ask(group)).await.unwrap_err(),
                RouterError::Unavailable(Unavailable {
                    status: 503,
                    retry_after_s: 0
                })
            );
        }
        let mut tried = ask(spent);
        tried.excluded.insert(only);
        assert_eq!(
            fx.route(&tried).await.unwrap_err(),
            RouterError::Unavailable(Unavailable {
                status: 503,
                retry_after_s: 0
            })
        );
    })
    .await;
}

#[tokio::test]
async fn router_errors_describe_themselves() {
    let unavailable = RouterError::Unavailable(Unavailable {
        status: 503,
        retry_after_s: 0,
    });
    assert!(unavailable.to_string().contains("available"));
    assert!(
        RouterError::PinnedTargetUnavailable
            .to_string()
            .contains("replay")
    );
    assert!(
        RouterError::NoAuthorizedCandidate
            .to_string()
            .contains("authorized")
    );
}

#[tokio::test]
async fn k8s_and_url_deployments_both_routable() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2];
        let g = w.group("gpt", Default::default());
        let url = w.deployment(g, "openai");
        let plain = w.deployment_with(g, "openai", |row| {
            row.endpoint = k8s(K8sScheme::Http, "svc.ns.svc.cluster.local");
        });
        let secure = w.deployment_with(g, "openai", |row| {
            row.endpoint = k8s(K8sScheme::Https, "secure.ns.svc.cluster.local");
        });
        let malformed = w.group("malformed", Default::default());
        w.deployment_with(malformed, "openai", |row| {
            row.endpoint = k8s(K8sScheme::Http, "bad host");
        });
        let fx = w.start("router_k8s_and_url").await;

        let mut chosen = BTreeSet::new();
        for _ in 0..3 {
            chosen.insert(fx.chosen(g).await);
        }
        assert_eq!(chosen, BTreeSet::from([url, plain, secure]));
        let seen = fx.seen.lock().unwrap().clone();
        for expected in [
            "https://openai.example/v1",
            "http://svc.ns.svc.cluster.local:8080/v1",
            "https://secure.ns.svc.cluster.local:8080/v1",
        ] {
            assert!(
                seen.iter().any(|url| url == expected),
                "{expected} not in {seen:?}"
            );
        }
        assert!(matches!(
            fx.route(&ask(malformed)).await.unwrap_err(),
            RouterError::Unavailable(Unavailable { status: 503, .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn deployments_are_reached_natively_through_a_bridge_or_not_at_all() {
    bounded(async {
        let mut w = World::new();
        w.providers.push(("legacy", vec![Protocol::TextCompletion]));
        let native = w.group("native", Default::default());
        w.deployment(native, "openai");
        let bridged = w.group("bridged", Default::default());
        w.deployment(bridged, "anthropic");
        let unreachable = w.group("unreachable", Default::default());
        w.deployment(unreachable, "legacy");
        let unregistered = w.group("unregistered", Default::default());
        w.deployment(unregistered, "nowhere");
        let fx = w.start("router_protocols").await;

        let direct = fx.route(&ask(native)).await.unwrap();
        assert_eq!(
            (direct.target_protocol, direct.bridge),
            (Protocol::Chat, None)
        );
        let through = fx.route(&ask(bridged)).await.unwrap();
        assert_eq!(
            (through.target_protocol, through.bridge),
            (Protocol::Messages, Some(Bridge::B1))
        );
        for group in [unreachable, unregistered] {
            assert!(matches!(
                fx.route(&ask(group)).await.unwrap_err(),
                RouterError::Unavailable(Unavailable { status: 503, .. })
            ));
        }
    })
    .await;
}

#[tokio::test]
async fn tags_and_region_narrow_the_candidates() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let gpu = w.deployment_with(g, "openai", |row| {
            row.tags = vec!["gpu".to_owned()];
            row.region = Some("eu".to_owned());
        });
        let cpu = w.deployment_with(g, "openai", |row| {
            row.tags = vec!["cpu".to_owned()];
            row.region = Some("us".to_owned());
        });
        let fx = w.start("router_tags_region").await;

        let mut tagged = ask(g);
        tagged.tags = vec!["cpu".to_owned()];
        assert_eq!(fx.route(&tagged).await.unwrap().deployment.id, cpu);
        let mut regional = ask(g);
        regional.region = Some("eu".to_owned());
        assert_eq!(fx.route(&regional).await.unwrap().deployment.id, gpu);
    })
    .await;
}

const CATALOG: &str = r#"{
    "small": {"litellm_provider": "openai", "mode": "chat", "max_input_tokens": 100,
              "input_cost_per_token": 0.00001, "output_cost_per_token": 0.00002},
    "big": {"litellm_provider": "openai", "mode": "chat", "max_input_tokens": 1000,
            "input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002},
    "input-only": {"litellm_provider": "openai", "mode": "chat", "max_input_tokens": 1000,
                   "input_cost_per_token": 0.0000001},
    "unpriced": {"litellm_provider": "openai", "mode": "chat", "max_input_tokens": 1000}
}"#;

#[tokio::test]
async fn context_window_filters_by_catalog() {
    bounded(async {
        let mut w = World::new();
        w.catalog = Some(CATALOG.as_bytes().to_vec());
        w.draws = vec![0, 1, 2, 3];
        let g = w.group("gpt", Default::default());
        let small = w.deployment_with(g, "openai", |row| row.upstream_model = "small".to_owned());
        let big = w.deployment_with(g, "openai", |row| row.upstream_model = "big".to_owned());
        let unknown = w.deployment(g, "openai");
        let fx = w.start("router_context_window").await;

        let mut long = ask(g);
        long.estimated_tokens = 500;
        let mut chosen = BTreeSet::new();
        for _ in 0..4 {
            chosen.insert(fx.route(&long).await.unwrap().deployment.id);
        }
        assert_eq!(chosen, BTreeSet::from([big, unknown]));
        assert_eq!(fx.chosen(g).await, small);
    })
    .await;
}

#[tokio::test]
async fn lowest_cost_ranks_by_catalog_price_and_the_captured_model() {
    bounded(async {
        let mut w = World::new();
        w.catalog = Some(CATALOG.as_bytes().to_vec());
        let g = w.group("priced", routing(|r| r.strategy = Strategy::LowestCost));
        w.deployment_with(g, "openai", |row| row.upstream_model = "small".to_owned());
        let cheapest = w.deployment_with(g, "openai", |row| {
            row.upstream_model = "input-only".to_owned();
        });
        w.deployment_with(g, "openai", |row| row.upstream_model = "big".to_owned());
        w.deployment_with(g, "openai", |row| {
            row.upstream_model = "unpriced".to_owned()
        });
        let wild = w.wildcard_group("wild/*", Default::default());
        let wild_deployment = w.deployment_with(wild, "openai", |row| {
            row.upstream_model = "{capture}".to_owned();
        });
        let fx = w.start("router_lowest_cost").await;

        assert_eq!(fx.chosen(g).await, cheapest);
        let captured = |model: &str| {
            let mut request = ask(wild);
            request.group = ResolvedModel {
                group: wild,
                captured: Some(model.to_owned()),
            };
            request.estimated_tokens = 500;
            request
        };
        assert_eq!(
            fx.route(&captured("big")).await.unwrap().deployment.id,
            wild_deployment
        );
        assert!(matches!(
            fx.route(&captured("small")).await.unwrap_err(),
            RouterError::Unavailable(Unavailable { status: 503, .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn probe_loser_routes_elsewhere() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let recovering = w.deployment_with(g, "openai", |row| row.weight = 1000);
        let other = w.deployment(g, "openai");
        let fx = w.start("router_probe_loser").await;
        fx.cool(recovering, 100).await;
        tokio::time::sleep(Duration::from_millis(300)).await;

        let request = ask(g);
        let decisions = join_all((0..16).map(|_| fx.route(&request))).await;

        let decisions: Vec<_> = decisions.into_iter().map(Result::unwrap).collect();
        let probes: Vec<_> = decisions.iter().filter(|d| d.probe).collect();
        assert_eq!(probes.len(), 1);
        assert_eq!(probes[0].deployment.id, recovering);
        assert!(
            decisions
                .iter()
                .filter(|d| !d.probe)
                .all(|d| d.deployment.id == other)
        );
    })
    .await;
}

#[tokio::test]
async fn a_probe_right_that_cannot_be_taken_leaves_the_deployment_cooling() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let recovering = w.deployment_with(g, "openai", |row| row.weight = 1000);
        let other = w.deployment(g, "openai");
        let fx = w.start("router_probe_error").await;
        fx.cool(recovering, 100).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        fx.store
            .fail_probe
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let decision = fx.route(&ask(g)).await.unwrap();

        assert_eq!(decision.deployment.id, other);
        assert!(!decision.probe);
    })
    .await;
}

#[tokio::test]
async fn least_busy_counts_attempts_until_they_are_observed() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("busy", routing(|r| r.strategy = Strategy::LeastBusy));
        let first = w.deployment(g, "openai");
        let second = w.deployment(g, "openai");
        let fx = w.start("router_least_busy").await;

        let on_first = fx.route(&ask(g)).await.unwrap();
        assert_eq!(on_first.deployment.id, first);
        let on_second = fx.route(&ask(g)).await.unwrap();
        assert_eq!(on_second.deployment.id, second);
        fx.router
            .observe(on_first.in_flight, fx.outcome(g, None, 5));
        assert_eq!(fx.chosen(g).await, first);
    })
    .await;
}

#[tokio::test]
async fn a_dropped_decision_releases_its_in_flight_count() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("busy", routing(|r| r.strategy = Strategy::LeastBusy));
        let first = w.deployment(g, "openai");
        w.deployment(g, "openai");
        let fx = w.start("router_in_flight_drop").await;

        let abandoned = fx.route(&ask(g)).await.unwrap();
        assert_eq!(abandoned.deployment.id, first);
        let other = fx.route(&ask(g)).await.unwrap();
        assert_ne!(other.deployment.id, first);
        drop(abandoned);
        fx.router.observe(other.in_flight, fx.outcome(g, None, 1));

        assert_eq!(fx.chosen(g).await, first);
    })
    .await;
}

#[tokio::test]
async fn lowest_latency_follows_the_average_of_observed_successes() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("fast", routing(|r| r.strategy = Strategy::LowestLatency));
        let steady = w.deployment(g, "openai");
        let spiky = w.deployment(g, "openai");
        let fx = w.start("router_lowest_latency").await;

        for latency in [100, 100] {
            let flight = fx.flight(g, steady).await;
            fx.router.observe(flight, fx.outcome(g, None, latency));
        }
        let flight = fx.flight(g, spiky).await;
        fx.router.observe(flight, fx.outcome(g, None, 10));
        assert_eq!(fx.chosen(g).await, spiky);
        let flight = fx.flight(g, spiky).await;
        fx.router.observe(flight, fx.outcome(g, None, 1000));
        assert_eq!(fx.chosen(g).await, steady);
    })
    .await;
}

fn failure(status: u16, class: UpstreamErrorClass) -> Option<(Option<u16>, UpstreamErrorClass)> {
    Some((Some(status), class))
}

#[tokio::test]
async fn observed_failures_cool_a_deployment_by_the_group_policy() {
    bounded(async {
        let mut w = World::new();
        let multi = w.group("multi", Default::default());
        let tripped = w.deployment(multi, "openai");
        w.deployment(multi, "openai");
        let single = w.group("single", Default::default());
        let only = w.deployment(single, "openai");
        let fallback_target = w.group("target", Default::default());
        let limited = routing(|r| {
            r.cooldown = CooldownPolicy {
                allowed_fails: Some(0),
                ..CooldownPolicy::default()
            };
        });
        let lone = w.group("lone", limited.clone());
        let lone_deployment = w.deployment(lone, "openai");
        let backed = w.group(
            "backed",
            routing(|r| {
                r.cooldown = limited.cooldown.clone();
                r.fallbacks.generic = vec![fallback_target];
            }),
        );
        let backed_deployment = w.deployment(backed, "openai");
        let by_class = w.group(
            "by-class",
            routing(|r| {
                r.cooldown = CooldownPolicy {
                    allowed_fails_per_class: [(UpstreamErrorClass::Timeout, 0)].into(),
                    ..CooldownPolicy::default()
                };
            }),
        );
        let timed_out = w.deployment(by_class, "openai");
        let throttled = w.deployment(by_class, "openai");
        let fx = w.start("router_observe_failures").await;

        let cases = [
            (
                multi,
                tripped,
                failure(429, UpstreamErrorClass::RateLimited),
            ),
            (single, only, failure(429, UpstreamErrorClass::RateLimited)),
            (
                lone,
                lone_deployment,
                failure(500, UpstreamErrorClass::Server),
            ),
            (
                backed,
                backed_deployment,
                failure(500, UpstreamErrorClass::Server),
            ),
            (
                by_class,
                timed_out,
                failure(408, UpstreamErrorClass::Timeout),
            ),
            (
                by_class,
                throttled,
                failure(429, UpstreamErrorClass::RateLimited),
            ),
        ];
        for (group, deployment, outcome) in cases {
            let flight = fx.flight(group, deployment).await;
            fx.router.observe(flight, fx.outcome(group, outcome, 1));
        }
        fx.view.flush().await;

        let cooling = |state| matches!(state, HealthState::CoolingDown { .. });
        assert!(cooling(fx.state(tripped).await));
        assert!(!cooling(fx.state(only).await));
        assert!(!cooling(fx.state(lone_deployment).await));
        assert!(cooling(fx.state(backed_deployment).await));
        assert!(cooling(fx.state(timed_out).await));
        assert!(!cooling(fx.state(throttled).await));
    })
    .await;
}

#[tokio::test]
async fn observing_a_vanished_group_or_a_connection_error_uses_default_cooldown_rules() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let d = w.deployment(g, "openai");
        let gone = w.deployment(g, "openai");
        let fx = w.start("router_observe_vanished").await;
        let vanished = gid();

        let flight = fx.flight(g, d).await;
        fx.router.observe(
            flight,
            fx.outcome(g, Some((None, UpstreamErrorClass::Connection)), 1),
        );
        for _ in 0..6 {
            let flight = fx.flight(g, gone).await;
            fx.router.observe(
                flight,
                fx.outcome(vanished, failure(500, UpstreamErrorClass::Server), 1),
            );
        }
        fx.view.flush().await;

        assert_eq!(fx.state(d).await, HealthState::Healthy);
        let HealthState::CoolingDown { until_ms } = fx.state(gone).await else {
            panic!("expected a cooldown");
        };
        let now_ms = u64::try_from(jiff::Timestamp::now().as_millisecond()).unwrap();
        let left = until_ms.saturating_sub(now_ms);
        assert!((3_000..=5_500).contains(&left), "{left}");
    })
    .await;
}

fn usage_group(strategy: Strategy) -> litellm_domain::router::policy::RoutingPolicy {
    routing(|r| r.strategy = strategy)
}

/// Settles one successful attempt on `deployment` that used `tokens`.
async fn used(fx: &Fx, group: ModelGroupId, deployment: DeploymentId, tokens: u64) {
    let flight = fx.flight(group, deployment).await;
    let outcome = AttemptOutcome {
        tokens,
        ..fx.outcome(group, None, 1)
    };
    fx.router.observe(flight, outcome);
}

#[tokio::test]
async fn usage_based_picks_the_deployment_with_most_remaining_tpm() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("usage", usage_group(Strategy::UsageBased));
        let small = w.deployment_with(g, "openai", |row| row.tpm = Some(10_000));
        let large = w.deployment_with(g, "openai", |row| row.tpm = Some(50_000));
        let fx = w.start("router_usage_based").await;

        assert_eq!(fx.chosen(g).await, large);
        used(&fx, g, large, 45_000).await;
        assert_eq!(fx.chosen(g).await, small);
    })
    .await;
}

#[tokio::test]
async fn usage_based_v2_draws_among_the_tied_and_skips_the_exhausted() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2, 3];
        let g = w.group("usage", usage_group(Strategy::UsageBasedV2));
        let first = w.deployment_with(g, "openai", |row| row.tpm = Some(1_000));
        let second = w.deployment_with(g, "openai", |row| row.tpm = Some(1_000));
        let spent = w.deployment_with(g, "openai", |row| row.tpm = Some(1_000));
        let fx = w.start("router_usage_based_v2").await;
        used(&fx, g, spent, 1_000).await;

        let mut picks = Vec::new();
        for _ in 0..4 {
            picks.push(fx.chosen(g).await);
        }

        assert_eq!(picks, vec![second, first, second, first]);
    })
    .await;
}

#[tokio::test]
async fn a_request_larger_than_the_remaining_tpm_goes_elsewhere() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("usage", usage_group(Strategy::UsageBased));
        let busy = w.deployment_with(g, "openai", |row| row.tpm = Some(1_000));
        let idle = w.deployment_with(g, "openai", |row| row.tpm = Some(300));
        let fx = w.start("router_usage_estimate").await;
        used(&fx, g, busy, 800).await;

        let mut request = ask(g);
        request.estimated_tokens = 250;

        assert_eq!(fx.route(&request).await.unwrap().deployment.id, idle);
    })
    .await;
}

#[tokio::test]
async fn an_exhausted_capacity_filters_the_deployment_and_rate_limits_the_group() {
    bounded(async {
        away_from_minute_end(10_000).await;
        let mut w = World::new();
        let g = w.group("capacity", Default::default());
        let capped = w.deployment_with(g, "openai", |row| row.rpm = Some(2));
        let open = w.deployment(g, "openai");
        let solo = w.group("solo", Default::default());
        let only = w.deployment_with(solo, "openai", |row| row.rpm = Some(1));
        let fx = w.start("router_capacity").await;

        for _ in 0..2 {
            let flight = fx.flight(g, capped).await;
            fx.router.observe(flight, fx.outcome(g, None, 1));
        }
        let flight = fx.flight(solo, only).await;
        fx.router.observe(flight, fx.outcome(solo, None, 1));
        fx.view.flush().await;
        tokio::time::sleep(Duration::from_millis(1_100)).await;

        for _ in 0..3 {
            assert_eq!(fx.chosen(g).await, open);
        }
        assert!(matches!(
            fx.route(&ask(solo)).await.unwrap_err(),
            RouterError::Unavailable(Unavailable { status: 429, .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn usage_reported_by_one_view_is_seen_by_another_over_the_same_store() {
    bounded(async {
        away_from_minute_end(5_000).await;
        let mut w = World::new();
        let g = w.group("shared", Default::default());
        let d = w.deployment(g, "openai");
        let fx = w.start("router_shared_usage").await;
        let other = HealthView::new(fx.store.clone(), Arc::new(SystemClock));
        let key = fx.key(d);

        let flight = fx.flight(g, d).await;
        let outcome = AttemptOutcome {
            tokens: 700,
            ..fx.outcome(g, None, 1)
        };
        fx.router.observe(flight, outcome);
        fx.view.flush().await;

        let usage = other.read(&key).await.usage;
        assert_eq!((usage.requests, usage.tokens), (1, 700));
    })
    .await;
}

#[tokio::test]
async fn a_wildcard_deployment_shares_its_capacity_across_captured_models() {
    bounded(async {
        away_from_minute_end(10_000).await;
        let mut w = World::new();
        let wild = w.wildcard_group("gpt/*", Default::default());
        let only = w.deployment_with(wild, "openai", |row| {
            row.upstream_model = "{capture}".to_owned();
            row.rpm = Some(2);
        });
        let fx = w.start("router_wildcard_capacity").await;

        for model in ["gpt-4o", "gpt-4o-mini"] {
            let flight = fx.flight_captured(wild, only, model).await;
            let outcome = AttemptOutcome {
                captured: Some(model.to_owned()),
                ..fx.outcome(wild, None, 1)
            };
            fx.router.observe(flight, outcome);
        }
        fx.view.flush().await;
        tokio::time::sleep(Duration::from_millis(1_100)).await;

        let mut third = ask(wild);
        third.group.captured = Some("gpt-5".to_owned());
        assert!(matches!(
            fx.route(&third).await.unwrap_err(),
            RouterError::Unavailable(Unavailable { status: 429, .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn attempts_in_flight_count_against_the_rpm_capacity() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("capacity", Default::default());
        let capped = w.deployment_with(g, "openai", |row| row.rpm = Some(1));
        let open = w.deployment(g, "openai");
        let fx = w.start("router_in_flight_capacity").await;

        let held = fx.flight(g, capped).await;

        for _ in 0..3 {
            assert_eq!(fx.chosen(g).await, open);
        }
        drop(held);
        assert!(
            [capped, open].contains(&fx.chosen(g).await),
            "capacity is free again"
        );
    })
    .await;
}
