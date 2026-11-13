//! Continuity domains (plan Task 16; design §8.3, ADR-024): replayable state keeps routing in
//! the deployments that can accept it, and waits, strips or fails when they are cooling.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join;
use litellm_app::router::{AttemptOutcome, RouterError};
use litellm_domain::router::ContinuityDomain;
use litellm_domain::router::continuity::ContinuityPolicy;
use litellm_domain::router::health::HealthState;
use litellm_domain::router::timeouts::RequestBudget;
use litellm_ports::provider::Protocol;

use super::fixture::{FixedClock, World, ask, routing, within};
use crate::support::bounded;

#[tokio::test]
async fn encrypted_reasoning_stays_on_credential() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 5, 999];
        let (bound, other) = (w.stored_credential(), w.stored_credential());
        let g = w.group("gpt", Default::default());
        let first = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        let second = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        w.deployment_with(g, "openai", |row| {
            row.credential_id = Some(other);
            row.weight = 1000;
        });
        let fx = w.start("router_continuity_credential").await;

        let mut request = ask(g);
        request.continuity = Some(ContinuityDomain::Credential(bound));
        let mut chosen = BTreeSet::new();
        for _ in 0..4 {
            chosen.insert(fx.route(&request).await.unwrap().deployment.id);
        }

        assert_eq!(chosen, BTreeSet::from([first, second]));
    })
    .await;
}

#[tokio::test]
async fn thinking_signature_stays_in_provider_family() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("claude", Default::default());
        w.deployment_with(g, "openai", |row| row.weight = 1000);
        let anthropic = w.deployment(g, "anthropic");
        let fx = w.start("router_continuity_family").await;

        let mut request = ask(g);
        request.continuity = Some(ContinuityDomain::ProviderFamily("anthropic".to_owned()));

        assert_eq!(fx.route(&request).await.unwrap().deployment.id, anthropic);
    })
    .await;
}

#[tokio::test]
async fn continuity_wait_then_fail_409() {
    bounded(async {
        let mut w = World::new();
        let bound = w.stored_credential();
        let g = w.group("gpt", Default::default());
        let domain = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        w.deployment(g, "openai");
        let fx = w.start("router_continuity_fail").await;
        fx.cool(domain, 30_000).await;

        let mut request = ask(g);
        request.budget = within(200);
        request.continuity = Some(ContinuityDomain::Credential(bound));

        assert_eq!(
            fx.route(&request).await.unwrap_err(),
            RouterError::PinnedTargetUnavailable
        );
    })
    .await;
}

#[tokio::test]
async fn continuity_strip_routes_normally() {
    bounded(async {
        let mut w = World::new();
        let bound = w.stored_credential();
        let g = w.group(
            "gpt",
            routing(|r| r.continuity_unavailable = ContinuityPolicy::Strip),
        );
        let domain = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        let outside = w.deployment(g, "openai");
        let fx = w.start("router_continuity_strip").await;
        fx.cool(domain, 30_000).await;

        let mut request = ask(g);
        request.budget = within(200);
        request.continuity = Some(ContinuityDomain::Credential(bound));
        let decision = fx.route(&request).await.unwrap();

        assert_eq!(decision.deployment.id, outside);
        assert!(decision.continuity_stripped);
        assert!(!fx.route(&ask(g)).await.unwrap().continuity_stripped);
    })
    .await;
}

#[tokio::test]
async fn a_wait_that_does_not_fit_the_budget_follows_the_policy() {
    bounded(async {
        for (policy, case) in [
            (ContinuityPolicy::Fail, "router_continuity_nofit_fail"),
            (ContinuityPolicy::Strip, "router_continuity_nofit_strip"),
        ] {
            let mut w = World::new();
            let clock = FixedClock::at_ms(1_800_000_000_000);
            w.clock = clock.clone();
            let bound = w.stored_credential();
            let g = w.group("gpt", routing(|r| r.continuity_unavailable = policy));
            let domain = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
            let outside = w.deployment(g, "openai");
            let fx = w.start(case).await;
            fx.cool(domain, 60_000).await;
            let HealthState::CoolingDown { until_ms } = fx.state(domain).await else {
                panic!("expected a cooldown");
            };
            let now_ms = until_ms - 5;
            clock.set_ms(i64::try_from(now_ms).unwrap());

            let mut request = ask(g);
            request.budget = RequestBudget {
                deadline_ms: now_ms + 30,
            };
            request.continuity = Some(ContinuityDomain::Credential(bound));
            let routed = fx.route(&request).await;

            match policy {
                ContinuityPolicy::Fail => {
                    assert_eq!(routed.unwrap_err(), RouterError::PinnedTargetUnavailable);
                }
                ContinuityPolicy::Strip => {
                    let decision = routed.unwrap();
                    assert_eq!(decision.deployment.id, outside);
                    assert!(decision.continuity_stripped);
                }
            }
        }
    })
    .await;
}

#[tokio::test]
async fn continuity_waits_for_recovery_within_budget() {
    bounded(async {
        let mut w = World::new();
        let bound = w.stored_credential();
        let g = w.group("gpt", Default::default());
        let domain = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        w.deployment(g, "openai");
        let fx = w.start("router_continuity_wait").await;
        fx.cool(domain, 300).await;

        let mut request = ask(g);
        request.continuity = Some(ContinuityDomain::Credential(bound));
        request.budget = within(5_000);
        let started = Instant::now();
        let decision = fx.route(&request).await.unwrap();

        assert!(started.elapsed() >= Duration::from_millis(150));
        assert_eq!(decision.deployment.id, domain);
        assert!(decision.probe);
    })
    .await;
}

#[tokio::test]
async fn continuity_loser_waits_for_the_probe_to_settle() {
    bounded(async {
        let mut w = World::new();
        let bound = w.stored_credential();
        let g = w.group("gpt", Default::default());
        let domain = w.deployment_with(g, "openai", |row| row.credential_id = Some(bound));
        w.deployment(g, "openai");
        let fx = Arc::new(w.start("router_continuity_loser").await);
        fx.cool(domain, 100).await;
        tokio::time::sleep(Duration::from_millis(300)).await;

        let mut request = ask(g);
        request.continuity = Some(ContinuityDomain::Credential(bound));
        request.budget = within(10_000);
        let (winner_view, loser_view) = (Arc::clone(&fx), Arc::clone(&fx));
        let (first, second) = (request.clone(), request.clone());
        let winner = async move {
            let won = winner_view.route(&first).await.unwrap();
            tokio::time::sleep(Duration::from_millis(400)).await;
            let outcome = AttemptOutcome {
                probe: true,
                ..winner_view.outcome(g, None, 5)
            };
            let (probe, id) = (won.probe, won.deployment.id);
            winner_view.router.observe(won.in_flight, outcome);
            winner_view.view.flush().await;
            (probe, id)
        };
        let loser = async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            loser_view.route(&second).await.unwrap()
        };
        let ((won_probe, won_id), lost) = join(winner, loser).await;

        assert!(won_probe);
        assert_eq!(won_id, domain);
        assert!(!lost.probe);
        assert_eq!(lost.deployment.id, domain);
    })
    .await;
}

#[tokio::test]
async fn claude_on_bedrock_and_vertex_shares_the_anthropic_signature_family() {
    bounded(async {
        let mut w = World::new();
        w.providers.push(("bedrock", vec![Protocol::Messages]));
        w.providers.push(("vertex_ai", vec![Protocol::Messages]));
        w.draws = vec![0, 1, 2, 3, 4, 5];
        let g = w.group("claude", Default::default());
        let direct = w.deployment(g, "anthropic");
        let bedrock = w.deployment_with(g, "bedrock", |row| {
            row.upstream_model = "anthropic.claude-3-5-sonnet".to_owned();
        });
        let vertex = w.deployment_with(g, "vertex_ai", |row| {
            row.params
                .provider
                .insert("publisher".to_owned(), "Anthropic".to_owned());
        });
        w.deployment_with(g, "bedrock", |row| {
            row.upstream_model = "meta.llama3".to_owned();
            row.weight = 1000;
        });
        w.deployment_with(g, "vertex_ai", |row| {
            row.upstream_model = "gemini-pro".to_owned();
            row.weight = 1000;
        });
        let wild = w.wildcard_group("bedrock/*", Default::default());
        let captured = w.deployment_with(wild, "bedrock", |row| {
            row.upstream_model = "{capture}".to_owned();
        });
        let fx = w.start("router_signature_family").await;

        let mut request = ask(g);
        request.continuity = Some(ContinuityDomain::ProviderFamily("anthropic".to_owned()));
        let mut chosen = BTreeSet::new();
        for _ in 0..6 {
            chosen.insert(fx.route(&request).await.unwrap().deployment.id);
        }
        assert_eq!(chosen, BTreeSet::from([direct, bedrock, vertex]));

        let mut wildcard = ask(wild);
        wildcard.group.captured = Some("claude-sonnet".to_owned());
        wildcard.continuity = Some(ContinuityDomain::ProviderFamily("anthropic".to_owned()));
        assert_eq!(fx.route(&wildcard).await.unwrap().deployment.id, captured);
        wildcard.group.captured = Some("llama".to_owned());
        assert_eq!(
            fx.route(&wildcard).await.unwrap_err(),
            RouterError::PinnedTargetUnavailable
        );
    })
    .await;
}
