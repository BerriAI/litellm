//! Fallback targets (plan Task 16; design §6.3, §8.3): classified chains, re-authorization of
//! every target, wildcard captures, and the switch away from an all-cooling group.

use litellm_app::router::RouterError;
use litellm_domain::admission::models::{ResolvedModel, WildcardPolicy};
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::unavailable::Unavailable;
use ulid::Ulid;

use super::fixture::{World, ask, gid, routing};
use crate::support::{bounded, capture_logs};

fn exact(group: ModelGroupId) -> ResolvedModel {
    ResolvedModel {
        group,
        captured: None,
    }
}

#[tokio::test]
async fn fallback_target_without_grant_is_skipped() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let mut w = World::new();
        let granted = w.group("granted", Default::default());
        let ungranted = w.ungranted_group("ungranted", Default::default());
        let broken = w.unavailable_group("broken");
        let foreign = w.private_group(Some(OrgId::new(Ulid::new())), "foreign");
        let missing = gid();
        let source = w.group(
            "source",
            routing(|r| {
                r.fallbacks.generic = vec![ungranted, granted, broken, foreign, missing];
            }),
        );
        let fx = w.start("router_fallback_authorization").await;

        let targets = fx.router.fallback_targets(
            &fx.principal,
            source,
            UpstreamErrorClass::Server,
            None,
            &[],
        );

        assert_eq!(targets, vec![exact(granted)]);
        let text = logs.text();
        assert_eq!(text.matches("fallback target skipped").count(), 4, "{text}");
        assert!(
            text.contains("NotAuthorized") && text.contains("Unavailable"),
            "{text}"
        );
    })
    .await;
}

#[tokio::test]
async fn fallback_classified_chain_first() {
    bounded(async {
        let mut w = World::new();
        let generic = w.group("generic", Default::default());
        let window = w.group("window", Default::default());
        let policy = w.group("policy", Default::default());
        let requested = w.group("requested", Default::default());
        let source = w.group(
            "source",
            routing(|r| {
                r.fallbacks.generic = vec![generic];
                r.fallbacks.context_window = vec![window];
                r.fallbacks.content_policy = vec![policy];
            }),
        );
        let lonely = w.group("lonely", Default::default());
        let fx = w.start("router_fallback_classified").await;
        let targets = |from, class, request: &[ModelGroupId]| {
            fx.router
                .fallback_targets(&fx.principal, from, class, None, request)
        };

        assert_eq!(
            targets(source, UpstreamErrorClass::ContextWindow, &[]),
            vec![exact(window)]
        );
        assert_eq!(
            targets(source, UpstreamErrorClass::ContentPolicy, &[]),
            vec![exact(policy)]
        );
        assert_eq!(
            targets(source, UpstreamErrorClass::RateLimited, &[]),
            vec![exact(generic)]
        );
        assert_eq!(
            targets(source, UpstreamErrorClass::BadRequest, &[]),
            Vec::new()
        );
        assert_eq!(
            targets(source, UpstreamErrorClass::Timeout, &[requested, source]),
            vec![exact(requested)]
        );
        assert_eq!(
            targets(source, UpstreamErrorClass::ContextWindow, &[requested]),
            vec![exact(window)]
        );
        assert_eq!(targets(lonely, UpstreamErrorClass::Server, &[]), Vec::new());
        assert_eq!(
            targets(gid(), UpstreamErrorClass::Server, &[requested]),
            vec![exact(requested)]
        );
    })
    .await;
}

#[tokio::test]
async fn wildcard_fallback_requires_matching_capture() {
    bounded(async {
        let mut w = World::new();
        let wildcard = w.wildcard_group(
            "gpt/*",
            WildcardPolicy {
                allow: vec!["gpt-*".to_owned()],
                ..WildcardPolicy::default()
            },
        );
        let exact_target = w.group("exact", Default::default());
        let source = w.group(
            "source",
            routing(|r| r.fallbacks.generic = vec![wildcard, exact_target]),
        );
        let fx = w.start("router_fallback_wildcard").await;
        let targets = |captured| {
            fx.router.fallback_targets(
                &fx.principal,
                source,
                UpstreamErrorClass::Server,
                captured,
                &[],
            )
        };

        assert_eq!(
            targets(Some("gpt-4o")),
            vec![
                ResolvedModel {
                    group: wildcard,
                    captured: Some("gpt-4o".to_owned())
                },
                exact(exact_target)
            ]
        );
        assert_eq!(targets(Some("llama")), vec![exact(exact_target)]);
        assert_eq!(targets(None), vec![exact(exact_target)]);
    })
    .await;
}

#[tokio::test]
async fn all_cooling_with_fallback_switches() {
    bounded(async {
        let mut w = World::new();
        let backup = w.group("backup", Default::default());
        let backup_deployment = w.deployment(backup, "openai");
        let primary = w.group("primary", routing(|r| r.fallbacks.generic = vec![backup]));
        let only = w.deployment(primary, "openai");
        let fx = w.start("router_fallback_switch").await;
        fx.cool(only, 30_000).await;

        let RouterError::Unavailable(Unavailable { status: 429, .. }) =
            fx.route(&ask(primary)).await.unwrap_err()
        else {
            panic!("the cooling group must be rate limited");
        };
        let next = fx.router.fallback_targets(
            &fx.principal,
            primary,
            UpstreamErrorClass::RateLimited,
            None,
            &[],
        );

        assert_eq!(next, vec![exact(backup)]);
        assert_eq!(fx.chosen(backup).await, backup_deployment);
    })
    .await;
}
