//! Tag routing through `Router::route` (design §8.24.8): the domain filter in the candidate
//! pipeline, behind authorization.

use litellm_app::router::RouterError;
use litellm_domain::router::tag_filter::TagCfg;

use super::fixture::{World, ask};
use crate::support::bounded;

#[tokio::test]
async fn exclude_and_require_narrow_the_candidates_and_a_miss_without_default_is_named() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let gold = w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let silver = w.deployment_with(g, "openai", |row| row.tags = vec!["silver".to_owned()]);
        let fx = w.start("router_tag_routing_filter").await;

        let mut excluded = ask(g);
        excluded.tags = vec!["!gold".to_owned()];
        assert_eq!(fx.route(&excluded).await.unwrap().deployment.id, silver);

        let mut required = ask(g);
        required.tags = vec!["&gold".to_owned(), "silver".to_owned()];
        assert_eq!(fx.route(&required).await.unwrap().deployment.id, gold);

        let mut missing = ask(g);
        missing.tags = vec!["platinum".to_owned()];
        assert!(matches!(
            fx.route(&missing).await,
            Err(RouterError::NoDeploymentsWithTagRouting)
        ));
    })
    .await;
}

#[tokio::test]
async fn an_unmatched_request_takes_the_default_deployment() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let default = w.deployment_with(g, "openai", |row| row.tags = vec!["default".to_owned()]);
        let fx = w.start("router_tag_routing_default").await;

        let mut request = ask(g);
        request.tags = vec!["platinum".to_owned()];
        assert_eq!(fx.route(&request).await.unwrap().deployment.id, default);
    })
    .await;
}

#[tokio::test]
async fn the_router_switch_sends_an_untagged_request_to_the_default_group() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let default = w.deployment_with(g, "openai", |row| row.tags = vec!["default".to_owned()]);
        let mut fx = w.start("router_tag_routing_switch").await;
        fx.router = fx.router.with_tag_routing(TagCfg {
            router_enabled: true,
            ..TagCfg::default()
        });

        for _ in 0..4 {
            assert_eq!(fx.chosen(g).await, default);
        }
    })
    .await;
}

#[tokio::test]
async fn a_deployment_the_caller_may_not_use_never_widens_the_tag_pool() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        // Another organization's private deployment carries the requested tag.
        w.deployment_with(g, "openai", |row| {
            row.owner_org = Some(litellm_domain::ids::OrgId::new(ulid::Ulid::new()));
            row.tags = vec!["gold".to_owned()];
        });
        let own = w.deployment_with(g, "openai", |row| row.tags = vec!["default".to_owned()]);
        let fx = w.start("router_tag_routing_unauthorized").await;

        let mut request = ask(g);
        request.tags = vec!["gold".to_owned()];
        assert_eq!(fx.route(&request).await.unwrap().deployment.id, own);
    })
    .await;
}

#[tokio::test]
async fn the_regex_fallback_matches_the_user_agent_of_the_request() {
    use std::net::IpAddr;
    use std::sync::Arc;

    use litellm_app::request_log::{PolicyCache, RequestLogHook};
    use litellm_domain::request_log::{AuthFailureDetailLimiter, RouteFamily, Surface};
    use litellm_ports::request_log::{BodyPayload, RequestLogSink};
    use litellm_util::redaction::SecretRedactor;

    struct Sink;
    impl RequestLogSink for Sink {
        fn try_record(
            &self,
            _: litellm_domain::request_log::RequestLogRecord,
            _: Option<BodyPayload>,
        ) {
        }
    }
    struct Clock;
    impl litellm_ports::clock::Clock for Clock {
        fn now(&self) -> jiff::Timestamp {
            jiff::Timestamp::now()
        }
    }
    struct Zero;
    impl litellm_ports::clock::RandomDraw for Zero {
        fn draw(&self) -> u64 {
            0
        }
    }

    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let by_agent = w.deployment_with(g, "openai", |row| {
            row.tags = Vec::new();
            row.params.tag_routing.tag_regex = vec!["curl/.*".to_owned()];
        });
        let fx = w.start("router_tag_routing_user_agent").await;
        let hook = RequestLogHook::new(
            Arc::new(Sink),
            Arc::new(PolicyCache::new()),
            SecretRedactor::new(16).unwrap(),
            AuthFailureDetailLimiter::new(50, 50),
            Arc::new(Zero),
            Arc::new(Clock),
            uuid::Uuid::nil(),
        );
        let context = |agent: &str| {
            hook.begin(
                IpAddr::from([10, 0, 0, 1]),
                Some(agent),
                Surface::Inference,
                RouteFamily::new("chat").unwrap(),
            )
        };
        let mut request = ask(g);
        request.tags = vec!["platinum".to_owned()];

        let matched = context("curl/8.1")
            .scope(async { fx.route(&request).await })
            .await;
        assert_eq!(matched.unwrap().deployment.id, by_agent);

        let other = context("firefox")
            .scope(async { fx.route(&request).await })
            .await;
        assert!(matches!(other, Err(RouterError::NoDeploymentsWithTagRouting)));
        // Outside a logged request there is no User-Agent to match.
        assert!(matches!(
            fx.route(&request).await,
            Err(RouterError::NoDeploymentsWithTagRouting)
        ));
    })
    .await;
}
