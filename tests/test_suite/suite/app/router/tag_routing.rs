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
async fn the_regex_fallback_matches_the_user_agent_whatever_the_logging_settings() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let by_agent = w.deployment_with(g, "openai", |row| {
            row.tags = Vec::new();
            row.params.tag_routing.tag_regex = vec!["curl/.*".to_owned()];
        });
        // The router is built with no request log at all, the same as an instance whose request
        // log policy is `none`: the User-Agent travels in the routing question itself.
        let fx = w.start("router_tag_routing_user_agent").await;
        let mut request = ask(g);
        request.tags = vec!["platinum".to_owned()];

        request.user_agent = Some("curl/8.1".to_owned());
        assert_eq!(fx.route(&request).await.unwrap().deployment.id, by_agent);

        request.user_agent = Some("firefox".to_owned());
        assert!(matches!(
            fx.route(&request).await,
            Err(RouterError::NoDeploymentsWithTagRouting)
        ));
        request.user_agent = None;
        assert!(matches!(
            fx.route(&request).await,
            Err(RouterError::NoDeploymentsWithTagRouting)
        ));
    })
    .await;
}
