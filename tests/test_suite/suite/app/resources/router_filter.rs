use std::collections::BTreeSet;

use litellm_app::resources::{ResolvedBinding, ResolvedRef, ResourceRefSet};
use litellm_domain::ids::DeploymentId;
use litellm_domain::managed::ManagedId;
use litellm_domain::state::managed_resource::BindingState;
use litellm_domain::usage::detail::EndpointFamily;
use ulid::Ulid;

use crate::app::router::fixture::{World, ask};
use crate::support::bounded;

fn resource(bindings: &[(DeploymentId, BindingState)]) -> ResolvedRef {
    ResolvedRef {
        id: ManagedId::generate("file", Ulid::new()).unwrap(),
        internal_id: Ulid::new(),
        kind: "file".to_owned(),
        bindings: bindings
            .iter()
            .map(|(deployment, state)| ResolvedBinding {
                deployment: *deployment,
                state: *state,
                provider: None,
            })
            .collect(),
    }
}

#[tokio::test]
async fn router_only_selects_deployments_with_active_binding() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let g = w.group("files", Default::default());
        let active = w.deployment(g, "openai");
        let creating = w.deployment(g, "openai");
        let failed = w.deployment(g, "openai");
        let deleting = w.deployment(g, "openai");
        w.deployment(g, "openai");
        let fx = w.start("router_resource_binding").await;

        let mut open = ask(g);
        let mut everything = BTreeSet::new();
        for _ in 0..8 {
            everything.insert(fx.route(&open).await.unwrap().deployment.id);
        }
        assert!(
            everything.len() > 1,
            "without references the group is open: {everything:?}"
        );

        open.resources = ResourceRefSet::new(vec![resource(&[
            (active, BindingState::Active),
            (creating, BindingState::Creating),
            (failed, BindingState::Failed),
            (deleting, BindingState::Deleting),
        ])]);
        for _ in 0..8 {
            assert_eq!(fx.route(&open).await.unwrap().deployment.id, active);
        }
    })
    .await;
}

#[tokio::test]
async fn a_deployment_must_hold_every_referenced_resource_and_unknown_state_fails_closed() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2, 3];
        let g = w.group("files", Default::default());
        let both = w.deployment(g, "openai");
        let only_first = w.deployment(g, "openai");
        let neither = w.deployment(g, "openai");
        let fx = w.start("router_resource_all_bound").await;

        let mut two = ask(g);
        two.resources = ResourceRefSet::new(vec![
            resource(&[
                (both, BindingState::Active),
                (only_first, BindingState::Active),
            ]),
            resource(&[(both, BindingState::Active)]),
        ]);
        for _ in 0..4 {
            assert_eq!(fx.route(&two).await.unwrap().deployment.id, both);
        }

        let mut none = ask(g);
        none.resources = ResourceRefSet::new(vec![resource(&[
            (only_first, BindingState::Creating),
            (neither, BindingState::Failed),
            (both, BindingState::Deleted),
        ])]);
        assert!(
            fx.route(&none).await.is_err(),
            "no active binding anywhere: nothing is routed"
        );

        let mut unbound = ask(g);
        unbound.resources = ResourceRefSet::new(vec![resource(&[])]);
        assert!(
            fx.route(&unbound).await.is_err(),
            "a resource without bindings routes nowhere"
        );
    })
    .await;
}

const CATALOG: &str = r#"{
    "chat-model": {"litellm_provider": "openai", "mode": "chat"},
    "embed-model": {"litellm_provider": "openai", "mode": "embedding"},
    "listed-model": {"litellm_provider": "openai", "mode": "chat",
                     "supported_endpoints": ["/v1/embeddings"]}
}"#;

#[tokio::test]
async fn candidate_filter_respects_catalog_mode_and_supported_endpoints() {
    bounded(async {
        let mut w = World::new();
        w.catalog = Some(CATALOG.as_bytes().to_vec());
        w.draws = vec![0, 1, 2, 3, 4, 5];
        let g = w.group("mixed", Default::default());
        let chat = w.deployment_with(g, "openai", |row| {
            row.upstream_model = "chat-model".to_owned()
        });
        let embed = w.deployment_with(g, "openai", |row| {
            row.upstream_model = "embed-model".to_owned()
        });
        let listed = w.deployment_with(g, "openai", |row| {
            row.upstream_model = "listed-model".to_owned()
        });
        let unknown = w.deployment_with(g, "openai", |row| {
            row.upstream_model = "not-in-catalog".to_owned()
        });
        let fx = w.start("router_catalog_family").await;

        let chosen = |family: Option<EndpointFamily>| {
            let fx = &fx;
            async move {
                let mut request = ask(g);
                request.controls.needs.family = family;
                let mut seen = BTreeSet::new();
                for _ in 0..6 {
                    seen.insert(fx.route(&request).await.unwrap().deployment.id);
                }
                seen
            }
        };
        assert_eq!(
            chosen(Some(EndpointFamily::Chat)).await,
            BTreeSet::from([chat, unknown])
        );
        assert_eq!(
            chosen(Some(EndpointFamily::Embeddings)).await,
            BTreeSet::from([embed, listed, unknown])
        );
        let open = chosen(None).await;
        assert!(
            open.contains(&embed),
            "a request without a family is not filtered by the catalog: {open:?}"
        );
    })
    .await;
}
