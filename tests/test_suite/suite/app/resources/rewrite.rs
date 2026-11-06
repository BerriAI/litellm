use litellm_domain::ids::DeploymentId;
use litellm_domain::managed::ManagedId;
use litellm_domain::state::managed_resource::{BindingState, MinBindings};
use litellm_ports::provider::ProviderResourceRef;
use serde_json::json;
use ulid::Ulid;

use litellm_app::resources::{ResolvedBinding, ResolvedRef, ResourceRefSet};

use super::{World, provider_id, world};
use crate::support::{bounded, capture_logs};

fn entry(id: &ManagedId, bindings: &[(DeploymentId, &str)]) -> ResolvedRef {
    ResolvedRef {
        id: id.clone(),
        internal_id: Ulid::new(),
        kind: "file".to_owned(),
        bindings: bindings
            .iter()
            .map(|(d, provider)| ResolvedBinding {
                deployment: *d,
                state: BindingState::Active,
                provider: Some(ProviderResourceRef::new(*provider)),
            })
            .collect(),
    }
}

fn two() -> (ManagedId, ManagedId, DeploymentId, DeploymentId) {
    (
        ManagedId::generate("file", Ulid::new()).unwrap(),
        ManagedId::generate("file", Ulid::new()).unwrap(),
        DeploymentId::new(Ulid::new()),
        DeploymentId::new(Ulid::new()),
    )
}

#[test]
fn rewrite_maps_gateway_id_to_provider_id_and_back() {
    let (a, b, d1, d2) = two();
    let set = ResourceRefSet::new(vec![
        entry(&a, &[(d1, "prov-a-1"), (d2, "prov-a-2")]),
        entry(&b, &[(d1, "prov-b-1"), (d2, "prov-b-2")]),
    ]);
    let on1 = set.rewriter_for(d1);
    let on2 = set.rewriter_for(d2);
    assert_eq!(on1.to_provider(a.as_str()).unwrap().expose(), "prov-a-1");
    assert_eq!(on2.to_provider(a.as_str()).unwrap().expose(), "prov-a-2");
    assert_eq!(on1.to_gateway("prov-b-1"), Some(&b));
    assert_eq!(
        on1.to_gateway("prov-b-2"),
        None,
        "another deployment's id is not this deployment's"
    );
    let mut request =
        json!({"file_id": a.as_str(), "nested": {"file_ids": [a.as_str(), b.as_str()]}, "n": 1});
    on1.rewrite_request(&mut request, &["file_id", "file_ids"])
        .unwrap();
    assert_eq!(
        request,
        json!({"file_id": "prov-a-1", "nested": {"file_ids": ["prov-a-1", "prov-b-1"]}, "n": 1})
    );
    let mut response =
        json!({"id": "prov-a-1", "data": [{"file_id": "prov-b-1"}], "note": "prov-a-1"});
    let withheld = on1.rewrite_response(&mut response, &["id", "file_id"]);
    assert_eq!(withheld, 0);
    assert_eq!(
        response,
        json!({"id": a.as_str(), "data": [{"file_id": b.as_str()}], "note": a.as_str()})
    );
}

#[test]
fn client_ids_that_are_not_the_requests_own_never_reach_the_upstream() {
    let (a, _, d1, _) = two();
    let stranger = ManagedId::generate("file", Ulid::new()).unwrap();
    let set = ResourceRefSet::new(vec![entry(&a, &[(d1, "prov-a-1")])]);
    let on1 = set.rewriter_for(d1);
    for client in [stranger.as_str(), "prov-a-1", "file-abc", ""] {
        assert!(on1.to_provider(client).is_err(), "{client}");
        let mut body = json!({"file_id": client});
        assert!(
            on1.rewrite_request(&mut body, &["file_id"]).is_err(),
            "{client}"
        );
        assert_eq!(
            body,
            json!({"file_id": client}),
            "a refused body is not half rewritten into the upstream form"
        );
    }
    let mut mixed = json!({"file_ids": [a.as_str(), stranger.as_str()]});
    assert!(on1.rewrite_request(&mut mixed, &["file_ids"]).is_err());
    let mut typed = json!({"file_id": 7});
    assert!(on1.rewrite_request(&mut typed, &["file_id"]).is_err());
    let elsewhere = set.rewriter_for(DeploymentId::new(Ulid::new()));
    assert!(
        elsewhere.to_provider(a.as_str()).is_err(),
        "no binding on this deployment, no translation"
    );
}

#[test]
fn unknown_provider_id_is_withheld_and_logged() {
    let (a, _, d1, _) = two();
    let set = ResourceRefSet::new(vec![entry(&a, &[(d1, "prov-a-1")])]);
    let on1 = set.rewriter_for(d1);
    let (logs, _guard) = capture_logs();
    let mut response =
        json!({"id": "prov-foreign-9", "ids": ["prov-a-1", "prov-foreign-10"], "other": 1});
    let withheld = on1.rewrite_response(&mut response, &["id", "ids"]);
    assert_eq!(withheld, 2);
    assert_eq!(
        response,
        json!({"id": null, "ids": [a.as_str(), null], "other": 1})
    );
    let text = logs.text();
    assert!(
        text.contains("unknown_provider_resource_id_withheld"),
        "{text}"
    );
    assert!(
        !text.contains("prov-foreign"),
        "the withheld id is not logged: {text}"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrite_over_resolved_resources_maps_each_deployment_to_its_own_copy() {
    bounded(async {
        let w: World = world("res_rewrite_real", 2).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "r").await.unwrap();
        let set = w
            .svc
            .resolve_refs(&[made.record.id.to_string()], &owner)
            .await
            .unwrap();
        for d in &w.deployments {
            let rewriter = set.rewriter_for(*d);
            assert_eq!(
                rewriter
                    .to_provider(made.record.id.as_str())
                    .unwrap()
                    .expose(),
                provider_id(*d, "r")
            );
        }
        w.close().await;
    })
    .await;
}
