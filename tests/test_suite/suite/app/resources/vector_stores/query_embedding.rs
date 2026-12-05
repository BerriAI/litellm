//! The query embedding of a store searched by vector (user ruling 2026-12-04 #24, design §8.18.3
//! C table): the gateway embeds the query with the model the store's deployment declares, as a
//! call of the caller that is admitted and settled as a child of the search, and hands the
//! provider the vector. An unpriced or forbidden embedding model, or a store that declares none,
//! is refused before anything is admitted.
//!
//! D2 exception (plan Global Constraints): the store provider is the typed `StubStores` and the
//! embedding model the rig's typed `StubEmbeddings`; admission, billing and the managed stores
//! run for real against PostgreSQL.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::resources::vector_store_api::VectorStoreResources;
use litellm_app::resources::vector_stores::{
    VectorStoreFilesEndpoint, VectorStores, VectorStoresEndpoint,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::TeamId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::provider::{PARAM_EMBEDDING_MODEL, UpstreamError};
use litellm_protocol::vector_stores::VectorStore;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::json;

use super::{Vs, create_req, locked, search_req, vs_world};
use crate::app::inference::rig::{Api, STUB_EMBED, STUB_RESPONSES, closed_base};
use crate::support::bounded;

/// The embedding group the caller may use, priced by the catalog.
const EMBEDDER: &str = "query-embedder";
/// An embedding group the caller may use whose upstream model the catalog does not price.
const UNPRICED_EMBEDDER: &str = "unpriced-embedder";
/// An embedding group the caller's organization is not granted.
const HIDDEN_EMBEDDER: &str = "hidden-embedder";
const STORE_GROUP: &str = "seam-store";

struct Seam {
    v: Vs,
    resources: VectorStoreResources<Api>,
    owner: Arc<Principal>,
    store: VectorStore,
}

/// A store of the owner's team on a deployment that declares `declared` as its embedding model
/// (none when `None`), searched by vector, next to the three embedding groups.
async fn seam_world(case: &str, declared: Option<&str>) -> Seam {
    let mut v = vs_world(case, 1, false).await;
    v.stub.by_vector.store(true, Ordering::SeqCst);
    let rig = &v.w.rig;
    let embedder = rig
        .group(EMBEDDER, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    rig.deployment(
        embedder,
        STUB_EMBED,
        closed_base(),
        "text-embedding-3-small",
    )
    .await;
    let unpriced = rig
        .group(
            UNPRICED_EMBEDDER,
            ModelGroupKind::Exact,
            GroupPolicy::default(),
        )
        .await;
    rig.deployment(
        unpriced,
        STUB_EMBED,
        closed_base(),
        "no-such-embedding-model",
    )
    .await;
    let hidden = rig.ungranted_group(HIDDEN_EMBEDDER).await;
    rig.deployment(hidden, STUB_EMBED, closed_base(), "text-embedding-3-small")
        .await;
    let group = rig
        .group(STORE_GROUP, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let params = DeploymentParams {
        provider: declared
            .map(|model| BTreeMap::from([(PARAM_EMBEDDING_MODEL.to_owned(), model.to_owned())]))
            .unwrap_or_default(),
        ..DeploymentParams::default()
    };
    rig.deployment_with(group, STUB_RESPONSES, closed_base(), "gpt-4o", &params)
        .await;
    v.w.rig.publish().await;
    v.w.rig
        .publish_price_override("gpt-4o", "input_cost_per_query", json!(0.01))
        .await;
    let owner = v.w.owner().await;
    let store =
        v.vs.create(&owner, vec![group], create_req("indexed", &[]))
            .await
            .unwrap();
    let resources = VectorStoreResources::with_stores(
        Arc::clone(&v.w.rig.svc),
        VectorStores::new(
            Arc::clone(&v.w.rig.svc.resources),
            Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream))),
            Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream))),
            Arc::clone(&v.upstream),
            None,
        ),
    );
    Seam {
        v,
        resources,
        owner,
        store,
    }
}

/// The billing operations of `team` in admission order.
struct Op {
    id: uuid::Uuid,
    origin: String,
    resource_kind: String,
    parent: Option<uuid::Uuid>,
    state: String,
    settled: Option<Decimal>,
}

async fn team_ops(v: &Vs, team: TeamId) -> Vec<Op> {
    sqlx::query!(
        r#"SELECT id, origin, resource_kind, parent_operation_id, state, settled_amount
             FROM billing_operations WHERE team_id = $1 ORDER BY created_at, id"#,
        to_uuid(team.ulid())
    )
    .fetch_all(v.w.rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| Op {
        id: row.id,
        origin: row.origin,
        resource_kind: row.resource_kind,
        parent: row.parent_operation_id,
        state: row.state,
        settled: row.settled_amount,
    })
    .collect()
}

#[tokio::test]
async fn a_search_by_vector_embeds_the_query_as_a_settled_child_and_sends_the_vector() {
    bounded(async {
        let s = seam_world("vs_seam_embeds", Some(EMBEDDER)).await;
        s.resources
            .search(&s.owner, &s.store.id, search_req(json!("7")))
            .await
            .unwrap();

        let sent = locked(&s.v.stub.vector_searches).clone();
        assert_eq!(sent.len(), 1, "the store is searched once, by vector");
        assert_eq!(
            sent[0].1.vector,
            vec![7.0_f32],
            "the vector the model returned"
        );
        assert_eq!(sent[0].1.text, "7");
        assert!(
            locked(&s.v.stub.searches).is_empty(),
            "a store searched by vector is never handed the bare query"
        );
        let seen = locked(&s.v.w.rig.stub_embed.seen).clone();
        assert_eq!(
            seen,
            vec![vec!["7".to_owned()]],
            "the query text is embedded"
        );

        let ops = team_ops(&s.v, s.owner.team).await;
        assert_eq!(ops.len(), 2, "the search and its query embedding");
        let (search, embedding) = (&ops[0], &ops[1]);
        assert_eq!(search.resource_kind, "vector_store");
        assert_eq!(search.origin, "user");
        assert_eq!(
            embedding.origin, "rag_subcall",
            "an embedding is never a user request"
        );
        assert_eq!(
            embedding.parent,
            Some(search.id),
            "the embedding names the search as its parent"
        );
        assert_eq!(embedding.state, "settled");
        assert!(
            embedding
                .settled
                .is_some_and(|amount| amount > Decimal::ZERO),
            "the embedding is charged to the caller, never at zero: {:?}",
            embedding.settled
        );
        assert_eq!(search.state, "settled");
        s.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_unpriced_embedding_model_is_refused_before_admission_and_nothing_is_called() {
    bounded(async {
        let s = seam_world("vs_seam_unpriced", Some(UNPRICED_EMBEDDER)).await;
        let refused = s
            .resources
            .search(&s.owner, &s.store.id, search_req(json!("7")))
            .await;
        assert!(
            matches!(
                refused,
                Err(AppError::Admission(AdmissionFailure::Unboundable(_)))
            ),
            "{refused:?}"
        );
        assert!(team_ops(&s.v, s.owner.team).await.is_empty());
        assert_eq!(s.v.w.rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        assert!(locked(&s.v.stub.vector_searches).is_empty());
        s.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_embedding_model_the_caller_may_not_use_is_not_found_and_nothing_is_called() {
    bounded(async {
        let s = seam_world("vs_seam_forbidden", Some(HIDDEN_EMBEDDER)).await;
        let refused = s
            .resources
            .search(&s.owner, &s.store.id, search_req(json!("7")))
            .await;
        assert!(
            matches!(refused, Err(AppError::ModelNotFound)),
            "{refused:?}"
        );
        assert!(team_ops(&s.v, s.owner.team).await.is_empty());
        assert_eq!(s.v.w.rig.stub_embed.calls.load(Ordering::SeqCst), 0);
        assert!(locked(&s.v.stub.vector_searches).is_empty());
        s.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_store_searched_by_vector_without_a_declared_embedding_model_is_refused() {
    bounded(async {
        let s = seam_world("vs_seam_undeclared", None).await;
        let refused = s
            .resources
            .search(&s.owner, &s.store.id, search_req(json!("7")))
            .await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        assert!(team_ops(&s.v, s.owner.team).await.is_empty());
        assert!(locked(&s.v.stub.vector_searches).is_empty());
        s.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_blank_query_is_refused_before_admission() {
    bounded(async {
        let s = seam_world("vs_seam_blank", Some(EMBEDDER)).await;
        let refused = s
            .resources
            .search(&s.owner, &s.store.id, search_req(json!("   ")))
            .await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        assert!(team_ops(&s.v, s.owner.team).await.is_empty());
        assert!(locked(&s.v.stub.vector_searches).is_empty());
        s.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_query_embedding_leaves_the_store_unasked_and_the_search_not_invoked() {
    bounded(async {
        let s = seam_world("vs_seam_embed_fails", Some(EMBEDDER)).await;
        *locked(&s.v.w.rig.stub_embed.fail_on) = Some((
            "9".to_owned(),
            UpstreamError {
                class: UpstreamErrorClass::Server,
                status: Some(500),
                provider_code: None,
                retry_after: None,
                sent: true,
            },
        ));
        let failed = s
            .resources
            .search(&s.owner, &s.store.id, search_req(json!("9")))
            .await;
        assert!(matches!(failed, Err(AppError::Upstream(_))), "{failed:?}");
        assert!(locked(&s.v.stub.vector_searches).is_empty());
        let ops = team_ops(&s.v, s.owner.team).await;
        let search = ops
            .iter()
            .find(|op| op.resource_kind == "vector_store")
            .expect("the search was admitted before the embedding ran");
        assert!(
            matches!(search.state.as_str(), "settled" | "cancelled"),
            "{}",
            search.state
        );
        assert!(
            search.settled.unwrap_or_default().is_zero(),
            "a search the store never saw is not charged: {:?}",
            search.settled
        );
        s.v.close().await;
    })
    .await;
}
