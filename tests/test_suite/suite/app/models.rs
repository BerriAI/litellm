//! `app::inference::models` (plan Task 25, design §8.4.2.4, §8.11): the model listing of a
//! principal over real groups, deployments, grants, the active catalog and the discovered models
//! the discovery job stored, read through the real authenticator.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_app::SystemClock;
use litellm_app::auth::{Credentials, Principal, RequestContext};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::models::{Model, Models};
use litellm_domain::admission::models::{
    Discover, ModelGroupKind, UnknownModelPolicy, WildcardPolicy,
};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::{Price, When};
use litellm_domain::ids::{DeploymentId, InstanceId};
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::models::DiscoveryRepo;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Api, Rig, STUB, closed_base, public_base};
use crate::support::bounded;

const JOB: JobName = JobName("model_discovery");
const LISTED: &str = "gpt-4o";
const UNLISTED: &str = "zz-unlisted-model";

async fn principal(rig: &Rig) -> Arc<Principal> {
    let services = rig.services();
    let auth: &Api = &services.auth;
    auth.authenticate_inference(
        Some(&Credentials::Bearer(rig.key_secret().clone())),
        &RequestContext {
            peer: [127, 0, 0, 1].into(),
            client_ip: [127, 0, 0, 1].into(),
            method: "GET".to_owned(),
            route: "/v1/models".to_owned(),
            trusted_peer: false,
            identity_headers: std::collections::BTreeMap::new(),
            webhook_headers: std::collections::BTreeMap::new(),
        },
    )
    .await
    .unwrap()
}

fn models(rig: &Rig) -> Models<PgDiscoveryRepo> {
    Models::new(
        rig.services().snapshot.clone(),
        Arc::new(PgDiscoveryRepo::new(rig.pools())),
        Arc::new(SystemClock),
    )
}

fn ids(list: &[Model]) -> BTreeSet<String> {
    list.iter().map(|model| model.id.clone()).collect()
}

fn names(wanted: &[&str]) -> BTreeSet<String> {
    wanted.iter().map(|name| (*name).to_owned()).collect()
}

/// Groups of every kind of access: granted and narrowed in by the key, narrowed out by the key,
/// not granted, private to the key's organization, private to another one.
async fn access_world(case: &str) -> Rig {
    let mut rig = Rig::open(
        case,
        Setup {
            key_models: vec!["visible".to_owned(), "mine".to_owned()],
            ..Setup::default()
        },
    )
    .await;
    let visible = rig
        .group("visible", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let narrowed = rig
        .group("narrowed", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let ungranted = rig.ungranted_group("ungranted").await;
    let org = rig.org();
    let mine = rig.private_group(org, "mine").await;
    let other = rig.other_org().await;
    let foreign = rig.private_group(other, "foreign").await;
    for group in [visible, narrowed, ungranted, mine, foreign] {
        let base = if [mine, foreign].contains(&group) {
            public_base()
        } else {
            closed_base()
        };
        rig.deployment(group, STUB, base, LISTED).await;
    }
    rig.bump_org(org).await;
    rig.publish().await;
    rig
}

#[tokio::test]
async fn lists_only_accessible_groups() {
    bounded(async {
        let rig = access_world("models_accessible").await;
        let p = principal(&rig).await;

        let list = models(&rig).list(&p, false).await.unwrap();
        assert_eq!(list.object, "list");
        assert_eq!(
            ids(&list.data),
            names(&["visible", "mine"]),
            "the key's own organization's private groups and the granted global ones, narrowed by the key"
        );
        assert!(
            list.data.iter().all(|model| model.x_litellm.mode.is_some()),
            "a private group's facts come from its own organization's deployments too"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn hidden_groups_are_not_found() {
    bounded(async {
        let rig = access_world("models_hidden").await;
        let p = principal(&rig).await;
        let service = models(&rig);

        for hidden in ["narrowed", "ungranted", "foreign", "no-such-model"] {
            assert!(
                matches!(
                    service.get(&p, hidden, false).await,
                    Err(AppError::ModelNotFound)
                ),
                "{hidden} does not exist for this key"
            );
        }
        assert_eq!(service.get(&p, "mine", false).await.unwrap().id, "mine");
        rig.close().await;
    })
    .await;
}

async fn record(rig: &Rig, deployment: DeploymentId, found: &[&str]) {
    let pool = rig.pools().admin();
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        JOB.0,
        1_i64
    )
    .execute(pool)
    .await
    .unwrap();
    let lease = LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(1),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    };
    let found: Vec<String> = found.iter().map(|name| (*name).to_owned()).collect();
    PgDiscoveryRepo::new(rig.pools())
        .record(&lease, deployment, &found)
        .await
        .unwrap();
}

fn wildcard(discover: Discover, policy: UnknownModelPolicy, allow: &[&str]) -> WildcardPolicy {
    WildcardPolicy {
        allow: allow.iter().map(|entry| (*entry).to_owned()).collect(),
        deny: Vec::new(),
        unknown_model_policy: policy,
        discover,
    }
}

#[tokio::test]
async fn wildcard_expansion() {
    bounded(async {
        let mut rig = Rig::open("models_wildcard", Setup::default()).await;
        let groups = [
            (
                "openai/*",
                wildcard(Discover::Both, UnknownModelPolicy::CatalogOnly, &[]),
            ),
            (
                "oa-open/*",
                wildcard(
                    Discover::ProviderApi,
                    UnknownModelPolicy::AllowUnpriced,
                    &[],
                ),
            ),
            (
                "oa-api/*",
                wildcard(Discover::ProviderApi, UnknownModelPolicy::CatalogOnly, &[]),
            ),
            (
                "oa-allow/*",
                wildcard(
                    Discover::Catalog,
                    UnknownModelPolicy::CatalogOnly,
                    &[LISTED],
                ),
            ),
        ];
        for (pattern, policy) in groups {
            let group = rig.wildcard(pattern, policy).await;
            let deployment = rig
                .deployment(group, "openai", closed_base(), "{capture}")
                .await;
            record(&rig, deployment, &[LISTED, UNLISTED]).await;
        }
        rig.publish().await;
        let p = principal(&rig).await;
        let service = models(&rig);

        let list = service.list(&p, false).await.unwrap().data;
        let under = |prefix: &str| -> BTreeSet<String> {
            ids(&list)
                .into_iter()
                .filter(|id| id.starts_with(prefix))
                .collect()
        };
        assert!(
            list.iter().all(|model| !model.id.contains('*')),
            "a pattern is never listed"
        );
        let both = under("openai/");
        assert!(both.contains(&format!("openai/{LISTED}")));
        assert!(
            !both.contains(&format!("openai/{UNLISTED}")),
            "catalog_only drops a discovered model the catalog does not know"
        );
        assert_eq!(
            under("oa-open/"),
            names(&[&format!("oa-open/{LISTED}"), &format!("oa-open/{UNLISTED}")]),
            "provider_api lists what discovery stored, and allow_unpriced keeps the unpriced one"
        );
        assert_eq!(under("oa-api/"), names(&[&format!("oa-api/{LISTED}")]));
        assert_eq!(
            under("oa-allow/"),
            names(&[&format!("oa-allow/{LISTED}")]),
            "allow filters the catalog's models"
        );

        let listed = service
            .get(&p, &format!("openai/{LISTED}"), false)
            .await
            .unwrap();
        assert_eq!(listed.id, format!("openai/{LISTED}"));
        assert!(
            matches!(
                service.get(&p, &format!("openai/{UNLISTED}"), false).await,
                Err(AppError::ModelNotFound)
            ),
            "a model catalog_only would not serve does not exist"
        );
        assert!(
            service
                .get(&p, &format!("oa-open/{UNLISTED}"), false)
                .await
                .is_ok()
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn x_litellm_fields_from_catalog() {
    bounded(async {
        let mut rig = Rig::open("models_x_litellm", Setup::default()).await;
        let group = rig
            .group("alpha", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(group, STUB, closed_base(), LISTED).await;
        let bare = rig
            .group("bare", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(bare, STUB, closed_base(), UNLISTED).await;
        rig.publish().await;
        let p = principal(&rig).await;
        let service = models(&rig);
        let snapshot = rig.services().snapshot.load();
        let entry = snapshot.catalog.as_deref().unwrap().entry(LISTED).unwrap();
        let per_mtok = |meter: Meter| {
            entry
                .lowered
                .prices
                .get(&Price::online(meter, When::default()))
                .map(|price| price.per_unit() * Decimal::from(1_000_000))
        };

        let model = service.get(&p, "alpha", false).await.unwrap();
        let facts = &model.x_litellm;
        assert_eq!(facts.mode, entry.capabilities.mode);
        assert_eq!(facts.max_input_tokens, entry.capabilities.max_input_tokens);
        assert_eq!(
            facts.max_output_tokens,
            entry.capabilities.max_output_tokens
        );
        assert_eq!(
            facts.input_cost_per_mtok,
            per_mtok(Meter::Input(InputUnit::Token(TokenKind::Text)))
        );
        assert_eq!(
            facts.output_cost_per_mtok,
            per_mtok(Meter::Output(OutputUnit::Token(TokenKind::Text)))
        );
        assert_eq!(
            facts.capabilities.iter().cloned().collect::<BTreeSet<_>>(),
            entry.capabilities.supports
        );
        assert_eq!(
            facts
                .unsupported_capabilities
                .iter()
                .cloned()
                .collect::<BTreeSet<_>>(),
            entry.capabilities.unsupported,
            "a flag the catalog sets to false is listed apart from the unknown ones"
        );
        assert!(
            facts.input_cost_per_mtok.is_some(),
            "the active catalog prices the model"
        );
        assert!(model.model_info.is_none());

        let full = service.get(&p, "alpha", true).await.unwrap();
        let info = full.model_info.unwrap();
        assert_eq!(info.provider, entry.capabilities.provider);
        assert_eq!(info.max_input_tokens, entry.capabilities.max_input_tokens);
        assert!(!info.prices.is_empty());

        let unknown = service.get(&p, "bare", false).await.unwrap().x_litellm;
        assert!(
            unknown.mode.is_none()
                && unknown.input_cost_per_mtok.is_none()
                && unknown.capabilities.is_empty(),
            "a model the catalog does not know has no facts, not invented ones"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn listed_wildcard_models_are_requestable() {
    bounded(async {
        let mut rig = Rig::open("models_requestable", Setup::default()).await;
        let group = rig
            .wildcard(
                "mx/*",
                wildcard(Discover::Catalog, UnknownModelPolicy::CatalogOnly, &[]),
            )
            .await;
        rig.deployment(group, "mistral", closed_base(), "{capture}")
            .await;
        rig.publish().await;
        let p = principal(&rig).await;
        let service = models(&rig);

        let snapshot = rig.services().snapshot.load();
        let catalog = snapshot.catalog.as_deref().unwrap();
        assert!(
            catalog.entry("mistral-small-latest").is_none()
                && catalog.entry("mistral/mistral-small-latest").is_some(),
            "the catalog spells this model only behind its provider"
        );
        let listed = service.list(&p, false).await.unwrap().data;
        let id = "mx/mistral-small-latest";
        assert!(ids(&listed).contains(id));
        assert!(service.get(&p, id, false).await.is_ok());
        let served = rig.call(crate::app::inference::rig::chat(id), &[]).await;
        assert!(
            !matches!(served, Err(AppError::ModelNotFound)),
            "a listed model is a model the pipeline accepts: {served:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_smart_router_group_is_listed_by_its_own_name() {
    bounded(async {
        let mut rig = Rig::open(
            "models_smart_router",
            Setup {
                key_models: vec!["auto".to_owned()],
                ..Setup::default()
            },
        )
        .await;
        rig.smart_router_group("auto").await;
        rig.publish().await;
        let p = principal(&rig).await;

        let list = models(&rig).list(&p, false).await.unwrap();

        assert_eq!(ids(&list.data), names(&["auto"]));
        rig.close().await;
    })
    .await;
}
