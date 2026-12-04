use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::admission::models::{
    Discover, ModelCandidate, ModelGroupKind, Resolution, UnknownModelPolicy, WildcardCandidate,
    WildcardPolicy, resolve_model_group,
};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::cache::CachePolicy;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, RoutingPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::config::{GroupSettings, ModelGroupRow, SnapshotError, SnapshotSource};
use litellm_test_suite::pg::{TestDb, sqlstate, test_pool_sizes};
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::bounded;
use crate::domain::router::policy::{full_deployment_params, full_routing_policy, k8s_endpoint};
use crate::support::capture_logs;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-snapshot-p3".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let source = PgSnapshotSource::new(
        &pools,
        SecretValue::new(db.url()),
        format!("litellm-test-listen-{}", Ulid::new()),
    );
    Harness {
        _db: db,
        pool,
        pools,
        source,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    async fn exact(&self, org: Option<OrgId>, name: &str) -> ModelGroupId {
        ModelFixture::group(
            &self.pool,
            org,
            name,
            ModelGroupKind::Exact,
            &GroupPolicy::default(),
        )
        .await
        .unwrap()
    }

    async fn url_deployment(&self, group: ModelGroupId, upstream_model: &str) -> DeploymentId {
        ModelFixture::deployment(
            &self.pool,
            group,
            "openai",
            &Endpoint::Url {
                base_url: Url::parse("https://api.openai.com/v1").unwrap(),
            },
            upstream_model,
            &DeploymentParams::default(),
        )
        .await
        .unwrap()
    }

    /// A group row whose jsonb columns are written verbatim, bypassing the domain types.
    async fn raw_group(
        &self,
        name: &str,
        kind: &str,
        routing: serde_json::Value,
        cache: serde_json::Value,
        wildcard: Option<serde_json::Value>,
    ) -> ModelGroupId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, name, kind, routing_policy, cache_policy, wildcard) \
             VALUES ($1, $2, $3, $4, $5, $6)",
            to_uuid(id),
            name,
            kind,
            routing,
            cache,
            wildcard
        )
        .execute(&self.pool)
        .await
        .unwrap();
        ModelGroupId::new(id)
    }

    /// A deployment row whose jsonb columns are written verbatim.
    async fn raw_deployment(
        &self,
        group: ModelGroupId,
        owner: Option<OrgId>,
        endpoint: serde_json::Value,
        upstream_model: &str,
        params: serde_json::Value,
    ) -> DeploymentId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, \
             upstream_model, params) VALUES ($1, $2, $3, 'openai', $4, $5, $6)",
            to_uuid(id),
            to_uuid(group.ulid()),
            owner.map(|o| to_uuid(o.ulid())),
            endpoint,
            upstream_model,
            params
        )
        .execute(&self.pool)
        .await
        .unwrap();
        DeploymentId::new(id)
    }
}

fn wildcard_policy() -> WildcardPolicy {
    WildcardPolicy {
        allow: vec!["llama*".to_owned(), "qwen3".to_owned()],
        deny: vec!["llama-guard*".to_owned()],
        unknown_model_policy: UnknownModelPolicy::AllowUnpriced,
        discover: Discover::Both,
    }
}

#[tokio::test]
async fn group_and_deployment_policies_roundtrip() {
    bounded(async {
        let h = harness("snapshot_p3_roundtrip").await;
        let org = h.org("p3").await;
        let policy = GroupPolicy {
            admission: GroupAdmission::default(),
            routing: full_routing_policy(),
            cache: CachePolicy {
                enabled: true,
                ttl_s: std::num::NonZeroU32::new(120).unwrap(),
                ..CachePolicy::default()
            },
            wildcard: Some(wildcard_policy()),
        };
        let wild =
            ModelFixture::group(&h.pool, None, "ollama/*", ModelGroupKind::Wildcard, &policy)
                .await
                .unwrap();
        let private = h.exact(Some(org), "private-gpt").await;
        let k8s = ModelFixture::deployment(
            &h.pool,
            wild,
            "ollama",
            &Endpoint::K8sService(k8s_endpoint()),
            "library/{capture}",
            &full_deployment_params(),
        )
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE deployments SET protocol = 'chat', weight = 0, region = 'eu-west-1', \
             tags = ARRAY['gpu','batch'] WHERE id = $1",
            to_uuid(k8s.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let plain = h.url_deployment(private, "gpt-4o-2024-08-06").await;

        let full = h.source.load_full().await.unwrap();
        assert_eq!(
            full.global.model_groups,
            vec![ModelGroupRow {
                id: wild,
                owner_org: None,
                name: "ollama/*".to_owned(),
                version: 1,
                aliases: Vec::new(),
                kind: ModelGroupKind::Wildcard,
                router_profile_id: None,
                routing_preferences: None,
                settings: Some(GroupSettings {
                    admission: GroupAdmission::default(),
                    routing: policy.routing.clone(),
                    cache: policy.cache,
                    wildcard: Some(wildcard_policy()),
                }),
            }]
        );
        let [d] = full.global.deployments.as_slice() else {
            panic!(
                "one global deployment expected: {:?}",
                full.global.deployments
            )
        };
        assert_eq!(d.id, k8s);
        assert_eq!(d.endpoint, Endpoint::K8sService(k8s_endpoint()));
        assert_eq!(d.upstream_model, "library/{capture}");
        assert_eq!(d.protocol.as_deref(), Some("chat"));
        assert_eq!(d.weight, 0);
        assert_eq!(d.region.as_deref(), Some("eu-west-1"));
        assert_eq!(d.tags, ["gpu", "batch"]);
        assert_eq!(d.params, full_deployment_params());

        let oc = &full.orgs[&org];
        let [g] = oc.model_groups.as_slice() else {
            panic!("one org group expected")
        };
        assert_eq!(
            (g.id, g.kind, &g.settings),
            (
                private,
                ModelGroupKind::Exact,
                &Some(GroupSettings {
                    admission: GroupAdmission::default(),
                    routing: RoutingPolicy::default(),
                    cache: CachePolicy::default(),
                    wildcard: None,
                })
            )
        );
        let [od] = oc.deployments.as_slice() else {
            panic!("one org deployment expected")
        };
        assert_eq!(
            (
                od.id,
                od.weight,
                od.protocol.as_deref(),
                od.region.as_deref()
            ),
            (plain, 1, None, None)
        );
        assert!(od.tags.is_empty());
        assert_eq!(od.params, DeploymentParams::default());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_policy_json_isolates_entry() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let h = harness("snapshot_p3_isolation").await;
        let org = h.org("iso").await;
        let good = h.exact(None, "good").await;
        let good_dep = h.url_deployment(good, "gpt-4o").await;
        let bad_groups = [
            h.raw_group(
                "typo",
                "exact",
                json!({"stratgy": "least_busy"}),
                json!({}),
                None,
            )
            .await,
            h.raw_group(
                "zero-ttl",
                "exact",
                json!({}),
                json!({"enabled": true, "ttl_s": 0}),
                None,
            )
            .await,
            h.raw_group(
                "hedge",
                "exact",
                json!({"fastest_response": {"max_parallel": 1, "hedge_delay_ms": 0}}),
                json!({}),
                None,
            )
            .await,
            h.raw_group(
                "gpt-*",
                "wildcard",
                json!({}),
                json!({}),
                Some(json!({"allow": ["gpt-*-mini"]})),
            )
            .await,
            h.raw_group("star*", "exact", json!({}), json!({}), None)
                .await,
            h.raw_group(
                "openai/gpt-*-x*",
                "wildcard",
                json!({}),
                json!({}),
                Some(json!({})),
            )
            .await,
        ];
        let url = json!({"kind": "url", "base_url": "https://api.openai.com"});
        let private_group = h.exact(Some(org), "private").await;
        let bad_deployments = [
            h.raw_deployment(
                good,
                None,
                json!({"base_url": "https://api.openai.com"}),
                "m",
                json!({}),
            )
            .await,
            h.raw_deployment(
                good,
                None,
                url.clone(),
                "m",
                json!({"forward_headers": ["authorization"]}),
            )
            .await,
            h.raw_deployment(good, None, url.clone(), "{capture}", json!({}))
                .await,
            h.raw_deployment(
                private_group,
                Some(org),
                serde_json::to_value(Endpoint::K8sService(k8s_endpoint())).unwrap(),
                "m",
                json!({}),
            )
            .await,
        ];

        let full = h.source.load_full().await.unwrap();
        let available: Vec<ModelGroupId> = full
            .global
            .model_groups
            .iter()
            .filter(|g| g.settings.is_some())
            .map(|g| g.id)
            .collect();
        assert_eq!(available, [good]);
        let mut placeholders: Vec<(ModelGroupId, &str, ModelGroupKind)> = full
            .global
            .model_groups
            .iter()
            .filter(|g| g.settings.is_none())
            .map(|g| (g.id, g.name.as_str(), g.kind))
            .collect();
        placeholders.sort_by_key(|p| p.0);
        let mut expected: Vec<(ModelGroupId, &str, ModelGroupKind)> = bad_groups
            .iter()
            .zip([
                "typo",
                "zero-ttl",
                "hedge",
                "gpt-*",
                "star*",
                "openai/gpt-*-x*",
            ])
            .zip([
                ModelGroupKind::Exact,
                ModelGroupKind::Exact,
                ModelGroupKind::Exact,
                ModelGroupKind::Wildcard,
                ModelGroupKind::Exact,
                ModelGroupKind::Wildcard,
            ])
            .map(|((id, name), kind)| (*id, name, kind))
            .collect();
        expected.sort_by_key(|p| p.0);
        assert_eq!(placeholders, expected);
        let deployments: Vec<DeploymentId> = full.global.deployments.iter().map(|d| d.id).collect();
        assert_eq!(deployments, [good_dep]);
        assert!(full.orgs[&org].deployments.is_empty());
        assert_eq!(full.orgs[&org].model_groups.len(), 1);

        let text = logs.text();
        let isolated = |id: String| {
            let line = text
                .lines()
                .find(|l| l.contains(&id))
                .unwrap_or_else(|| panic!("no log line for {id} in {text}"));
            assert!(line.contains("ERROR"), "{line}");
            assert!(line.contains("config_entry_isolated"), "{line}");
        };
        bad_groups
            .iter()
            .for_each(|g| isolated(g.ulid().to_string()));
        bad_deployments
            .iter()
            .for_each(|d| isolated(d.ulid().to_string()));

        let partial = h
            .source
            .load_scopes(&[litellm_ports::config::ConfigScope::Global].into())
            .await
            .unwrap();
        let global = partial.global.unwrap();
        assert_eq!(global.model_groups, full.global.model_groups);
        assert_eq!(global.deployments.len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn wildcard_check_constraint() {
    bounded(async {
        let h = harness("snapshot_p3_wildcard_check").await;
        for (kind, wildcard) in [("wildcard", None), ("exact", Some(json!({})))] {
            let err = sqlx::query!(
                "INSERT INTO model_groups (id, name, kind, wildcard) VALUES ($1, $2, $3, $4)",
                to_uuid(Ulid::new()),
                format!("{kind}-*"),
                kind,
                wildcard
            )
            .execute(&h.pool)
            .await
            .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"), "{kind}");
        }
        let err = sqlx::query!(
            "INSERT INTO model_groups (id, name, kind) VALUES ($1, 'x', 'pattern')",
            to_uuid(Ulid::new())
        )
        .execute(&h.pool)
        .await
        .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some("23514"));
        h.close().await;
    })
    .await;
}

async fn insert_spend_event(
    pool: &PgPool,
    kind: &str,
    adjusts: Option<Ulid>,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO spend_events (event_at, event_id, operation_id, request_id, attempt_index, \
         part_index, slot, role, origin, org_id, team_id, resource_kind, resource_id, \
         charge_policy, status, catalog_version_id, overrides_revision, cost, price_missing, \
         detail, cost_breakdown, kind, adjusts_event_id) \
         VALUES (now(), $1, $2, $3, 0, 0, 0, 'primary', 'request', $4, $5, 'model_group', $6, \
         'charge', 'settled', $7, 0, 0, false, '{}', '{}', $8, $9)",
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
        kind,
        adjusts.map(to_uuid)
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn adjustment_requires_adjusted_event() {
    bounded(async {
        let h = harness("snapshot_p3_adjustment").await;
        let original = Ulid::new();
        insert_spend_event(&h.pool, "usage", None).await.unwrap();
        insert_spend_event(&h.pool, "spend_adjustment", Some(original))
            .await
            .unwrap();
        for (kind, adjusts) in [
            ("spend_adjustment", None),
            ("usage", Some(original)),
            ("refund", None),
        ] {
            let err = insert_spend_event(&h.pool, kind, adjusts)
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"), "{kind}");
        }
        let defaults = sqlx::query!(
            r#"SELECT count(*) AS "n!" FROM spend_events
               WHERE kind = 'usage' AND NOT cache_hit AND NOT mock AND routing_decision IS NULL
                 AND requested_group_id IS NULL AND served_group_id IS NULL"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(defaults.n, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_alias_to_wildcard_group_fails_decode() {
    bounded(async {
        let h = harness("snapshot_p3_alias").await;
        let org = h.org("alias").await;
        let team = Ulid::new();
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name, model_aliases) VALUES ($1, $2, 't', $3)",
            to_uuid(team),
            to_uuid(org.ulid()),
            json!({"fast": "gpt-4o", "any": "openai/*"})
        )
        .execute(&h.pool)
        .await
        .unwrap();
        match h.source.load_full().await {
            Err(SnapshotError::Decode { table, id, reason }) => {
                assert_eq!(table, "teams");
                assert_eq!(id, team.to_string());
                assert!(reason.contains("`any`"), "{reason}");
            }
            other => panic!("expected a teams decode error, got {other:?}"),
        }
        sqlx::query!(
            "UPDATE teams SET model_aliases = $2 WHERE id = $1",
            to_uuid(team),
            json!({"fast": "gpt-4o"})
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let full = h.source.load_full().await.unwrap();
        assert_eq!(
            full.orgs[&org].teams[0].model_aliases,
            BTreeMap::from([("fast".to_owned(), "gpt-4o".to_owned())])
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn isolated_group_keeps_its_name_in_resolution() {
    bounded(async {
        let h = harness("snapshot_p3_isolated_name").await;
        let org = h.org("shadow").await;
        h.exact(None, "gpt-4o").await;
        let wildcard = ModelFixture::group(
            &h.pool,
            None,
            "*",
            ModelGroupKind::Wildcard,
            &GroupPolicy {
                wildcard: Some(WildcardPolicy::default()),
                ..GroupPolicy::default()
            },
        )
        .await
        .unwrap();
        let broken_private = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name, cache_policy) \
             VALUES ($1, $2, 'gpt-4o', '{\"ttl_s\": 0}')",
            to_uuid(broken_private),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let broken_global = h
            .raw_group(
                "claude",
                "exact",
                json!({"retry": {"base": 1}}),
                json!({}),
                None,
            )
            .await;

        let full = h.source.load_full().await.unwrap();
        let groups = || {
            full.global
                .model_groups
                .iter()
                .chain(&full.orgs[&org].model_groups)
        };
        let exacts: Vec<ModelCandidate> = groups()
            .filter(|g| g.kind == ModelGroupKind::Exact)
            .map(|g| ModelCandidate {
                id: g.id,
                owner_org: g.owner_org,
                name: g.name.clone(),
                aliases: g.aliases.clone(),
                granted: true,
                available: g.settings.is_some(),
            })
            .collect();
        let wildcards: Vec<WildcardCandidate> = groups()
            .filter(|g| g.kind == ModelGroupKind::Wildcard)
            .map(|g| WildcardCandidate {
                id: g.id,
                owner_org: g.owner_org,
                pattern: g.name.clone(),
                granted: true,
                available: g.settings.is_some(),
                policy: g
                    .settings
                    .as_ref()
                    .and_then(|s| s.wildcard.clone())
                    .unwrap_or_default(),
            })
            .collect();
        let resolve =
            |name: &str| resolve_model_group(name, &BTreeMap::new(), org, &exacts, &wildcards);
        assert_eq!(
            resolve("gpt-4o"),
            Resolution::Unavailable(ModelGroupId::new(broken_private)),
            "the org's isolated group must not fall through to the global one"
        );
        assert_eq!(resolve("claude"), Resolution::Unavailable(broken_global));
        assert_eq!(
            resolve("mistral").group(),
            Some(wildcard),
            "an unrelated name still reaches the wildcard group"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn group_routing_preferences_load_and_one_that_does_not_decode_is_left_out() {
    bounded(async {
        let h = harness("snapshot_group_preferences").await;
        let declared = h.exact(None, "declared").await;
        let broken = h.exact(None, "broken").await;
        let silent = h.exact(None, "silent").await;
        for (group, prefs) in [
            (
                declared,
                json!({"quality_tier": 3, "keywords": ["k8s"], "order": 2}),
            ),
            (broken, json!({"quality_tier": "high"})),
        ] {
            sqlx::query!(
                "UPDATE model_groups SET routing_preferences = $2 WHERE id = $1",
                to_uuid(group.ulid()),
                prefs
            )
            .execute(&h.pool)
            .await
            .unwrap();
        }

        let full = h.source.load_full().await.unwrap();
        let prefs = |id: ModelGroupId| {
            full.global
                .model_groups
                .iter()
                .find(|row| row.id == id)
                .map(|row| row.routing_preferences.clone())
        };

        assert_eq!(
            prefs(declared),
            Some(Some(
                litellm_domain::smart_routing::quality::GroupPreferences {
                    quality_tier: Some(3),
                    keywords: vec!["k8s".to_owned()],
                    order: Some(2),
                    strengths: Vec::new(),
                }
            ))
        );
        assert_eq!(prefs(broken), Some(None));
        assert_eq!(prefs(silent), Some(None));
        h.close().await;
    })
    .await;
}
