//! Collecting the policies of a request over the real snapshot loader, the real policy repository
//! and the real license machinery (plan P9 Task 11; design §8.23.2): attachments, direct
//! attachments, request-named policies, inheritance, conditions, organization boundaries and the
//! fail-closed paths.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use litellm_app::OsRandom;
use litellm_app::guardrails::resolver::{
    GuardrailBindError, GuardrailResolver, ManifestDrivers, ResolveRequest, ResolveStage,
    ResolvedGuardrails, policy_header_values,
};
use litellm_app::policy::{DraftCache, PolicyResolver, SnapshotPolicySource};
use litellm_app::providers::aliases::{AliasTable, CapabilitySwitches};
use litellm_domain::guardrails::mounts::{
    MountSource, RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
};
use litellm_domain::ids::{GuardrailId, OrgId, PolicyId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::condition::NoCel;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::config::PolicyRow;
use litellm_ports::guardrail::{PolicyFailure, PolicySource, ResolveCtx};
use litellm_ports::platform::{PolicyRepo, PolicyRepoError};
use litellm_ports::telemetry::{PolicyResolutionOutcome, ServiceMetrics};
use litellm_test_suite::tenant::{
    AttachmentSpec, GuardrailFixture, InstanceSpec, PolicyFixture, PolicySpec,
};
use serde_json::json;

use crate::support::guardrail_world::GuardrailWorld;
use crate::support::{bounded, capture_logs};

const DRIVER: &str = "block_code_execution";

struct CountingRepo {
    inner: PgPolicyRepo,
    reads: Arc<AtomicUsize>,
}

impl PolicyRepo for CountingRepo {
    async fn version(&self, id: PolicyId) -> Result<Option<PolicyRow>, PolicyRepoError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.version(id).await
    }
}

fn source_over<R: PolicyRepo + 'static>(
    w: &GuardrailWorld,
    repo: R,
) -> Arc<SnapshotPolicySource<R>> {
    let resolver = PolicyResolver::new(
        repo,
        Arc::new(NoCel),
        w.kit.runtime_gate(),
        DraftCache {
            capacity: 64,
            ttl: Duration::from_secs(60),
        },
    );
    Arc::new(SnapshotPolicySource::new(w.handle.clone(), resolver))
}

fn engine_over(w: &GuardrailWorld, source: Arc<dyn PolicySource>) -> GuardrailResolver {
    w.resolver_with(source, Arc::new(ManifestDrivers), Arc::new(OsRandom))
}

fn engine(w: &GuardrailWorld) -> GuardrailResolver {
    engine_over(w, source_over(w, PgPolicyRepo::new(&w.pools)))
}

fn ask(ctx: &ResolveCtx) -> ResolveRequest<'_> {
    ResolveRequest {
        ctx,
        stage: ResolveStage::PreCall,
        team: TeamGuardrailFlags {
            allow_request_modification: true,
        },
        opts: ResolveOptions::default(),
        fields: RequestGuardrailFields {
            policies: !ctx.policy.requested.is_empty(),
            ..RequestGuardrailFields::default()
        },
        requested: &[],
    }
}

fn names(resolved: &ResolvedGuardrails) -> Vec<String> {
    resolved
        .set
        .members()
        .iter()
        .map(|m| resolved.instances.get(&m.guardrail).unwrap().name.clone())
        .collect()
}

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

fn applied(resolved: &ResolvedGuardrails) -> Vec<(String, String)> {
    resolved
        .policies
        .iter()
        .map(|policy| (policy.name.clone(), policy.via.clone()))
        .collect()
}

fn pair(name: &str, via: &str) -> (String, String) {
    (name.to_owned(), via.to_owned())
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

async fn guard(w: &GuardrailWorld, name: &str, owner_org: Option<OrgId>) -> GuardrailId {
    GuardrailFixture::instance(&w.pool, &InstanceSpec::new(name, DRIVER, owner_org))
        .await
        .unwrap()
}

async fn own_guard(w: &GuardrailWorld, name: &str) -> GuardrailId {
    guard(w, name, Some(w.a.org)).await
}

async fn policy(w: &GuardrailWorld, spec: PolicySpec) -> PolicyId {
    PolicyFixture::policy(&w.pool, &spec).await.unwrap()
}

async fn attach(w: &GuardrailWorld, spec: AttachmentSpec) {
    PolicyFixture::attach(&w.pool, &spec).await.unwrap();
}

fn version_ref(id: PolicyId) -> String {
    format!("policy_{}", to_uuid(id.ulid()))
}

async fn resolve_err(engine: &GuardrailResolver, ctx: &ResolveCtx) -> GuardrailBindError {
    engine.resolve(&ask(ctx)).await.unwrap_err()
}

#[tokio::test]
async fn org_private_attachment_never_matches_another_org() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_org_private").await;
        own_guard(&w, "own-guard").await;
        policy(
            &w,
            PolicySpec::production("secret-scan", Some(w.a.org), &["own-guard"]),
        )
        .await;
        attach(&w, AttachmentSpec::new("secret-scan", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let own = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        assert_eq!(names(&own), ["own-guard"]);
        assert_eq!(applied(&own), [pair("secret-scan", "scope:default")]);
        assert_eq!(
            own.set.members()[0].sources,
            [MountSource::Policy],
            "a policy mount is a policy source"
        );

        let other = engine.resolve(&ask(&w.b.ctx())).await.unwrap();
        assert!(names(&other).is_empty());
        assert!(other.policies.is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn global_attachment_with_scope_orgs_applies_only_to_listed_orgs() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_scope_orgs").await;
        let global = guard(&w, "global-guard", None).await;
        for org in [w.a.org, w.b.org] {
            GuardrailFixture::consent(&w.pool, org, global, &["content"])
                .await
                .unwrap();
        }
        policy(
            &w,
            PolicySpec::production("baseline", None, &["global-guard"]),
        )
        .await;
        attach(
            &w,
            AttachmentSpec {
                global: true,
                scope_orgs: vec![w.a.org],
                ..AttachmentSpec::new("baseline", None)
            },
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let listed = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        assert_eq!(names(&listed), ["global-guard"]);
        assert_eq!(applied(&listed), [pair("baseline", "scope:*")]);
        let unlisted = engine.resolve(&ask(&w.b.ctx())).await.unwrap();
        assert!(unlisted.policies.is_empty());
        assert!(names(&unlisted).is_empty());

        sqlx::query!("UPDATE policy_attachments SET scope_orgs = '{}'")
            .execute(&w.pool)
            .await
            .unwrap();
        w.publish().await;
        let everyone = engine.resolve(&ask(&w.b.ctx())).await.unwrap();
        assert_eq!(names(&everyone), ["global-guard"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_uuid_policy_requires_policy_test_permission() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_request_uuid").await;
        own_guard(&w, "draft-guard").await;
        let draft = policy(
            &w,
            PolicySpec {
                status: "draft".to_owned(),
                ..PolicySpec::production("draft-pol", Some(w.a.org), &["draft-guard"])
            },
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.requested = vec![version_ref(draft)];
        let refused = resolve_err(&engine, &ctx).await;
        assert_eq!(
            refused,
            GuardrailBindError::Policy(PolicyFailure::TestForbidden)
        );
        assert_eq!(
            (refused.status(), refused.code()),
            (403, "policy_test_forbidden")
        );

        ctx.policy.may_test = true;
        let granted = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(names(&granted), ["draft-guard"]);
        assert_eq!(applied(&granted), [pair("draft-pol", "request")]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_foreign_or_missing_version_is_the_same_unknown_policy() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_foreign_version").await;
        guard(&w, "b-guard", Some(w.b.org)).await;
        let foreign = policy(
            &w,
            PolicySpec {
                status: "published".to_owned(),
                ..PolicySpec::production("b-pol", Some(w.b.org), &["b-guard"])
            },
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.may_test = true;
        ctx.policy.requested = vec![version_ref(foreign)];
        let foreign_error = resolve_err(&engine, &ctx).await;
        ctx.policy.requested = vec![version_ref(PolicyId::new(ulid::Ulid::new()))];
        let missing_error = resolve_err(&engine, &ctx).await;
        assert_eq!(
            foreign_error,
            GuardrailBindError::Policy(PolicyFailure::UnknownPolicy)
        );
        assert_eq!(foreign_error, missing_error);
        assert_eq!(
            (foreign_error.status(), foreign_error.code()),
            (400, "unknown_policy")
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleted_guardrail_in_snapshot_fails_closed_503_with_alert() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let mut w = GuardrailWorld::new("pol_deleted_guardrail").await;
        let doomed = own_guard(&w, "doomed").await;
        policy(
            &w,
            PolicySpec::production("needs-doomed", Some(w.a.org), &["doomed"]),
        )
        .await;
        attach(&w, AttachmentSpec::new("needs-doomed", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);
        assert_eq!(
            names(&engine.resolve(&ask(&w.a.ctx())).await.unwrap()),
            ["doomed"]
        );

        sqlx::query!(
            "DELETE FROM guardrail_configs WHERE id = $1",
            to_uuid(doomed.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.publish().await;
        let refused = resolve_err(&engine, &w.a.ctx()).await;
        assert_eq!(
            refused,
            GuardrailBindError::Policy(PolicyFailure::Unresolvable)
        );
        assert_eq!(
            (refused.status(), refused.code()),
            (503, "policy_unresolvable")
        );
        let text = logs.text();
        let line = text
            .lines()
            .find(|l| l.contains("policy_unresolvable"))
            .unwrap();
        assert!(
            line.contains("ERROR") && line.contains("needs-doomed"),
            "{text}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_policy_cannot_reference_another_orgs_guardrail() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_foreign_guardrail").await;
        guard(&w, "b-only", Some(w.b.org)).await;
        for org in [w.a.org, w.b.org] {
            policy(
                &w,
                PolicySpec::production("uses-b-only", Some(org), &["b-only"]),
            )
            .await;
            attach(&w, AttachmentSpec::new("uses-b-only", Some(org))).await;
        }
        w.publish().await;
        let engine = engine(&w);

        let refused = resolve_err(&engine, &w.a.ctx()).await;
        assert_eq!(
            refused,
            GuardrailBindError::Policy(PolicyFailure::Unresolvable)
        );
        let own = engine.resolve(&ask(&w.b.ctx())).await.unwrap();
        assert_eq!(names(&own), ["b-only"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn production_resolution_adds_no_pg_round_trip() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_no_pg").await;
        own_guard(&w, "own-guard").await;
        policy(
            &w,
            PolicySpec::production("p", Some(w.a.org), &["own-guard"]),
        )
        .await;
        attach(&w, AttachmentSpec::new("p", Some(w.a.org))).await;
        PolicyFixture::set_team(&w.pool, w.a.team.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        w.kit.grant(&["scoped_policies"]).await;
        w.publish().await;
        let engine = engine(&w);
        w.pool.close().await;
        w.pools.close().await.unwrap();

        let mut ctx = w.a.ctx();
        ctx.policy.direct = strings(&["p"]);
        ctx.policy.requested = strings(&["p"]);
        for _ in 0..50 {
            let resolved = engine.resolve(&ask(&ctx)).await.unwrap();
            assert_eq!(names(&resolved), ["own-guard"]);
        }
    })
    .await;
}

#[tokio::test]
async fn draft_lru_miss_does_one_pg_read_then_hits() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_draft_lru").await;
        own_guard(&w, "g").await;
        let first = policy(
            &w,
            PolicySpec {
                status: "draft".to_owned(),
                ..PolicySpec::production("first", Some(w.a.org), &["g"])
            },
        )
        .await;
        let second = policy(
            &w,
            PolicySpec {
                status: "published".to_owned(),
                ..PolicySpec::production("second", Some(w.a.org), &["g"])
            },
        )
        .await;
        w.publish().await;
        let reads = Arc::new(AtomicUsize::new(0));
        let repo = CountingRepo {
            inner: PgPolicyRepo::new(&w.pools),
            reads: Arc::clone(&reads),
        };
        let engine = engine_over(&w, source_over(&w, repo));

        let mut ctx = w.a.ctx();
        ctx.policy.may_test = true;
        ctx.policy.requested = vec![version_ref(first)];
        for _ in 0..4 {
            engine.resolve(&ask(&ctx)).await.unwrap();
        }
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        ctx.policy.requested = vec![version_ref(first), version_ref(second)];
        engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn direct_attachment_unlicensed_is_403_license_required() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_direct_license").await;
        own_guard(&w, "g").await;
        policy(
            &w,
            PolicySpec::production("direct-pol", Some(w.a.org), &["g"]),
        )
        .await;
        w.publish().await;
        let engine = engine(&w);
        let mut ctx = w.a.ctx();
        ctx.policy.direct = strings(&["direct-pol"]);

        let refused = resolve_err(&engine, &ctx).await;
        assert_eq!(
            refused,
            GuardrailBindError::LicenseRequired {
                feature: FeatureId::ScopedPolicies
            }
        );
        assert_eq!(
            (refused.status(), refused.code()),
            (403, "license_required")
        );
        assert_eq!(w.kit.counters().blocked_total(FeatureId::ScopedPolicies), 1);
        let plain = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        assert!(
            plain.policies.is_empty(),
            "a request with no direct policy never asks"
        );

        w.kit.grant(&["scoped_policies"]).await;
        let licensed = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(names(&licensed), ["g"]);
        assert_eq!(applied(&licensed), [pair("direct-pol", "direct")]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn key_policy_list_cannot_name_another_orgs_policy() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_key_foreign").await;
        w.kit.grant(&["scoped_policies"]).await;
        guard(&w, "b-guard", Some(w.b.org)).await;
        policy(
            &w,
            PolicySpec::production("b-pol", Some(w.b.org), &["b-guard"]),
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let mut from_a = w.a.ctx();
        from_a.policy.direct = strings(&["b-pol"]);
        let unaffected = engine.resolve(&ask(&from_a)).await.unwrap();
        assert!(unaffected.policies.is_empty());
        assert!(names(&unaffected).is_empty());

        let mut from_b = w.b.ctx();
        from_b.policy.direct = strings(&["b-pol"]);
        let own = engine.resolve(&ask(&from_b)).await.unwrap();
        assert_eq!(names(&own), ["b-guard"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn applied_policy_headers_match_resolver_output() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_headers").await;
        own_guard(&w, "g").await;
        for name in ["by-tag", "by-model", "everywhere"] {
            policy(&w, PolicySpec::production(name, Some(w.a.org), &["g"])).await;
        }
        attach(
            &w,
            AttachmentSpec {
                tags: strings(&["eu"]),
                ..AttachmentSpec::new("by-tag", Some(w.a.org))
            },
        )
        .await;
        attach(
            &w,
            AttachmentSpec {
                models: strings(&["gpt-*"]),
                ..AttachmentSpec::new("by-model", Some(w.a.org))
            },
        )
        .await;
        attach(&w, AttachmentSpec::new("everywhere", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.tags = strings(&["eu"]);
        ctx.policy.model = Some("gpt-4o".to_owned());
        let resolved = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(
            applied(&resolved),
            [
                pair("everywhere", "scope:default"),
                pair("by-tag", "tag:eu"),
                pair("by-model", "model:gpt-4o"),
            ]
        );
        assert_eq!(
            policy_header_values(&resolved.policies),
            Some((
                "everywhere,by-tag,by-model".to_owned(),
                "everywhere=scope:default; by-tag=tag:eu; by-model=model:gpt-4o".to_owned()
            ))
        );
        assert_eq!(policy_header_values(&[]), None);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn preview_equals_actual_for_equal_inputs() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_preview").await;
        own_guard(&w, "g1").await;
        own_guard(&w, "g2").await;
        policy(
            &w,
            PolicySpec::production("p1", Some(w.a.org), &["g1", "g2"]),
        )
        .await;
        attach(&w, AttachmentSpec::new("p1", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);
        let ctx = w.a.ctx();
        let first = engine.resolve(&ask(&ctx)).await.unwrap();
        w.publish().await;
        let second = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(first, second);
        assert_eq!(sorted(names(&first)), ["g1", "g2"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn policy_snapshot_updates_on_config_revision_notify() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_revision").await;
        own_guard(&w, "g").await;
        w.publish().await;
        let engine = engine(&w);
        assert!(
            engine
                .resolve(&ask(&w.a.ctx()))
                .await
                .unwrap()
                .policies
                .is_empty()
        );

        policy(&w, PolicySpec::production("late", Some(w.a.org), &["g"])).await;
        attach(&w, AttachmentSpec::new("late", Some(w.a.org))).await;
        assert!(
            engine
                .resolve(&ask(&w.a.ctx()))
                .await
                .unwrap()
                .policies
                .is_empty(),
            "a row written but not published is not in the snapshot"
        );
        w.publish().await;
        assert_eq!(
            applied(&engine.resolve(&ask(&w.a.ctx())).await.unwrap()),
            [pair("late", "scope:default")]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn sources_combine_in_order_and_a_policy_applies_once() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_order").await;
        w.kit.grant(&["scoped_policies"]).await;
        own_guard(&w, "g").await;
        for name in ["attached", "direct-only", "requested-only"] {
            policy(&w, PolicySpec::production(name, Some(w.a.org), &["g"])).await;
        }
        attach(&w, AttachmentSpec::new("attached", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.direct = strings(&["direct-only", "attached"]);
        ctx.policy.requested = strings(&["requested-only", "direct-only"]);
        let resolved = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(
            applied(&resolved),
            [
                pair("attached", "scope:default"),
                pair("direct-only", "direct"),
                pair("requested-only", "request"),
            ]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_unknown_requested_name_is_400_and_gives_nothing_away() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_unknown_name").await;
        guard(&w, "b-guard", Some(w.b.org)).await;
        policy(
            &w,
            PolicySpec::production("b-pol", Some(w.b.org), &["b-guard"]),
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.requested = strings(&["b-pol"]);
        let foreign = resolve_err(&engine, &ctx).await;
        ctx.policy.requested = strings(&["nobody-has-this"]);
        let missing = resolve_err(&engine, &ctx).await;
        assert_eq!(
            foreign,
            GuardrailBindError::Policy(PolicyFailure::UnknownPolicy)
        );
        assert_eq!(foreign, missing);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_policy_inherits_the_guardrails_of_its_parent() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_inherit").await;
        for name in ["base-guard", "child-guard", "dropped-guard"] {
            own_guard(&w, name).await;
        }
        policy(
            &w,
            PolicySpec::production("base", Some(w.a.org), &["base-guard", "dropped-guard"]),
        )
        .await;
        policy(
            &w,
            PolicySpec {
                inherit: Some("base".to_owned()),
                remove: strings(&["dropped-guard"]),
                ..PolicySpec::production("child", Some(w.a.org), &["child-guard"])
            },
        )
        .await;
        attach(&w, AttachmentSpec::new("child", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let resolved = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        assert_eq!(sorted(names(&resolved)), ["base-guard", "child-guard"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_policy_whose_condition_fails_does_not_apply() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_condition").await;
        own_guard(&w, "g").await;
        policy(
            &w,
            PolicySpec {
                condition: Some(json!({ "model": "gpt-.*" })),
                ..PolicySpec::production("gpt-only", Some(w.a.org), &["g"])
            },
        )
        .await;
        attach(&w, AttachmentSpec::new("gpt-only", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.model = Some("claude-sonnet".to_owned());
        assert!(
            engine
                .resolve(&ask(&ctx))
                .await
                .unwrap()
                .policies
                .is_empty()
        );
        ctx.policy.model = Some("gpt-4o".to_owned());
        assert_eq!(names(&engine.resolve(&ask(&ctx)).await.unwrap()), ["g"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cel_condition_nobody_can_run_is_503_never_false() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_cel_unavailable").await;
        own_guard(&w, "g").await;
        policy(
            &w,
            PolicySpec {
                condition: Some(json!({ "cel": "model == 'gpt-4o'" })),
                ..PolicySpec::production("cel-pol", Some(w.a.org), &["g"])
            },
        )
        .await;
        attach(&w, AttachmentSpec::new("cel-pol", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);

        let refused = resolve_err(&engine, &w.a.ctx()).await;
        assert_eq!(
            refused,
            GuardrailBindError::Policy(PolicyFailure::Unresolvable)
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_and_key_aliases_and_ids_match_attachment_patterns() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_aliases").await;
        own_guard(&w, "g").await;
        policy(&w, PolicySpec::production("by-team", Some(w.a.org), &["g"])).await;
        policy(&w, PolicySpec::production("by-key", Some(w.a.org), &["g"])).await;
        policy(
            &w,
            PolicySpec::production("by-key-id", Some(w.a.org), &["g"]),
        )
        .await;
        let team_name = sqlx::query_scalar!(
            "SELECT name FROM teams WHERE id = $1",
            to_uuid(w.a.team.ulid())
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        attach(
            &w,
            AttachmentSpec {
                teams: vec![team_name],
                ..AttachmentSpec::new("by-team", Some(w.a.org))
            },
        )
        .await;
        attach(
            &w,
            AttachmentSpec {
                keys: strings(&["ci-*"]),
                ..AttachmentSpec::new("by-key", Some(w.a.org))
            },
        )
        .await;
        attach(
            &w,
            AttachmentSpec {
                keys: vec![format!("id:{}", w.a.key)],
                ..AttachmentSpec::new("by-key-id", Some(w.a.org))
            },
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        let mut ctx = w.a.ctx();
        ctx.policy.key_alias = Some("ci-nightly".to_owned());
        let resolved = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(
            sorted(resolved.policies.iter().map(|p| p.name.clone()).collect()),
            ["by-key", "by-key-id", "by-team"]
        );

        ctx.policy.key_alias = Some("manual".to_owned());
        ctx.team = Some(w.a.other_team);
        let resolved = engine.resolve(&ask(&ctx)).await.unwrap();
        assert_eq!(
            resolved
                .policies
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            ["by-key-id"]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_own_policy_shadows_a_global_policy_of_the_same_name() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_shadow").await;
        own_guard(&w, "own-guard").await;
        let global = guard(&w, "global-guard", None).await;
        for org in [w.a.org, w.b.org] {
            GuardrailFixture::consent(&w.pool, org, global, &["content"])
                .await
                .unwrap();
        }
        policy(
            &w,
            PolicySpec::production("shared-name", None, &["global-guard"]),
        )
        .await;
        policy(
            &w,
            PolicySpec::production("shared-name", Some(w.a.org), &["own-guard"]),
        )
        .await;
        attach(
            &w,
            AttachmentSpec {
                global: true,
                ..AttachmentSpec::new("shared-name", None)
            },
        )
        .await;
        w.publish().await;
        let engine = engine(&w);

        assert_eq!(
            names(&engine.resolve(&ask(&w.a.ctx())).await.unwrap()),
            ["own-guard"]
        );
        assert_eq!(
            names(&engine.resolve(&ask(&w.b.ctx())).await.unwrap()),
            ["global-guard"]
        );
        w.close().await;
    })
    .await;
}

fn switches(guardrails: bool, smart_routing: bool) -> CapabilitySwitches {
    CapabilitySwitches::new([], &AliasTable::default(), guardrails, smart_routing)
}

/// A gateway-wide default-on guardrail of the organization: every request of the organization is
/// bound to it unless the guardrail switch removed it.
async fn default_on_guard(w: &GuardrailWorld, name: &str) {
    let spec = InstanceSpec {
        default_on: true,
        ..InstanceSpec::new(name, DRIVER, Some(w.a.org))
    };
    GuardrailFixture::instance(&w.pool, &spec).await.unwrap();
}

#[tokio::test]
async fn guardrails_switched_off_bind_no_guardrail_to_a_request_that_names_no_policy() {
    bounded(async {
        for (case, guardrails, expected) in [
            ("pol_switch_guardrails_on", true, vec!["scanner".to_owned()]),
            ("pol_switch_guardrails_off", false, Vec::<String>::new()),
        ] {
            let mut w = GuardrailWorld::new_with(case, switches(guardrails, true)).await;
            default_on_guard(&w, "scanner").await;
            w.publish().await;
            let resolved = engine(&w).resolve(&ask(&w.a.ctx())).await.unwrap();
            assert_eq!(names(&resolved), expected, "{case}");
            assert!(resolved.pipelines.is_empty(), "{case}");
            w.close().await;
        }
    })
    .await;
}

/// Design 8.23: a policy whose guardrail is not in the snapshot answers 503 `policy_unresolvable`
/// and alerts, never a silent skip. A switched-off guardrail capability removes every instance
/// from the snapshot, so a policy that requires one is refused as well: the switch cannot turn a
/// required guardrail into unguarded traffic.
#[tokio::test]
async fn guardrails_switched_off_refuse_a_policy_that_requires_a_guardrail() {
    bounded(async {
        for (case, guardrails) in [
            ("pol_switch_policy_on", true),
            ("pol_switch_policy_off", false),
        ] {
            let (logs, _guard) = capture_logs();
            let mut w = GuardrailWorld::new_with(case, switches(guardrails, true)).await;
            own_guard(&w, "required").await;
            policy(
                &w,
                PolicySpec::production("needs-required", Some(w.a.org), &["required"]),
            )
            .await;
            attach(&w, AttachmentSpec::new("needs-required", Some(w.a.org))).await;
            w.publish().await;
            let engine = engine(&w);
            if guardrails {
                let resolved = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
                assert_eq!(names(&resolved), ["required"], "{case}");
            } else {
                let refused = resolve_err(&engine, &w.a.ctx()).await;
                assert_eq!(
                    refused,
                    GuardrailBindError::Policy(PolicyFailure::Unresolvable),
                    "{case}"
                );
                assert_eq!(
                    (refused.status(), refused.code()),
                    (503, "policy_unresolvable")
                );
                let text = logs.text();
                assert!(
                    text.lines().any(|line| line.contains("policy_unresolvable")
                        && line.contains("needs-required")),
                    "{text}"
                );
            }
            w.close().await;
        }
    })
    .await;
}

/// The pipeline steps of a policy are guardrails the policy requires too: a step whose guardrail
/// is gone from the snapshot refuses the request instead of running the pipeline without it.
#[tokio::test]
async fn a_pipeline_step_whose_guardrail_is_gone_fails_closed() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let mut w = GuardrailWorld::new("pol_pipeline_step_gone").await;
        own_guard(&w, "present").await;
        let gone = own_guard(&w, "step-only").await;
        policy(
            &w,
            PolicySpec {
                pipeline: Some(json!({
                    "mode": "pre_call",
                    "steps": [{ "guardrail": "step-only" }]
                })),
                ..PolicySpec::production("piped", Some(w.a.org), &["present"])
            },
        )
        .await;
        attach(&w, AttachmentSpec::new("piped", Some(w.a.org))).await;
        w.publish().await;
        let engine = engine(&w);
        let resolved = engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        assert_eq!(resolved.pipelines.len(), 1);
        assert!(
            resolved.managed.contains(&gone),
            "the step guardrail runs in the pipeline"
        );

        sqlx::query!(
            "DELETE FROM guardrail_configs WHERE id = $1",
            to_uuid(gone.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.publish().await;
        let refused = resolve_err(&engine, &w.a.ctx()).await;
        assert_eq!(
            refused,
            GuardrailBindError::Policy(PolicyFailure::Unresolvable)
        );
        let text = logs.text();
        assert!(
            text.lines().any(|line| line.contains("policy_unresolvable")
                && line.contains("piped")
                && line.contains("step-only")),
            "{text}"
        );
        w.close().await;
    })
    .await;
}

/// The value of the `litellm_policy_resolution_total` series of `outcome` in `text`.
fn resolutions_counted(text: &str, outcome: &str) -> f64 {
    let series = format!(r#"litellm_policy_resolution_total{{outcome="{outcome}"}} "#);
    text.lines()
        .find_map(|line| line.strip_prefix(&series))
        .map_or(0.0, |value| value.parse().unwrap())
}

#[tokio::test]
async fn policy_resolutions_are_counted_by_outcome_under_closed_labels() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_resolution_metric").await;
        own_guard(&w, "own-guard").await;
        policy(
            &w,
            PolicySpec::production("secret-scan", Some(w.a.org), &["own-guard"]),
        )
        .await;
        attach(&w, AttachmentSpec::new("secret-scan", Some(w.a.org))).await;
        w.publish().await;
        let registry = Arc::new(MetricsRegistry::new(BTreeSet::new()).unwrap());
        let resolver = PolicyResolver::new(
            PgPolicyRepo::new(&w.pools),
            Arc::new(NoCel),
            w.kit.runtime_gate(),
            DraftCache {
                capacity: 64,
                ttl: Duration::from_secs(60),
            },
        );
        let source = SnapshotPolicySource::new(w.handle.clone(), resolver)
            .with_metrics(Arc::clone(&registry) as Arc<dyn ServiceMetrics>);
        let engine = engine_over(&w, Arc::new(source));

        engine.resolve(&ask(&w.a.ctx())).await.unwrap();
        engine.resolve(&ask(&w.b.ctx())).await.unwrap();
        let mut named = w.a.ctx();
        named.policy.requested = vec!["no-such-policy".to_owned()];
        resolve_err(&engine, &named).await;
        named.policy.requested = vec![version_ref(PolicyId::new(ulid::Ulid::new()))];
        resolve_err(&engine, &named).await;

        let text = registry.render();
        for outcome in ["applied", "no_policy", "unknown_policy", "test_forbidden"] {
            assert!(
                resolutions_counted(&text, outcome) >= 1.0,
                "{outcome}: {text}"
            );
        }
        for outcome in ["unresolvable", "license_required"] {
            assert_eq!(resolutions_counted(&text, outcome), 0.0, "{outcome}");
        }
        let closed: BTreeSet<&str> = PolicyResolutionOutcome::ALL
            .iter()
            .map(|outcome| outcome.name())
            .collect();
        for line in text
            .lines()
            .filter(|line| line.starts_with("litellm_policy_resolution_total{"))
        {
            let label = line
                .strip_prefix(r#"litellm_policy_resolution_total{outcome=""#)
                .and_then(|rest| rest.split_once('"'))
                .map(|(label, _)| label)
                .unwrap_or_default();
            assert!(closed.contains(label), "an open label value in {line}");
        }
        w.close().await;
    })
    .await;
}
