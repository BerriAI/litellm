//! Mount resolution over the real snapshot loader and the real license machinery (plan Task 39;
//! design §8.20.3; D21, D34, OD-1, OD-11).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::OsRandom;
use litellm_app::guardrails::resolver::{
    DriverFacts, DriverRule, GuardrailBindError, ManifestDrivers, NoPolicySource, ResolveRequest,
    ResolveStage, ResolvedGuardrails,
};
use litellm_domain::guardrails::mounts::{
    MountCandidate, MountSource, RequestGuardrailFields, RequestedGuardrail, ResolveOptions,
    TeamGuardrailFlags,
};
use litellm_domain::ids::GuardrailId;
use litellm_domain::integrations::consent::DataCategory;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass};
use litellm_ports::clock::RandomDraw;
use litellm_ports::guardrail::{PolicyAttachment, PolicyFailure, PolicySource, ResolveCtx};
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Map, Value, json};

use crate::support::bounded;
use crate::support::guardrail_world::GuardrailWorld;
use litellm_app::license::GatedObject;

const DRIVER: &str = "block_code_execution";

fn request<'a>(ctx: &'a ResolveCtx, requested: &'a [RequestedGuardrail]) -> ResolveRequest<'a> {
    ResolveRequest {
        ctx,
        stage: ResolveStage::PreCall,
        team: TeamGuardrailFlags {
            allow_request_modification: false,
        },
        opts: ResolveOptions::default(),
        fields: RequestGuardrailFields::default(),
        requested,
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

fn sources(resolved: &ResolvedGuardrails, name: &str) -> Vec<MountSource> {
    resolved
        .set
        .members()
        .iter()
        .find(|m| resolved.instances.get(&m.guardrail).unwrap().name == name)
        .unwrap()
        .sources
        .clone()
}

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

fn spec(w: &GuardrailWorld, name: &str, owner: bool) -> InstanceSpec {
    InstanceSpec::new(name, DRIVER, owner.then_some(w.a.org))
}

async fn insert(w: &GuardrailWorld, spec: InstanceSpec) -> GuardrailId {
    GuardrailFixture::instance(&w.pool, &spec).await.unwrap()
}

async fn resolve_ok(w: &GuardrailWorld, ctx: &ResolveCtx) -> ResolvedGuardrails {
    w.resolver()
        .resolve(&request(ctx, &[]))
        .await
        .unwrap_or_else(|e| panic!("resolution failed: {e}"))
}

struct FixedDraw(u64);

impl RandomDraw for FixedDraw {
    fn draw(&self) -> u64 {
        self.0
    }
}

#[tokio::test]
async fn enforced_and_default_on_and_entity_mounts_merge_in_hierarchy_order() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_merge").await;
        w.kit.grant(&["scoped_guardrails"]).await;
        let mut enforced = spec(&w, "enforced", false);
        enforced.enforced = true;
        let enforced = insert(&w, enforced).await;
        let mut default_on = spec(&w, "default-on", false);
        default_on.default_on = true;
        let default_on = insert(&w, default_on).await;
        for global in [enforced, default_on] {
            GuardrailFixture::consent(&w.pool, w.a.org, global, &["content"])
                .await
                .unwrap();
        }
        for (name, kind, scope) in [
            ("org", "org", w.a.org.ulid()),
            ("team", "team", w.a.team.ulid()),
            ("project", "project", w.a.project.ulid()),
            ("key", "key", w.a.key.ulid()),
            ("model-group", "model_group", w.group.ulid()),
        ] {
            let id = insert(&w, spec(&w, name, true)).await;
            GuardrailFixture::mount(&w.pool, kind, scope, id)
                .await
                .unwrap();
        }
        w.publish().await;

        let mut ctx = w.a.ctx();
        ctx.model_group = Some(w.group);
        let resolved = resolve_ok(&w, &ctx).await;

        let order = names(&resolved);
        assert_eq!(
            sorted(order.iter().take(2).cloned().collect()),
            ["default-on", "enforced"]
        );
        assert_eq!(
            order.iter().skip(2).map(String::as_str).collect::<Vec<_>>(),
            ["org", "team", "project", "key", "model-group"]
        );
        assert_eq!(sources(&resolved, "enforced"), [MountSource::Enforced]);
        assert_eq!(sources(&resolved, "default-on"), [MountSource::DefaultOn]);
        assert_eq!(sources(&resolved, "org"), [MountSource::Org]);
        assert_eq!(sources(&resolved, "team"), [MountSource::Team]);
        assert_eq!(sources(&resolved, "project"), [MountSource::Project]);
        assert_eq!(sources(&resolved, "key"), [MountSource::Key]);
        assert_eq!(sources(&resolved, "model-group"), [MountSource::ModelGroup]);
        assert_eq!(resolved.instances.len(), 7);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn global_instance_applies_only_to_consenting_orgs() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_consent").await;
        let mut global = spec(&w, "global", false);
        global.default_on = true;
        let global = insert(&w, global).await;
        GuardrailFixture::consent(&w.pool, w.a.org, global, &["content"])
            .await
            .unwrap();
        w.publish().await;

        assert_eq!(names(&resolve_ok(&w, &w.a.ctx()).await), ["global"]);
        assert!(names(&resolve_ok(&w, &w.b.ctx()).await).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn plugin_consents_cover_declared_data_categories() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_categories").await;
        let mut global = spec(&w, "global", false);
        global.default_on = true;
        let global = insert(&w, global).await;
        GuardrailFixture::consent(&w.pool, w.b.org, global, &["tools", "images"])
            .await
            .unwrap();
        w.publish().await;
        assert!(names(&resolve_ok(&w, &w.b.ctx()).await).is_empty());

        sqlx::query!(
            "UPDATE plugin_consents SET data_categories = '{tools,content}' WHERE org_id = $1",
            litellm_infra_postgres::ids::to_uuid(w.b.org.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.publish().await;
        assert_eq!(names(&resolve_ok(&w, &w.b.ctx()).await), ["global"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn categories_an_instance_declares_need_the_consent_too() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_declared").await;
        let mut global = spec(&w, "global", false);
        global.default_on = true;
        let global = insert(&w, global).await;
        GuardrailFixture::set_params(
            &w.pool,
            global,
            &json!({"data_categories": ["tools", "headers"]}),
        )
        .await
        .unwrap();
        GuardrailFixture::consent(&w.pool, w.b.org, global, &["content", "tools"])
            .await
            .unwrap();
        w.publish().await;
        assert!(names(&resolve_ok(&w, &w.b.ctx()).await).is_empty());

        sqlx::query!(
            "UPDATE plugin_consents SET data_categories = '{tools,content,headers}' WHERE org_id = $1",
            litellm_infra_postgres::ids::to_uuid(w.b.org.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.publish().await;
        assert_eq!(names(&resolve_ok(&w, &w.b.ctx()).await), ["global"]);

        GuardrailFixture::set_params(&w.pool, global, &json!({"data_categories": ["dna"]}))
            .await
            .unwrap();
        w.publish().await;
        let refused = w.resolver().resolve(&request(&w.b.ctx(), &[])).await;
        assert!(matches!(
            refused,
            Err(GuardrailBindError::InvalidInstance { .. })
        ));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_private_instance_never_applies_to_another_org() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_private").await;
        w.kit.grant(&["scoped_guardrails"]).await;
        let mut private = spec(&w, "private", true);
        private.default_on = true;
        let private = insert(&w, private).await;
        GuardrailFixture::mount(&w.pool, "team", w.b.team.ulid(), private)
            .await
            .unwrap();
        w.publish().await;

        assert_eq!(names(&resolve_ok(&w, &w.a.ctx()).await), ["private"]);
        assert!(names(&resolve_ok(&w, &w.b.ctx()).await).is_empty());
        let named = [RequestedGuardrail {
            name: "private".to_owned(),
            extra_body: None,
        }];
        let ctx = w.b.ctx();
        let refused = w.resolver().resolve(&request(&ctx, &named)).await;
        assert_eq!(
            refused,
            Err(GuardrailBindError::UnknownGuardrail {
                name: "private".to_owned()
            })
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn pending_review_instance_is_not_mounted() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_status").await;
        let mut pending = spec(&w, "pending", true);
        pending.default_on = true;
        pending.status = "pending_review".to_owned();
        let pending = insert(&w, pending).await;
        let mut rejected = spec(&w, "rejected", true);
        rejected.default_on = true;
        rejected.status = "rejected".to_owned();
        insert(&w, rejected).await;
        w.publish().await;
        assert!(names(&resolve_ok(&w, &w.a.ctx()).await).is_empty());
        let named = [RequestedGuardrail {
            name: "pending".to_owned(),
            extra_body: None,
        }];
        let ctx = w.a.ctx();
        assert_eq!(
            w.resolver().resolve(&request(&ctx, &named)).await,
            Err(GuardrailBindError::UnknownGuardrail {
                name: "pending".to_owned()
            })
        );

        GuardrailFixture::set_status(&w.pool, pending, "active")
            .await
            .unwrap();
        w.publish().await;
        assert_eq!(names(&resolve_ok(&w, &w.a.ctx()).await), ["pending"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_param_can_reference_only_visible_instances() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_requested").await;
        let own = insert(&w, spec(&w, "own", true)).await;
        let consented = insert(&w, spec(&w, "consented", false)).await;
        GuardrailFixture::consent(&w.pool, w.a.org, consented, &["content"])
            .await
            .unwrap();
        insert(&w, spec(&w, "unconsented", false)).await;
        let mut foreign = spec(&w, "foreign", false);
        foreign.owner_org = Some(w.b.org);
        insert(&w, foreign).await;
        w.publish().await;

        let ask = |name: &str| {
            [RequestedGuardrail {
                name: name.to_owned(),
                extra_body: None,
            }]
        };
        let ctx = w.a.ctx();
        let resolver = w.resolver();
        for visible in ["own", "consented"] {
            let resolved = resolver
                .resolve(&request(&ctx, &ask(visible)))
                .await
                .unwrap();
            assert_eq!(names(&resolved), [visible]);
            assert_eq!(sources(&resolved, visible), [MountSource::Request]);
        }
        for hidden in ["unconsented", "foreign", "missing"] {
            assert_eq!(
                resolver.resolve(&request(&ctx, &ask(hidden))).await,
                Err(GuardrailBindError::UnknownGuardrail {
                    name: hidden.to_owned()
                })
            );
        }
        let both = [ask("own"), ask("consented")].concat();
        let resolved = resolver.resolve(&request(&ctx, &both)).await.unwrap();
        assert_eq!(sorted(names(&resolved)), ["consented", "own"]);
        assert!(resolved.instances.contains_key(&own));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_cannot_disable_enforced_or_default_on() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_optout").await;
        let mut enforced = spec(&w, "enforced", false);
        enforced.enforced = true;
        let enforced = insert(&w, enforced).await;
        let mut default_on = spec(&w, "default-on", false);
        default_on.default_on = true;
        let default_on = insert(&w, default_on).await;
        for global in [enforced, default_on] {
            GuardrailFixture::consent(&w.pool, w.a.org, global, &["content"])
                .await
                .unwrap();
        }
        w.publish().await;
        w.kit.grant(&["guardrail_opt_out"]).await;

        let ctx = w.a.ctx();
        let mut ask = request(&ctx, &[]);
        ask.team = TeamGuardrailFlags {
            allow_request_modification: true,
        };
        ask.fields = RequestGuardrailFields {
            guardrails: false,
            policies: false,
            disable_global_guardrails: true,
            opted_out_global_guardrails: true,
        };
        let resolved = w.resolver().resolve(&ask).await.unwrap();
        assert_eq!(sorted(names(&resolved)), ["default-on", "enforced"]);

        ask.opts = ResolveOptions {
            disable_global: false,
            opted_out: BTreeSet::from([default_on, enforced]),
        };
        let resolved = w.resolver().resolve(&ask).await.unwrap();
        assert_eq!(names(&resolved), ["enforced"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn modification_without_team_permission_is_403() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_modify").await;
        insert(&w, spec(&w, "own", true)).await;
        w.publish().await;
        let ctx = w.a.ctx();
        let named = [RequestedGuardrail {
            name: "own".to_owned(),
            extra_body: None,
        }];
        let mut ask = request(&ctx, &named);
        ask.fields.guardrails = true;
        ask.fields.policies = true;

        let refused = w.resolver().resolve(&ask).await.unwrap_err();
        assert_eq!(refused.status(), 403);
        assert_eq!(refused.code(), "guardrail_modification_forbidden");
        let GuardrailBindError::ModificationForbidden(forbidden) = refused else {
            panic!("expected a modification refusal");
        };
        assert_eq!(forbidden.fields, ["guardrails", "policies"]);

        ask.team.allow_request_modification = true;
        let resolved = w.resolver().resolve(&ask).await.unwrap();
        assert_eq!(names(&resolved), ["own"]);

        ask.team.allow_request_modification = false;
        ask.fields = RequestGuardrailFields::default();
        assert!(w.resolver().resolve(&ask).await.is_ok());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn instance_group_picks_by_weight() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_group_weight").await;
        for (name, weight) in [("light-1", 1), ("light-2", 1), ("heavy", 8)] {
            let mut member = spec(&w, name, true);
            member.default_on = true;
            member.group_name = Some("replicas".to_owned());
            member.weight = weight;
            insert(&w, member).await;
        }
        w.publish().await;

        let ctx = w.a.ctx();
        let resolver = w.resolver();
        let mut counts = std::collections::BTreeMap::<String, u32>::new();
        for _ in 0..10_000 {
            let picked = names(&resolver.resolve(&request(&ctx, &[])).await.unwrap());
            assert_eq!(picked.len(), 1);
            *counts.entry(picked[0].clone()).or_default() += 1;
        }
        let share = |name: &str| f64::from(counts.get(name).copied().unwrap_or(0)) / 10_000.0;
        assert!((0.75..=0.85).contains(&share("heavy")), "{counts:?}");
        assert!((0.07..=0.13).contains(&share("light-1")), "{counts:?}");
        assert!((0.07..=0.13).contains(&share("light-2")), "{counts:?}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn instance_group_never_picks_a_zero_weight_member_and_inherits_every_source() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_group_zero").await;
        w.kit.grant(&["scoped_guardrails"]).await;
        let mut idle = spec(&w, "idle", true);
        idle.default_on = true;
        idle.group_name = Some("replicas".to_owned());
        idle.weight = 0;
        insert(&w, idle).await;
        let mut serving = spec(&w, "serving", true);
        serving.group_name = Some("replicas".to_owned());
        serving.weight = 7;
        let serving = insert(&w, serving).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), serving)
            .await
            .unwrap();
        w.publish().await;

        let ctx = w.a.ctx();
        for draw in 0..20 {
            let resolver = w.resolver_with(
                Arc::new(NoPolicySource),
                Arc::new(ManifestDrivers),
                Arc::new(FixedDraw(draw)),
            );
            let resolved = resolver.resolve(&request(&ctx, &[])).await.unwrap();
            assert_eq!(names(&resolved), ["serving"]);
            assert_eq!(
                sources(&resolved, "serving"),
                [MountSource::DefaultOn, MountSource::Team]
            );
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn instance_group_with_only_zero_weights_takes_the_lowest_id() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_group_all_zero").await;
        let mut ids = Vec::new();
        for name in ["first", "second", "third"] {
            let mut member = spec(&w, name, true);
            member.default_on = true;
            member.group_name = Some("replicas".to_owned());
            member.weight = 0;
            ids.push((insert(&w, member).await, name));
        }
        w.publish().await;
        let lowest = ids.iter().min().unwrap().1;
        let ctx = w.a.ctx();
        for draw in [0, 1, 99] {
            let resolver = w.resolver_with(
                Arc::new(NoPolicySource),
                Arc::new(ManifestDrivers),
                Arc::new(FixedDraw(draw)),
            );
            let resolved = resolver.resolve(&request(&ctx, &[])).await.unwrap();
            assert_eq!(names(&resolved), [lowest]);
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn deployment_mounts_apply_only_after_the_serving_deployment_is_known() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_deployment").await;
        let on_deployment = insert(&w, spec(&w, "on-deployment", true)).await;
        GuardrailFixture::mount(&w.pool, "deployment", w.deployment.ulid(), on_deployment)
            .await
            .unwrap();
        let on_group = insert(&w, spec(&w, "on-group", true)).await;
        GuardrailFixture::mount(&w.pool, "model_group", w.group.ulid(), on_group)
            .await
            .unwrap();
        w.publish().await;

        let mut ctx = w.a.ctx();
        ctx.model_group = Some(w.group);
        let resolver = w.resolver();
        let mut ask = request(&ctx, &[]);

        let pre = resolver.resolve(&ask).await.unwrap();
        assert_eq!(names(&pre), ["on-group"]);

        ask.stage = ResolveStage::PostCall {
            deployment: w.other_deployment,
        };
        let elsewhere = resolver.resolve(&ask).await.unwrap();
        assert_eq!(names(&elsewhere), ["on-group"]);

        ask.stage = ResolveStage::PostCall {
            deployment: w.deployment,
        };
        let post = resolver.resolve(&ask).await.unwrap();
        assert_eq!(sorted(names(&post)), ["on-deployment", "on-group"]);
        assert_eq!(sources(&post, "on-deployment"), [MountSource::Deployment]);

        ctx.model_group = None;
        let other_group = resolver.resolve(&request(&ctx, &[])).await.unwrap();
        assert!(names(&other_group).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn resolution_adds_no_pg_round_trip_per_request() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_no_pg").await;
        w.kit.grant(&["scoped_guardrails"]).await;
        let mut default_on = spec(&w, "default-on", true);
        default_on.default_on = true;
        insert(&w, default_on).await;
        let team = insert(&w, spec(&w, "team", true)).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), team)
            .await
            .unwrap();
        w.publish().await;
        let resolver = w.resolver();
        w.pool.close().await;
        w.pools.close().await.unwrap();

        let ctx = w.a.ctx();
        for _ in 0..50 {
            let resolved = resolver.resolve(&request(&ctx, &[])).await.unwrap();
            assert_eq!(names(&resolved), ["default-on", "team"]);
        }
    })
    .await;
}

#[tokio::test]
async fn resolved_set_equals_the_preview_for_equal_inputs() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_preview").await;
        w.kit.grant(&["scoped_guardrails"]).await;
        for (name, priority) in [("a", 3), ("b", 1), ("c", 2)] {
            let mut member = spec(&w, name, true);
            member.default_on = true;
            member.priority = priority;
            insert(&w, member).await;
        }
        let team = insert(&w, spec(&w, "team", true)).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), team)
            .await
            .unwrap();
        w.publish().await;
        let ctx = w.a.ctx();
        let first = resolve_ok(&w, &ctx).await;
        w.publish().await;
        let second = resolve_ok(&w, &ctx).await;
        assert_eq!(first, second);
        assert_eq!(names(&first), ["team", "b", "c", "a"]);
        w.close().await;
    })
    .await;
}

struct FixedPolicies {
    attachments: Vec<PolicyAttachment>,
    seen: Mutex<Vec<ResolveCtx>>,
}

impl PolicySource for FixedPolicies {
    fn attachments<'a>(
        &'a self,
        ctx: &'a ResolveCtx,
    ) -> BoxFuture<'a, Result<Vec<PolicyAttachment>, PolicyFailure>> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(ctx.clone());
        Box::pin(std::future::ready(Ok(self.attachments.clone())))
    }
}

fn policy_mount(guardrail: GuardrailId, priority: i32) -> MountCandidate {
    MountCandidate {
        guardrail,
        source: MountSource::Policy,
        priority,
        run_in_parallel: false,
        scan_raw_request: false,
    }
}

#[tokio::test]
async fn policy_source_returns_empty_in_p8_and_p9_can_plug_in() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_policy").await;
        let mut default_on = spec(&w, "default-on", true);
        default_on.default_on = true;
        insert(&w, default_on).await;
        let policy = insert(&w, spec(&w, "policy-owned", true)).await;
        let mut foreign = spec(&w, "foreign", false);
        foreign.owner_org = Some(w.b.org);
        let foreign = insert(&w, foreign).await;
        w.publish().await;
        let ctx = w.a.ctx();

        let empty = resolve_ok(&w, &ctx).await;
        assert_eq!(names(&empty), ["default-on"]);

        let source = Arc::new(FixedPolicies {
            attachments: vec![PolicyAttachment {
                policy: "baseline".to_owned(),
                via: "scope:default".to_owned(),
                mounts: vec![policy_mount(policy, -5), policy_mount(foreign, -9)],
                pipeline: None,
            }],
            seen: Mutex::new(Vec::new()),
        });
        let resolver = w.resolver_with(
            source.clone(),
            Arc::new(ManifestDrivers),
            Arc::new(OsRandom),
        );
        let resolved = resolver.resolve(&request(&ctx, &[])).await.unwrap();
        assert_eq!(names(&resolved), ["policy-owned", "default-on"]);
        assert_eq!(sources(&resolved, "policy-owned"), [MountSource::Policy]);
        let seen = source
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(seen, [ctx]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_scoped_guardrails_block_in_scope_requests_with_403_license_required() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_unlicensed_scoped").await;
        let on_team = insert(&w, spec(&w, "on-team", true)).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), on_team)
            .await
            .unwrap();
        let on_project = insert(&w, spec(&w, "on-project", true)).await;
        GuardrailFixture::mount(&w.pool, "project", w.a.project.ulid(), on_project)
            .await
            .unwrap();
        let on_key = insert(&w, spec(&w, "on-key", true)).await;
        GuardrailFixture::mount(&w.pool, "key", w.a.key.ulid(), on_key)
            .await
            .unwrap();
        let on_org = insert(&w, spec(&w, "on-org", true)).await;
        GuardrailFixture::mount(&w.pool, "org", w.a.org.ulid(), on_org)
            .await
            .unwrap();
        w.publish().await;

        let resolver = w.resolver();
        let by_team = w.a.ctx();
        let mut by_project = w.a.ctx();
        by_project.team = Some(w.a.other_team);
        by_project.key = None;
        let mut by_key = w.a.ctx();
        by_key.team = Some(w.a.other_team);
        by_key.project = None;
        let mut by_org = w.a.ctx();
        by_org.team = Some(w.a.other_team);
        by_org.project = None;
        by_org.key = None;

        for scoped in [&by_team, &by_project, &by_key] {
            let refused = resolver.resolve(&request(scoped, &[])).await.unwrap_err();
            assert_eq!(
                refused,
                GuardrailBindError::LicenseRequired {
                    feature: FeatureId::ScopedGuardrails
                }
            );
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );
        }
        assert_eq!(
            w.kit.counters().blocked_total(FeatureId::ScopedGuardrails),
            3
        );
        let unscoped = resolver.resolve(&request(&by_org, &[])).await.unwrap();
        assert_eq!(names(&unscoped), ["on-org"]);
        let other_org = resolver.resolve(&request(&w.b.ctx(), &[])).await.unwrap();
        assert!(names(&other_org).is_empty());
        w.close().await;
    })
    .await;
}

async fn audit_count(w: &GuardrailWorld, action: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
        action
    )
    .fetch_one(&w.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn uninstalling_a_scoped_mount_is_audited_and_allowed_then_requests_recover() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_uninstall").await;
        let on_team = insert(&w, spec(&w, "on-team", true)).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), on_team)
            .await
            .unwrap();
        w.publish().await;
        let ctx = w.a.ctx();
        let resolver = w.resolver();
        assert!(resolver.resolve(&request(&ctx, &[])).await.is_err());

        let team = w.a.team.to_string();
        let before = GatedConfig::Mounts(BTreeSet::from([team.clone()]));
        let object = GatedObject {
            kind: "team",
            id: team.clone(),
            org: Some(w.a.org),
        };
        let class = w
            .kit
            .gate()
            .check_write(
                &w.root,
                FeatureId::ScopedGuardrails,
                Some(&before),
                None,
                &object,
            )
            .await;
        assert_eq!(class, Ok(WriteClass::Delete));
        assert_eq!(audit_count(&w, "license.gated_config_narrowed").await, 1);

        GuardrailFixture::unmount(&w.pool, "team", w.a.team.ulid(), on_team)
            .await
            .unwrap();
        w.publish().await;
        let recovered = resolver.resolve(&request(&ctx, &[])).await.unwrap();
        assert!(names(&recovered).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn licensed_state_restores_scoped_mounts_without_reconfiguration() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_relicensed").await;
        let on_team = insert(&w, spec(&w, "on-team", true)).await;
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), on_team)
            .await
            .unwrap();
        w.publish().await;
        let ctx = w.a.ctx();
        let resolver = w.resolver();
        assert!(resolver.resolve(&request(&ctx, &[])).await.is_err());

        w.kit.grant(&["scoped_guardrails"]).await;
        let restored = resolver.resolve(&request(&ctx, &[])).await.unwrap();
        assert_eq!(names(&restored), ["on-team"]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_opt_out_and_dynamic_params_are_ignored_with_an_alert_not_rejected() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_skip").await;
        let mut default_on = spec(&w, "default-on", true);
        default_on.default_on = true;
        let default_on = insert(&w, default_on).await;
        let asked = insert(&w, spec(&w, "asked", true)).await;
        w.publish().await;

        let ctx = w.a.ctx();
        let body = Map::from_iter([("threshold".to_owned(), json!(1))]);
        let named = [RequestedGuardrail {
            name: "asked".to_owned(),
            extra_body: Some(body),
        }];
        let mut ask = request(&ctx, &named);
        ask.opts = ResolveOptions {
            disable_global: false,
            opted_out: BTreeSet::from([default_on]),
        };
        let resolved = w.resolver().resolve(&ask).await.unwrap();
        assert_eq!(sorted(names(&resolved)), ["asked", "default-on"]);
        assert!(resolved.overrides.is_empty());
        assert!(resolved.instances.contains_key(&asked));
        let counters = w.kit.counters();
        assert_eq!(counters.skipped_total(FeatureId::GuardrailOptOut), 1);
        assert_eq!(counters.skipped_total(FeatureId::GuardrailDynamicParams), 1);
        w.close().await;
    })
    .await;
}

/// Design A.3.13.5 `disable_global_guardrails` / `opted_out_global_guardrails` and §8.17.4
/// `guardrail_opt_out`: under the license, a key or team opt-out removes the default-on global
/// guardrail it names (an enforced one survives), and every use writes an audit row.
#[tokio::test]
async fn licensed_opt_out_removes_the_default_on_guardrail_keeps_the_enforced_one_and_audits_each_use()
 {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_opt_out_licensed").await;
        w.kit.grant(&["guardrail_opt_out"]).await;
        let mut default_on = spec(&w, "default-on", true);
        default_on.default_on = true;
        let default_on = insert(&w, default_on).await;
        let mut enforced = spec(&w, "enforced", false);
        enforced.enforced = true;
        let enforced = insert(&w, enforced).await;
        GuardrailFixture::consent(&w.pool, w.a.org, enforced, &["content"])
            .await
            .unwrap();
        w.publish().await;

        let ctx = w.a.ctx();
        let target = default_on.to_string();
        let uses = |pool: sqlx::PgPool, target: String| async move {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM audit_log WHERE target_id = $1"#,
                target
            )
            .fetch_one(&pool)
            .await
            .unwrap()
        };
        let before = uses(w.pool.clone(), target.clone()).await;
        for (round, opts) in [
            ResolveOptions {
                disable_global: false,
                opted_out: BTreeSet::from([default_on]),
            },
            ResolveOptions {
                disable_global: true,
                opted_out: BTreeSet::new(),
            },
        ]
        .into_iter()
        .enumerate()
        {
            let mut ask = request(&ctx, &[]);
            ask.opts = opts;
            let resolved = w.resolver().resolve(&ask).await.unwrap();
            assert_eq!(
                names(&resolved),
                ["enforced"],
                "the opt-out removes only the default-on guardrail (round {round})"
            );
            assert_eq!(
                uses(w.pool.clone(), target.clone()).await,
                before + i64::try_from(round).unwrap() + 1,
                "each use of the opt-out writes one audit row naming the guardrail"
            );
        }
        assert_eq!(
            w.kit.counters().skipped_total(FeatureId::GuardrailOptOut),
            0,
            "a licensed opt-out is not skipped"
        );
        let plain = w.resolver().resolve(&request(&ctx, &[])).await.unwrap();
        assert_eq!(sorted(names(&plain)), ["default-on", "enforced"]);
        assert_eq!(
            uses(w.pool.clone(), target).await,
            before + 2,
            "a request without an opt-out writes no opt-out audit row"
        );
        w.close().await;
    })
    .await;
}

struct Overridable;

const CONTENT: &[DataCategory] = &[DataCategory::Content];
const THRESHOLD: &[&str] = &["threshold"];

impl DriverFacts for Overridable {
    fn rule(&self, driver: &str) -> Option<DriverRule> {
        (driver == DRIVER).then_some(DriverRule {
            data_categories: CONTENT,
            request_overridable: THRESHOLD,
            license_feature: None,
        })
    }
}

#[tokio::test]
async fn licensed_dynamic_params_reach_only_declared_keys_and_follow_the_group_pick() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_dynamic").await;
        w.kit.grant(&["guardrail_dynamic_params"]).await;
        let mut asked = spec(&w, "asked", true);
        asked.group_name = Some("replicas".to_owned());
        asked.weight = 0;
        let asked = insert(&w, asked).await;
        let mut replica = spec(&w, "replica", true);
        replica.group_name = Some("replicas".to_owned());
        replica.default_on = true;
        replica.weight = 5;
        let replica = insert(&w, replica).await;
        w.publish().await;

        let ctx = w.a.ctx();
        let body = |pairs: &[(&str, Value)]| {
            Some(Map::from_iter(
                pairs.iter().map(|(k, v)| ((*k).to_owned(), v.clone())),
            ))
        };
        let resolver = w.resolver_with(
            Arc::new(NoPolicySource),
            Arc::new(Overridable),
            Arc::new(OsRandom),
        );
        let allowed = [RequestedGuardrail {
            name: "asked".to_owned(),
            extra_body: body(&[("threshold", json!(0.2))]),
        }];
        let resolved = resolver.resolve(&request(&ctx, &allowed)).await.unwrap();
        assert_eq!(names(&resolved), ["replica"]);
        assert_eq!(
            resolved.overrides.get(&replica),
            body(&[("threshold", json!(0.2))]).as_ref()
        );
        assert!(!resolved.overrides.contains_key(&asked));

        let forbidden = [RequestedGuardrail {
            name: "asked".to_owned(),
            extra_body: body(&[("threshold", json!(0.2)), ("endpoint", json!("x"))]),
        }];
        assert_eq!(
            resolver.resolve(&request(&ctx, &forbidden)).await,
            Err(GuardrailBindError::NotOverridable {
                guardrail: "asked".to_owned(),
                key: "endpoint".to_owned()
            })
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_instance_of_an_unregistered_driver_refuses_the_request() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_unknown_driver").await;
        let mut broken = InstanceSpec::new("broken", "no_such_driver", Some(w.a.org));
        broken.default_on = true;
        let broken = insert(&w, broken).await;
        w.publish().await;
        let refused = w
            .resolver()
            .resolve(&request(&w.a.ctx(), &[]))
            .await
            .unwrap_err();
        assert_eq!(
            refused,
            GuardrailBindError::UnknownDriver {
                guardrail: broken,
                driver: "no_such_driver".to_owned()
            }
        );
        assert_eq!(
            (refused.status(), refused.code()),
            (503, "guardrail_unavailable")
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn enforced_global_instance_refuses_an_unconsented_org_and_mounts_for_a_consenting_one() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_enforced_consent").await;
        let mut enforced = spec(&w, "acme-pii-guard", false);
        enforced.enforced = true;
        let enforced = insert(&w, enforced).await;
        GuardrailFixture::consent(&w.pool, w.a.org, enforced, &["content"])
            .await
            .unwrap();
        w.publish().await;

        assert_eq!(names(&resolve_ok(&w, &w.a.ctx()).await), ["acme-pii-guard"]);
        let refused = w
            .resolver()
            .resolve(&request(&w.b.ctx(), &[]))
            .await
            .expect_err("an org that did not consent is refused, not served without the guardrail");
        assert_eq!(refused, GuardrailBindError::EnforcedConsentRequired);
        assert_eq!(refused.status(), 403);
        assert_eq!(refused.code(), "guardrail_consent_required");
        assert!(!refused.to_string().contains("acme-pii-guard"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_and_key_controls_come_from_the_snapshot_and_remove_only_default_on_members() {
    bounded(async {
        let mut w = GuardrailWorld::new("gr_resolver_stored_controls").await;
        let mut enforced = spec(&w, "enforced", false);
        enforced.enforced = true;
        let enforced = insert(&w, enforced).await;
        let mut default_on = spec(&w, "default-on", false);
        default_on.default_on = true;
        let default_on = insert(&w, default_on).await;
        for global in [enforced, default_on] {
            GuardrailFixture::consent(&w.pool, w.a.org, global, &["content"])
                .await
                .unwrap();
        }
        w.kit.grant(&["guardrail_opt_out"]).await;
        w.publish().await;

        let org = w.a.org;
        let team = w.a.team;
        let closed = w.resolver().controls(org, team, false);
        assert_eq!(
            closed,
            (
                TeamGuardrailFlags {
                    allow_request_modification: false
                },
                ResolveOptions::default()
            ),
            "a team that stores nothing modifies nothing and opts out of nothing"
        );

        sqlx::query!(
            "UPDATE teams SET allow_request_modification = true, opted_out_global_guardrails = ARRAY[$2::uuid]
              WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(team.ulid()),
            litellm_infra_postgres::ids::to_uuid(default_on.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.publish().await;
        let (flags, opts) = w.resolver().controls(org, team, false);
        assert!(flags.allow_request_modification);
        assert!(!opts.disable_global);
        assert_eq!(opts.opted_out, BTreeSet::from([default_on]));
        let ctx = w.a.ctx();
        let mut ask = request(&ctx, &[]);
        ask.team = flags;
        ask.opts = opts;
        assert_eq!(
            names(&w.resolver().resolve(&ask).await.unwrap()),
            ["enforced"],
            "the opt-out removes the default_on member and never the enforced one"
        );

        let (_, key_opts) = w.resolver().controls(org, team, true);
        assert!(key_opts.disable_global, "a key that opts out disables every default_on");
        let (_, other_team) = w
            .resolver()
            .controls(org, litellm_domain::ids::TeamId::new(ulid::Ulid::new()), true);
        assert!(
            !other_team.disable_global && other_team.opted_out.is_empty(),
            "a team the snapshot does not hold gets the closed values even for an opted-out key"
        );
        w.close().await;
    })
    .await;
}
