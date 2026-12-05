//! Subcalls (plan P9 Task 5, design §8.23 common conventions): every call the gateway makes for a
//! request it is serving goes through the whole pipeline, keeps admission and the hard budgets,
//! and is booked as a call of its own.
//!
//! D2 exception: the upstream is the typed `StubChat` and `StubEmbeddings` of the rig, whose
//! usage the tests choose; they check this repository's admission, settlement and control flow.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use litellm_app::admission::{AdmissionFailure, JobBudget};
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{ModelGroupId, ShadowEvalJobId};
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::router::retry::RetryPolicy;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{chat, embeddings};
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::attached::call;
use crate::app::inference::rig::{Api, Rig, STUB, STUB_EMBED, chat as chat_body, closed_base};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

const MODEL: &str = "gpt-4o";
const EMBED_MODEL: &str = "text-embedding-3-small";

fn quick(fallbacks: Vec<ModelGroupId>) -> GroupPolicy {
    let mut routing = RoutingPolicy {
        retry: RetryPolicy {
            base_ms: 1,
            max_ms: 1,
            ..RetryPolicy::default()
        },
        ..RoutingPolicy::default()
    };
    routing.fallbacks.generic = fallbacks;
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

pub(crate) fn server_failure() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: Some(500),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

pub(crate) fn request(model: &str) -> chat::Request {
    serde_json::from_value(chat_body(model)).unwrap()
}

pub(crate) fn opts() -> SubCallOpts {
    SubCallOpts {
        timeout: Duration::from_secs(30),
        shape: SubCallShape::Independent,
    }
}

pub(crate) async fn stocked(name: &str, setup: Setup) -> Rig {
    stocked_with(name, setup, Vec::new()).await
}

/// As [`stocked`], with gateway plugins in the pipeline.
pub(crate) async fn stocked_with(
    name: &str,
    setup: Setup,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
) -> Rig {
    let mut rig = Rig::open_full(name, setup, false, plugins).await;
    let backup = rig
        .group("backup", ModelGroupKind::Exact, quick(Vec::new()))
        .await;
    rig.deployment(backup, STUB, closed_base(), MODEL).await;
    let chat_group = rig
        .group("chat", ModelGroupKind::Exact, quick(vec![backup]))
        .await;
    rig.deployment(chat_group, STUB, closed_base(), MODEL).await;
    rig.deployment(chat_group, STUB, closed_base(), MODEL).await;
    let embed_group = rig
        .group("embed", ModelGroupKind::Exact, quick(Vec::new()))
        .await;
    rig.deployment(embed_group, STUB_EMBED, closed_base(), EMBED_MODEL)
        .await;
    rig.publish().await;
    rig
}

/// The parent is a request the gateway has really admitted: the ledger refuses a child of an
/// operation it never saw.
pub(crate) async fn parent_of(rig: &Rig, origin: UsageOrigin) -> SubCallParent {
    let (request_id, outcome) = call(rig, chat_body("chat")).await;
    outcome.unwrap();
    rig.stub.calls.store(0, Ordering::SeqCst);
    let inbound = rig.inbound(json!({}), &[]);
    let principal: Arc<Principal> = rig
        .services()
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap();
    SubCallParent {
        principal,
        request_id: Some(request_id),
        origin,
        cancel: CancellationToken::new(),
        deadline: Instant::now() + Duration::from_secs(60),
    }
}

/// Waits until no operation is left reserved or dispatched: a subcall whose caller stopped
/// waiting still runs to its settlement.
pub(crate) async fn drained(rig: &Rig) {
    for _ in 0..100 {
        let open = rig.stack.in_state("dispatched").await + rig.stack.in_state("reserved").await;
        if open == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("an operation was left open");
}

pub(crate) fn runner(rig: &Rig) -> SubCallRunner<Api> {
    SubCallRunner::new(rig.services())
}

fn same_part(part_index: u32) -> SubCallOpts {
    SubCallOpts {
        shape: SubCallShape::SamePart { part_index },
        ..opts()
    }
}

#[tokio::test]
async fn same_part_subcalls_share_the_request_id_with_increasing_part_index() {
    bounded(async {
        let rig = stocked("subcall_same_part", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::User).await;
        let request_id = to_uuid(parent.request_id.unwrap().ulid());
        for part in [1, 2] {
            runner(&rig)
                .chat(&parent, request("chat"), same_part(part))
                .await
                .unwrap();
        }
        let rows = sqlx::query!(
            r#"SELECT part_index, parent_request_id FROM spend_events WHERE request_id = $1 ORDER BY part_index"#,
            request_id
        )
        .fetch_all(rig.pg())
        .await
        .unwrap();
        let parts: Vec<i64> = rows.iter().map(|row| row.part_index).collect();
        assert_eq!(parts, [0, 1, 2]);
        assert!(rows.iter().all(|row| row.parent_request_id.is_none()));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_same_part_subcall_needs_a_parent_request_and_never_takes_part_zero() {
    bounded(async {
        let rig = stocked("subcall_same_part_refused", Setup::default()).await;
        let mut parent = parent_of(&rig, UsageOrigin::User).await;
        let outcome = runner(&rig)
            .chat(&parent, request("chat"), same_part(0))
            .await;
        assert!(
            matches!(outcome, Err(SubCallError::Internal("part_zero"))),
            "{outcome:?}"
        );
        parent.request_id = None;
        let outcome = runner(&rig)
            .chat(&parent, request("chat"), same_part(1))
            .await;
        assert!(
            matches!(
                outcome,
                Err(SubCallError::Internal("same_part_without_parent"))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn subcall_usage_event_carries_origin_and_parent_request_id() {
    bounded(async {
        let rig = stocked("subcall_origin", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        let reply = runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        assert_eq!(reply.text, "original");
        let rows = sqlx::query!(
            "SELECT origin, parent_request_id, request_id FROM spend_events WHERE parent_request_id = $1",
            to_uuid(parent.request_id.unwrap().ulid())
        )
        .fetch_all(rig.pg())
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].origin, "router_classifier");
        assert_ne!(rows[0].request_id, to_uuid(parent.request_id.unwrap().ulid()));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn subcall_bills_to_the_parent_principal_team_and_key() {
    bounded(async {
        let rig = stocked("subcall_principal", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::Judge).await;
        runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        let row = sqlx::query!(
            "SELECT org_id, team_id, key_id FROM spend_events WHERE parent_request_id = $1",
            to_uuid(parent.request_id.unwrap().ulid())
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(row.org_id, to_uuid(parent.principal.org.ulid()));
        assert_eq!(row.team_id, to_uuid(parent.principal.team.ulid()));
        assert_eq!(
            row.key_id,
            parent.principal.key.map(|key| to_uuid(key.ulid()))
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn hard_budget_denies_the_subcall_not_bypasses_it() {
    bounded(async {
        let rig = stocked(
            "subcall_budget",
            Setup {
                team_policy: Some(policy(Some(monthly("100.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        sqlx::query!("UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'")
            .execute(rig.pg())
            .await
            .unwrap();
        let outcome = runner(&rig).chat(&parent, request("chat"), opts()).await;
        assert!(
            matches!(
                outcome,
                Err(SubCallError::BudgetDenied(
                    AdmissionFailure::BudgetExceeded { .. }
                ))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

/// A leg budget as large as any call can reserve, used to learn the bound one call reserves.
async fn reserved_bound_of_one_call(
    rig: &Rig,
    runner: &SubCallRunner<Api>,
    parent: &SubCallParent,
) -> Decimal {
    let calibration = JobBudget {
        leg: ShadowEvalJobId::new(Ulid::new()),
        hard_limit: Money::new(Decimal::from(1_000_000)),
    };
    runner
        .priced_chat_completion(parent, request("chat"), opts(), Some(calibration))
        .await
        .unwrap();
    rig.stub.calls.store(0, Ordering::SeqCst);
    let bound = sqlx::query_scalar!(
        r#"SELECT upper_bound AS "bound!" FROM billing_operations
           WHERE origin = 'shadow_eval' ORDER BY created_at DESC LIMIT 1"#
    )
    .fetch_one(rig.pg())
    .await
    .unwrap();
    assert!(bound > Decimal::ZERO, "the rig must price a call: {bound}");
    bound
}

#[tokio::test]
async fn a_leg_budget_below_the_bound_of_a_call_denies_it_and_the_model_is_never_called() {
    bounded(async {
        let rig = stocked("subcall_leg_budget_denies", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::ShadowEval).await;
        let runner = runner(&rig);
        let bound = reserved_bound_of_one_call(&rig, &runner, &parent).await;
        let leg = JobBudget {
            leg: ShadowEvalJobId::new(Ulid::new()),
            hard_limit: Money::new(bound / Decimal::from(2)),
        };
        let outcome = runner
            .priced_chat_completion(&parent, request("chat"), opts(), Some(leg))
            .await;
        assert!(
            matches!(
                outcome,
                Err(SubCallError::BudgetDenied(
                    AdmissionFailure::BudgetExceeded { .. }
                ))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_leg_budget_is_never_taken_past_its_limit_by_concurrent_calls() {
    bounded(async {
        let rig = stocked("subcall_leg_budget_concurrent", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::ShadowEval).await;
        let runner = runner(&rig);
        let bound = reserved_bound_of_one_call(&rig, &runner, &parent).await;
        let limit = bound * Decimal::from(2) + bound / Decimal::from(2);
        let leg = JobBudget {
            leg: ShadowEvalJobId::new(Ulid::new()),
            hard_limit: Money::new(limit),
        };
        let outcomes =
            join_all((0..12).map(|_| {
                runner.priced_chat_completion(&parent, request("chat"), opts(), Some(leg))
            }))
            .await;
        let admitted = outcomes.iter().filter(|outcome| outcome.is_ok()).count();
        assert!(admitted >= 1, "{outcomes:?}");
        assert!(
            outcomes.iter().all(|outcome| matches!(
                outcome,
                Ok(_)
                    | Err(SubCallError::BudgetDenied(
                        AdmissionFailure::BudgetExceeded { .. }
                    ))
            )),
            "{outcomes:?}"
        );
        drained(&rig).await;
        let account = sqlx::query!(
            r#"SELECT hard_limit AS "hard_limit!", settled, reserved
               FROM budget_accounts WHERE scope_kind = 'shadow_eval_job' AND scope_id = $1"#,
            leg.leg.to_string()
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(account.hard_limit, limit);
        assert!(account.settled + account.reserved <= limit, "{account:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn subcall_never_retries_and_never_falls_back() {
    bounded(async {
        let rig = stocked("subcall_single", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        *rig.stub.fail.lock().unwrap() = Some(server_failure());
        let normal = rig.call(chat_body("chat"), &[]).await;
        assert!(normal.is_err());
        let with_retries = rig.stub.calls.swap(0, Ordering::SeqCst);
        assert!(with_retries > 1, "a normal call retries: {with_retries}");
        let outcome = runner(&rig).chat(&parent, request("chat"), opts()).await;
        assert!(
            matches!(outcome, Err(SubCallError::Upstream(_))),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn subcall_failure_is_typed_and_never_a_panic() {
    bounded(async {
        let rig = stocked("subcall_typed", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::Judge).await;
        let missing = runner(&rig)
            .chat(&parent, request("no-such-group"), opts())
            .await;
        assert!(
            matches!(missing, Err(SubCallError::Internal("model_unavailable"))),
            "{missing:?}"
        );
        let mut streaming = request("chat");
        streaming.stream = Some(true);
        let refused = runner(&rig).chat(&parent, streaming, opts()).await;
        assert!(
            matches!(
                refused,
                Err(SubCallError::Internal("streaming_not_supported"))
            ),
            "{refused:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn subcall_timeout_is_enforced_even_if_the_upstream_hangs() {
    bounded(async {
        let rig = stocked("subcall_timeout", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::Compaction).await;
        rig.pause_next_call();
        let short = SubCallOpts {
            timeout: Duration::from_millis(300),
            ..opts()
        };
        let started = Instant::now();
        let outcome = runner(&rig).chat(&parent, request("chat"), short).await;
        assert!(matches!(outcome, Err(SubCallError::Timeout)), "{outcome:?}");
        assert!(started.elapsed() < Duration::from_secs(10));
        rig.release_call();
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_expired_parent_deadline_is_a_timeout_before_any_call() {
    bounded(async {
        let rig = stocked("subcall_deadline", Setup::default()).await;
        let mut parent = parent_of(&rig, UsageOrigin::Judge).await;
        parent.deadline = Instant::now();
        let outcome = runner(&rig).chat(&parent, request("chat"), opts()).await;
        assert!(matches!(outcome, Err(SubCallError::Timeout)), "{outcome:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_parent_deadline_shorter_than_the_timeout_bounds_the_call() {
    bounded(async {
        let rig = stocked("subcall_window", Setup::default()).await;
        let mut parent = parent_of(&rig, UsageOrigin::Judge).await;
        parent.deadline = Instant::now() + Duration::from_millis(300);
        rig.pause_next_call();
        let started = Instant::now();
        let outcome = runner(&rig).chat(&parent, request("chat"), opts()).await;
        assert!(matches!(outcome, Err(SubCallError::Timeout)), "{outcome:?}");
        assert!(started.elapsed() < Duration::from_secs(10));
        rig.release_call();
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn parent_cancel_cancels_the_in_flight_subcall_and_settles_partial_evidence() {
    bounded(async {
        let rig = stocked("subcall_cancel", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        rig.pause_next_call();
        let subcalls = runner(&rig);
        let call = subcalls.chat(&parent, request("chat"), opts());
        tokio::pin!(call);
        tokio::select! {
            _ = &mut call => panic!("the paused call cannot finish"),
            () = rig.call_entered() => {}
        }
        parent.cancel.cancel();
        let outcome = call.await;
        assert!(
            matches!(outcome, Err(SubCallError::Cancelled)),
            "{outcome:?}"
        );
        rig.release_call();
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn requests_counter_counts_only_origin_user() {
    bounded(async {
        let rig = stocked("subcall_requests", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        let requests = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(requests), 0)::bigint AS "n!" FROM spend_rollups WHERE scope_type = 'team' AND period_type = 'month'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(requests, 1);
        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE kind = 'usage'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(events, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn embed_returns_float_vectors_in_input_order_as_a_child_call() {
    bounded(async {
        let rig = stocked("subcall_embed", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterEmbedding).await;
        let body = embeddings::Request {
            model: "embed".to_owned(),
            input: embeddings::Input::Texts(vec!["4".to_owned(), "9".to_owned()]),
            encoding_format: Some(embeddings::EncodingFormat::Base64),
            dimensions: None,
            user: None,
            extra: Default::default(),
        };
        let reply = runner(&rig).embed(&parent, body, opts()).await.unwrap();
        assert_eq!(reply.vectors, vec![vec![4.0_f32], vec![9.0]]);
        assert!(reply.tokens_in > 0);
        let origin = sqlx::query_scalar!(
            "SELECT origin FROM spend_events WHERE parent_request_id = $1",
            to_uuid(parent.request_id.unwrap().ulid())
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(origin, "router_embedding");
        rig.close().await;
    })
    .await;
}

#[test]
fn run_internal_does_not_accept_credentials_from_the_network() {
    let root = litellm_test_suite::workspace_root();
    let edge = std::fs::read_to_string(root.join("crates/api-http/Cargo.toml")).unwrap();
    assert!(!edge.contains("subcall"));
    let mut stack = vec![root.join("crates/api-http/src")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                assert!(
                    !source.contains("run_internal")
                        && !source.contains("app::subcall")
                        && !source.contains("InternalCall"),
                    "{}",
                    path.display()
                );
            }
        }
    }
}

fn team_row_id(rig: &Rig) -> uuid::Uuid {
    to_uuid(rig.stack.fx.team.ulid())
}

pub(crate) async fn mark_system(rig: &Rig, org: litellm_domain::ids::OrgId) -> uuid::Uuid {
    let team = sqlx::query_scalar!(
        "SELECT id FROM teams WHERE org_id = $1 ORDER BY id LIMIT 1",
        to_uuid(org.ulid())
    )
    .fetch_one(rig.pg())
    .await
    .unwrap();
    sqlx::query!("UPDATE teams SET is_system = true WHERE id = $1", team)
        .execute(rig.pg())
        .await
        .unwrap();
    team
}

async fn open_with_chat(case: &str) -> (Rig, litellm_domain::ids::ModelGroupId) {
    let rig = Rig::open(case, Setup::default()).await;
    let group = rig
        .group("chat", ModelGroupKind::Exact, quick(Vec::new()))
        .await;
    rig.deployment(group, STUB, closed_base(), MODEL).await;
    (rig, group)
}

pub(crate) fn system_parent(
    rig: &Rig,
    org: Option<litellm_domain::ids::OrgId>,
) -> Result<SubCallParent, SubCallError> {
    SubCallParent::system(
        &rig.services().snapshot.load(),
        org,
        UsageOrigin::RouterEmbedding,
        CancellationToken::new(),
        Instant::now() + Duration::from_secs(60),
    )
}

pub(crate) async fn org_system_team(rig: &Rig, org: litellm_domain::ids::OrgId) -> uuid::Uuid {
    sqlx::query_scalar!(
        "SELECT id FROM teams WHERE org_id = $1 AND is_system",
        to_uuid(org.ulid())
    )
    .fetch_one(rig.pg())
    .await
    .unwrap()
}

#[tokio::test]
async fn system_subcall_bills_org_system_for_private_resources() {
    bounded(async {
        let (mut rig, _) = open_with_chat("subcall_org_system").await;
        let org = rig.org();
        let system_team = org_system_team(&rig, org).await;
        assert_ne!(system_team, team_row_id(&rig));
        rig.publish().await;
        let parent = system_parent(&rig, Some(org)).unwrap();
        assert_eq!(to_uuid(parent.principal.team.ulid()), system_team);
        assert_eq!(
            parent.principal.via,
            litellm_domain::authz::AuthMethod::System
        );
        assert!(parent.principal.key.is_none() && parent.request_id.is_none());
        assert_eq!(
            parent.principal.scopes,
            std::collections::BTreeSet::from([litellm_domain::authz::KeyScope::Inference])
        );
        assert!(parent.principal.subject.grants.is_empty());
        runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        let row = sqlx::query!(
            "SELECT org_id, team_id, key_id, origin, parent_request_id FROM spend_events WHERE team_id = $1",
            system_team
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(row.org_id, to_uuid(org.ulid()));
        assert_eq!((row.key_id, row.parent_request_id), (None, None));
        assert_eq!(row.origin, "router_embedding");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn system_subcall_bills_platform_system_for_global_resources() {
    bounded(async {
        let (mut rig, group) = open_with_chat("subcall_platform_system").await;
        let platform = rig.other_org().await;
        let platform_team = mark_system(&rig, platform).await;
        sqlx::query!(
            "UPDATE organizations SET is_system = true WHERE id = $1",
            to_uuid(platform.ulid())
        )
        .execute(rig.pg())
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(ulid::Ulid::new()),
            to_uuid(group.ulid()),
            to_uuid(platform.ulid()),
            to_uuid(rig.stack.fx.owner.ulid())
        )
        .execute(rig.pg())
        .await
        .unwrap();
        rig.bump_org(platform).await;
        rig.publish().await;
        let parent = system_parent(&rig, None).unwrap();
        assert_eq!(parent.principal.org, platform);
        runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        let team = sqlx::query_scalar!(
            "SELECT team_id FROM spend_events WHERE origin = 'router_embedding'"
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(team, platform_team);
        assert_ne!(team, team_row_id(&rig));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn system_parent_without_a_usable_system_team_is_refused() {
    bounded(async {
        let (mut rig, _) = open_with_chat("subcall_no_system").await;
        let bare = rig.other_org().await;
        rig.bump_org(bare).await;
        rig.publish().await;
        for outcome in [system_parent(&rig, Some(bare)), system_parent(&rig, None)] {
            assert!(
                matches!(outcome, Err(SubCallError::Internal("no_system_team"))),
                "{outcome:?}"
            );
        }
        let org = rig.org();
        let team = org_system_team(&rig, org).await;
        assert!(system_parent(&rig, Some(org)).is_ok());
        sqlx::query!("UPDATE teams SET blocked = true WHERE id = $1", team)
            .execute(rig.pg())
            .await
            .unwrap();
        rig.bump_org(org).await;
        rig.publish().await;
        assert!(matches!(
            system_parent(&rig, Some(org)),
            Err(SubCallError::Internal("no_system_team"))
        ));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

mod sampling {
    //! A sampling request of an MCP server through the real inference pipeline (plan P7 Task 23,
    //! design §8.10.10): the model call is admitted and budgeted as the caller's, and booked as a
    //! child of the tool call that triggered it. The upstream model is the rig's typed stub (D2).

    use std::collections::HashSet;

    use futures_util::future::BoxFuture;
    use http::HeaderMap;
    use litellm_app::mcp::McpPrincipal;
    use litellm_app::mcp::features::{
        ModelCandidate, SamplingCall, SamplingError, SamplingModels, SamplingService,
    };
    use litellm_domain::mcp::permission::Effective;
    use litellm_ports::config::ServerFeatures;
    use serde_json::Value;

    use super::*;

    struct Listed;

    impl SamplingModels for Listed {
        fn candidates<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
        ) -> BoxFuture<'a, Result<Vec<ModelCandidate>, SamplingError>> {
            Box::pin(async {
                Ok(vec![ModelCandidate {
                    name: "chat".to_owned(),
                    cost_per_mtok: Some(1.0),
                    max_output_tokens: Some(1000),
                }])
            })
        }

        fn group_name<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
            _group: ModelGroupId,
        ) -> BoxFuture<'a, Option<String>> {
            Box::pin(async { None })
        }
    }

    fn caller(parent: &SubCallParent) -> McpPrincipal {
        McpPrincipal {
            principal: Arc::clone(&parent.principal),
            access: Effective::default(),
            upstream_credential: None,
            consumed: HashSet::new(),
            headers: HeaderMap::new(),
            client_ip: None,
            agent: None,
        }
    }

    fn params() -> Value {
        json!({
            "messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}],
            "maxTokens": 50,
            "modelPreferences": {"hints": [{"name": "chat"}]},
        })
    }

    fn features() -> ServerFeatures {
        ServerFeatures {
            allow_sampling: true,
            ..ServerFeatures::default()
        }
    }

    async fn sample(rig: &Rig, parent: &SubCallParent) -> Result<Value, SamplingError> {
        let service = SamplingService::new(
            Arc::new(Listed),
            Arc::new(runner(rig)),
            Duration::from_secs(30),
        );
        let features = features();
        let principal = caller(parent);
        service
            .handle(
                SamplingCall {
                    principal: Some(&principal),
                    features: &features,
                    parent: parent.request_id.unwrap(),
                    peer: None,
                    cancel: CancellationToken::new(),
                    deadline: Instant::now() + Duration::from_secs(60),
                },
                params(),
            )
            .await
    }

    #[tokio::test]
    async fn sampling_is_booked_as_a_child_of_the_tool_call_and_to_the_callers_team() {
        bounded(async {
            let rig = stocked("sampling_billing", Setup::default()).await;
            let parent = parent_of(&rig, UsageOrigin::User).await;
            let result = sample(&rig, &parent).await.unwrap();
            assert_eq!(result["content"]["text"], "original");
            assert_eq!(result["role"], "assistant");
            let rows = sqlx::query!(
                "SELECT origin, request_id, team_id, key_id FROM spend_events WHERE parent_request_id = $1",
                to_uuid(parent.request_id.unwrap().ulid())
            )
            .fetch_all(rig.pg())
            .await
            .unwrap();
            assert_eq!(rows.len(), 1, "one model call, one usage event");
            assert_eq!(rows[0].origin, "user");
            assert_ne!(rows[0].request_id, to_uuid(parent.request_id.unwrap().ulid()));
            assert_eq!(rows[0].team_id, to_uuid(parent.principal.team.ulid()));
            assert_eq!(
                rows[0].key_id,
                parent.principal.key.map(|key| to_uuid(key.ulid()))
            );
            rig.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn a_spent_hard_budget_refuses_sampling_and_nothing_reaches_the_model() {
        bounded(async {
            let rig = stocked(
                "sampling_budget",
                Setup {
                    team_policy: Some(policy(Some(monthly("100.00")), None)),
                    ..Setup::default()
                },
            )
            .await;
            let parent = parent_of(&rig, UsageOrigin::User).await;
            sqlx::query!(
                "UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'"
            )
            .execute(rig.pg())
            .await
            .unwrap();
            let error = sample(&rig, &parent).await.unwrap_err();
            assert_eq!(error.admission_status(), Some(402), "{error:?}");
            assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
            let rows = sqlx::query!(
                r#"SELECT count(*) AS "n!" FROM spend_events WHERE parent_request_id = $1"#,
                to_uuid(parent.request_id.unwrap().ulid())
            )
            .fetch_one(rig.pg())
            .await
            .unwrap();
            assert_eq!(rows.n, 0);
            rig.close().await;
        })
        .await;
    }
}

#[tokio::test]
async fn subcalls_are_counted_by_the_origin_of_their_usage_and_how_they_ended() {
    bounded(async {
        let rig = stocked("subcall_metric", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::Judge).await;
        runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        *rig.stub.fail.lock().unwrap() = Some(server_failure());
        let failed = runner(&rig).chat(&parent, request("chat"), opts()).await;
        assert!(
            matches!(failed, Err(SubCallError::Upstream(_))),
            "{failed:?}"
        );

        let text = rig.metrics.render();
        for outcome in ["ok", "upstream"] {
            assert!(
                text.contains(&format!(
                    r#"litellm_subcall_total{{origin="judge",outcome="{outcome}"}} 1"#
                )),
                "{outcome}: {text}"
            );
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("litellm_subcall_total{"))
                .count(),
            2,
            "the parent request is not a subcall: {text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn chat_reply_carries_the_cost_the_ledger_booked_for_that_sub_call() {
    bounded(async {
        let rig = stocked("subcall_reply_cost", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        let reply = runner(&rig)
            .chat(&parent, request("chat"), opts())
            .await
            .unwrap();
        let booked = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(cost), 0) AS "cost!" FROM spend_events WHERE kind = 'usage' AND origin = $1"#,
            UsageOrigin::RouterClassifier.name()
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        let cost = reply.cost.expect("a priced sub-call reports its cost");
        assert!(!booked.is_zero(), "the stocked chat group is priced");
        assert_eq!(cost, litellm_domain::money::Money::new(booked));
        rig.close().await;
    })
    .await;
}
