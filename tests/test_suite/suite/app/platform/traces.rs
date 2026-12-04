//! The built-in trace reads (plan P9 Task 53b) over the rig's real PostgreSQL: what each kind of
//! caller sees, the window and the pages, and that a trace outside the scope does not exist.

use std::sync::Arc;

use litellm_app::SystemClock;
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::traces::{
    NotConfiguredTraceRepo, TraceConfig, TraceError, TraceFlows, TraceService,
};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::traces::PgTraceRepo;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

const CONFIG: TraceConfig = TraceConfig {
    retention_days: 30,
    max_spans: 100,
};

type Svc = TraceService<PgTraceRepo, SystemClock>;

struct Env {
    rig: Rig,
    svc: Svc,
    pool: PgPool,
    owner: Arc<Principal>,
}

async fn env(case: &str) -> Env {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let svc = TraceService::new(
        PgTraceRepo::new(rig.pools(), std::time::Duration::from_secs(10)),
        SystemClock,
        CONFIG,
    );
    let inbound = rig.inbound(json!({}), &[]);
    let owner = rig
        .services()
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap();
    let pool = rig.pg().clone();
    Env {
        rig,
        svc,
        pool,
        owner,
    }
}

fn who(env: &Env, user: UserId, team: TeamId, grants: Vec<RoleGrant>) -> Arc<Principal> {
    let mut principal = (*env.owner).clone();
    principal.user = Some(user);
    principal.team = team;
    principal.key = None;
    principal.subject.caller = Caller::Session { user };
    principal.subject.grants = grants;
    Arc::new(principal)
}

struct Span<'a> {
    trace: &'a str,
    org: OrgId,
    team: TeamId,
    user: UserId,
    agent: Option<Ulid>,
    outcome: &'a str,
    days_ago: i32,
}

async fn span(env: &Env, s: Span<'_>) -> String {
    let id = format!("req_{}", Ulid::new());
    sqlx::query!(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, http_status,
                                   org_id, team_id, user_id, trace_id, agent_id, duration_ms, error_code)
         VALUES ($1, now() - make_interval(days => $2), 'inference', 'chat', $3, 200, $4, $5, $6, $7, $8, 12,
                 CASE WHEN $3 = 'success' THEN NULL ELSE 'upstream_failed' END)",
        id,
        s.days_ago,
        s.outcome,
        to_uuid(s.org.ulid()),
        to_uuid(s.team.ulid()),
        to_uuid(s.user.ulid()),
        s.trace,
        s.agent.map(to_uuid)
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

fn trace_ids(page: &litellm_app::platform::traces::TracePage) -> Vec<String> {
    let mut ids: Vec<String> = page.traces.iter().map(|t| t.trace_id.clone()).collect();
    ids.sort();
    ids
}

#[tokio::test]
async fn unconfigured_repo_answers_501_traces_not_configured() {
    bounded(async {
        let env = env("traces_unconfigured").await;
        let svc = TraceService::new(NotConfiguredTraceRepo, SystemClock, CONFIG);
        let me = &*env.owner;
        assert_eq!(
            svc.list(me, None, None, None, None).await.unwrap_err(),
            TraceError::NotConfigured
        );
        assert_eq!(
            svc.agents(me, None, None).await.unwrap_err(),
            TraceError::NotConfigured
        );
        assert_eq!(
            svc.trace(me, "t").await.unwrap_err(),
            TraceError::NotConfigured
        );
        assert_eq!(
            svc.span(me, "t", "s").await.unwrap_err(),
            TraceError::NotConfigured
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn scopes_decide_which_traces_exist_for_a_caller() {
    bounded(async {
        let env = env("traces_scopes").await;
        let org = env.owner.org;
        let team_a = TeamId::new(Ulid::new());
        let team_b = TeamId::new(Ulid::new());
        let alice = UserId::new(Ulid::new());
        let bob = UserId::new(Ulid::new());
        let agent = Ulid::new();
        let a1 = span(
            &env,
            Span {
                trace: "trace-a",
                org,
                team: team_a,
                user: alice,
                agent: Some(agent),
                outcome: "success",
                days_ago: 0,
            },
        )
        .await;
        let a2 = span(
            &env,
            Span {
                trace: "trace-a",
                org,
                team: team_a,
                user: alice,
                agent: Some(agent),
                outcome: "upstream_error",
                days_ago: 0,
            },
        )
        .await;
        span(
            &env,
            Span {
                trace: "trace-b",
                org,
                team: team_b,
                user: bob,
                agent: None,
                outcome: "success",
                days_ago: 0,
            },
        )
        .await;

        let platform = who(
            &env,
            alice,
            team_a,
            vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        );
        let page = env
            .svc
            .list(&platform, None, None, None, None)
            .await
            .unwrap();
        assert_eq!(trace_ids(&page), ["trace-a", "trace-b"]);
        let a = page
            .traces
            .iter()
            .find(|t| t.trace_id == "trace-a")
            .unwrap();
        assert_eq!((a.spans, a.errors), (2, 1));

        // A member owns the rows of its user only.
        let member = who(
            &env,
            alice,
            team_a,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team_a),
            }],
        );
        let mine = env.svc.list(&member, None, None, None, None).await.unwrap();
        assert_eq!(trace_ids(&mine), ["trace-a"]);
        assert_eq!(env.svc.trace(&member, "trace-a").await.unwrap().len(), 2);
        // The trace of another user is a 404, exactly like one that does not exist.
        assert_eq!(
            env.svc.trace(&member, "trace-b").await.unwrap_err(),
            TraceError::NotFound
        );
        assert_eq!(
            env.svc.trace(&member, "no-such-trace").await.unwrap_err(),
            TraceError::NotFound
        );
        // A team administrator reads its team's traces, not another team's.
        let admin_b = who(
            &env,
            bob,
            team_b,
            vec![RoleGrant {
                role: Role::TeamAdmin,
                scope: RoleScope::Team(team_b),
            }],
        );
        let theirs = env
            .svc
            .list(&admin_b, None, None, None, None)
            .await
            .unwrap();
        assert_eq!(trace_ids(&theirs), ["trace-b"]);
        // A caller with no role sees nothing of anyone else.
        let stranger = who(&env, UserId::new(Ulid::new()), team_a, vec![]);
        assert!(
            env.svc
                .list(&stranger, None, None, None, None)
                .await
                .unwrap()
                .traces
                .is_empty()
        );
        assert!(
            env.svc
                .agents(&stranger, None, None)
                .await
                .unwrap()
                .is_empty()
        );
        // Agents: the platform sees the agent's two spans in one trace.
        let agents = env.svc.agents(&platform, None, None).await.unwrap();
        assert_eq!(agents.len(), 1);
        assert_eq!(
            (agents[0].spans, agents[0].errors, agents[0].traces),
            (2, 1, 1)
        );
        // The error of a span exists only for a span that failed.
        let failed = env.svc.span_error(&member, "trace-a", &a2).await.unwrap();
        assert_eq!(failed.error_code.as_deref(), Some("upstream_failed"));
        assert_eq!(
            env.svc
                .span_error(&member, "trace-a", &a1)
                .await
                .unwrap_err(),
            TraceError::NotFound
        );
        assert_eq!(
            env.svc.span(&member, "trace-a", &a1).await.unwrap().span_id,
            a1
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn window_and_pages_are_bounded_and_the_retention_is_never_crossed() {
    bounded(async {
        let env = env("traces_window").await;
        let org = env.owner.org;
        let team = TeamId::new(Ulid::new());
        let user = UserId::new(Ulid::new());
        for (trace, days_ago) in [("t-new-1", 0), ("t-new-2", 0), ("t-old", 40)] {
            span(
                &env,
                Span {
                    trace,
                    org,
                    team,
                    user,
                    agent: None,
                    outcome: "success",
                    days_ago,
                },
            )
            .await;
        }
        let me = who(
            &env,
            user,
            team,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team),
            }],
        );
        // Beyond the 30 day retention nothing is read, even when asked for.
        let now = jiff::Timestamp::now();
        let from = now
            .checked_sub(jiff::SignedDuration::from_hours(24 * 30))
            .unwrap();
        let wide = env
            .svc
            .list(&me, Some(from), None, None, None)
            .await
            .unwrap();
        assert_eq!(trace_ids(&wide), ["t-new-1", "t-new-2"]);
        assert_eq!(
            env.svc.trace(&me, "t-old").await.unwrap_err(),
            TraceError::NotFound
        );
        // A page of one has a cursor, and the cursor reaches the other trace once.
        let first = env.svc.list(&me, None, None, None, Some(1)).await.unwrap();
        assert_eq!(first.traces.len(), 1);
        let cursor = first.next.clone().expect("a second trace exists");
        let second = env
            .svc
            .list(&me, None, None, Some(cursor), Some(1))
            .await
            .unwrap();
        assert_eq!(second.traces.len(), 1);
        assert_ne!(first.traces[0].trace_id, second.traces[0].trace_id);
        assert!(second.next.is_none());
        // The limits and the window are refused, not clamped.
        assert_eq!(
            env.svc
                .list(&me, None, None, None, Some(0))
                .await
                .unwrap_err(),
            TraceError::InvalidPage
        );
        assert_eq!(
            env.svc
                .list(&me, None, None, None, Some(201))
                .await
                .unwrap_err(),
            TraceError::InvalidPage
        );
        let long_ago = now
            .checked_sub(jiff::SignedDuration::from_hours(24 * 40))
            .unwrap();
        assert!(matches!(
            env.svc
                .list(&me, Some(long_ago), None, None, None)
                .await
                .unwrap_err(),
            TraceError::InvalidWindow(_)
        ));
        env.rig.close().await;
    })
    .await;
}

/// A span written by one key of a user in a team.
async fn key_span(env: &Env, trace: &str, key: Ulid, user: UserId, team: TeamId) {
    sqlx::query!(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, http_status,
                                   org_id, team_id, user_id, key_id, trace_id, duration_ms)
         VALUES ($1, now(), 'inference', 'chat', 'success', 200, $2, $3, $4, $5, $6, 5)",
        format!("req_{}", Ulid::new()),
        to_uuid(env.owner.org.ulid()),
        to_uuid(team.ulid()),
        to_uuid(user.ulid()),
        to_uuid(key),
        trace
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

fn as_key(env: &Env, key: Ulid, user: UserId, team: TeamId, scopes: &[KeyScope]) -> Arc<Principal> {
    let mut principal = (*env.owner).clone();
    principal.user = Some(user);
    principal.team = team;
    principal.key = Some(ApiKeyId::new(key));
    principal.subject.caller = Caller::Key {
        key: ApiKeyId::new(key),
        owner_user: Some(user),
        scopes: scopes.iter().copied().collect(),
    };
    principal.subject.grants = vec![RoleGrant {
        role: Role::Member,
        scope: RoleScope::Team(team),
    }];
    Arc::new(principal)
}

#[tokio::test]
async fn a_key_sees_its_own_traces_and_never_a_sibling_keys_or_the_owners_other_rows() {
    bounded(async {
        let env = env("traces_key_scope").await;
        let team = TeamId::new(Ulid::new());
        let other_team = TeamId::new(Ulid::new());
        let user = UserId::new(Ulid::new());
        let (mine, sibling) = (Ulid::new(), Ulid::new());
        key_span(&env, "trace-mine", mine, user, team).await;
        key_span(&env, "trace-sibling", sibling, user, team).await;
        key_span(&env, "trace-other-team", sibling, user, other_team).await;
        let key = as_key(&env, mine, user, team, &[KeyScope::Inference]);
        let page = env.svc.list(&key, None, None, None, None).await.unwrap();
        assert_eq!(trace_ids(&page), ["trace-mine"]);
        assert_eq!(
            env.svc.trace(&key, "trace-sibling").await.unwrap_err(),
            TraceError::NotFound
        );
        assert!(env.svc.agents(&key, None, None).await.unwrap().is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_member_reads_its_own_traces_only_in_the_team_that_allows_them() {
    bounded(async {
        let env = env("traces_own_team_scope").await;
        let team_a = TeamId::new(Ulid::new());
        let team_b = TeamId::new(Ulid::new());
        let user = UserId::new(Ulid::new());
        key_span(&env, "trace-in-a", Ulid::new(), user, team_a).await;
        key_span(&env, "trace-in-b", Ulid::new(), user, team_b).await;
        // Granted in team A only: the rows of the same user in team B are not its to read.
        let member = who(
            &env,
            user,
            team_a,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team_a),
            }],
        );
        let page = env.svc.list(&member, None, None, None, None).await.unwrap();
        assert_eq!(trace_ids(&page), ["trace-in-a"]);
        assert_eq!(
            env.svc.trace(&member, "trace-in-b").await.unwrap_err(),
            TraceError::NotFound
        );
        // No grant at all reads nothing, although every row carries the user's id.
        let bare = who(&env, user, team_a, vec![]);
        assert!(
            env.svc
                .list(&bare, None, None, None, None)
                .await
                .unwrap()
                .traces
                .is_empty()
        );
        assert_eq!(
            env.svc.trace(&bare, "trace-in-a").await.unwrap_err(),
            TraceError::NotFound
        );
        env.rig.close().await;
    })
    .await;
}
