//! Workflow runs, their event log and messages (plan P9 Task 19, design §8.23.14) on the rig's
//! real PostgreSQL. The callers are copies of the rig's principal that carry other users, teams,
//! organizations, roles and key scopes.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_app::UlidGen;
use litellm_app::admin::Actor;
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::workflows::{
    NewEventRequest, NewMessageRequest, NewRunRequest, RunListQuery, RunPatch, WorkflowAdminFlows,
    WorkflowError, WorkflowFlows, WorkflowService,
};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, OrgId, ServiceAccountId, TeamId, UserId, WorkflowRunId};
use litellm_domain::platform::workflow::RunStatus;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::workflows::PgWorkflowRepo;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

type Svc = WorkflowService<PgWorkflowRepo, UlidGen>;

struct Env {
    rig: Rig,
    svc: Arc<Svc>,
    pool: PgPool,
    owner: Arc<Principal>,
}

async fn env(case: &str) -> Env {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let svc = Arc::new(WorkflowService::new(
        PgWorkflowRepo::new(rig.pools()),
        UlidGen,
    ));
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

async fn add_org(env: &Env, name: &str) -> OrgId {
    let id = OrgId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        to_uuid(id.ulid()),
        name
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

async fn add_team(env: &Env, org: OrgId, name: &str) -> TeamId {
    let id = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        to_uuid(org.ulid()),
        name
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

fn grant(role: Role, scope: RoleScope) -> RoleGrant {
    RoleGrant { role, scope }
}

fn base(env: &Env) -> Principal {
    let mut principal = (*env.owner).clone();
    principal.key = Some(ApiKeyId::new(Ulid::new()));
    principal.user = None;
    principal.service_account = None;
    principal.subject.grants = Vec::new();
    principal.scopes = BTreeSet::from([KeyScope::Inference]);
    principal
}

fn user(
    env: &Env,
    id: UserId,
    team: TeamId,
    grants: Vec<RoleGrant>,
    write: bool,
) -> Arc<Principal> {
    let mut principal = base(env);
    principal.user = Some(id);
    principal.team = team;
    principal.subject.grants = grants;
    if write {
        principal.scopes.insert(KeyScope::WorkflowsWrite);
    }
    Arc::new(principal)
}

fn org_admin(env: &Env) -> Arc<Principal> {
    let grants = vec![grant(Role::OrgAdmin, RoleScope::Org(env.owner.org))];
    user(env, UserId::new(Ulid::new()), env.owner.team, grants, true)
}

fn service_account(env: &Env, team: TeamId) -> Arc<Principal> {
    let mut principal = base(env);
    principal.service_account = Some(ServiceAccountId::new(Ulid::new()));
    principal.team = team;
    principal.scopes.insert(KeyScope::WorkflowsWrite);
    Arc::new(principal)
}

fn in_org(principal: &Principal, org: OrgId, team: TeamId) -> Arc<Principal> {
    let mut moved = principal.clone();
    moved.org = org;
    moved.team = team;
    Arc::new(moved)
}

fn run_request(kind: &str) -> NewRunRequest {
    NewRunRequest {
        workflow_type: kind.to_owned(),
        input: None,
        metadata: None,
    }
}

fn event(kind: &str) -> NewEventRequest {
    NewEventRequest {
        event_type: kind.to_owned(),
        step_name: "step-1".to_owned(),
        data: None,
    }
}

fn message(role: &str, content: &str) -> NewMessageRequest {
    NewMessageRequest {
        role: role.to_owned(),
        content: content.to_owned(),
        session_id: None,
    }
}

fn runs_query() -> RunListQuery {
    RunListQuery {
        workflow_type: None,
        statuses: Vec::new(),
        limit: 250,
    }
}

async fn new_run(env: &Env, caller: &Principal, kind: &str) -> WorkflowRunId {
    env.svc
        .create_run(caller, run_request(kind))
        .await
        .unwrap()
        .id
}

async fn status_of(env: &Env, caller: &Principal, id: WorkflowRunId) -> String {
    env.svc.get_run(caller, id).await.unwrap().run.status
}

async fn next_seq(env: &Env, id: WorkflowRunId) -> i64 {
    sqlx::query_scalar!(
        "SELECT next_seq FROM workflow_runs WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_one(&env.pool)
    .await
    .unwrap()
}

async fn visible_runs(env: &Env, caller: &Principal) -> BTreeSet<WorkflowRunId> {
    env.svc
        .list_runs(caller, runs_query())
        .await
        .unwrap()
        .into_iter()
        .map(|run| run.id)
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_run_records_its_owner_team_and_payload() {
    bounded(async {
        let env = env("workflow_create").await;
        let caller = org_admin(&env);
        let created = env
            .svc
            .create_run(
                &caller,
                NewRunRequest {
                    workflow_type: "triage".to_owned(),
                    input: Some(json!({"ticket": 7})),
                    metadata: Some(json!({"source": "api"})),
                },
            )
            .await
            .unwrap();
        assert_eq!(created.status, "pending");
        assert_eq!(created.org, env.owner.org);
        assert_eq!(created.team, caller.team);
        assert_eq!(
            created.owner_principal,
            format!("user:{}", caller.user.unwrap())
        );
        assert_eq!(created.input, Some(json!({"ticket": 7})));
        assert_eq!(created.metadata, Some(json!({"source": "api"})));
        assert_eq!(created.output, None);

        let other = env
            .svc
            .create_run(&caller, run_request("triage"))
            .await
            .unwrap();
        assert_ne!(created.session_id, other.session_id);

        for kind in ["", &"t".repeat(257)] {
            let refused = env.svc.create_run(&caller, run_request(kind)).await;
            assert_eq!(refused, Err(WorkflowError::InvalidName));
        }
        let exact = json!({"b": "x".repeat(1024 * 1024 - 8)});
        assert_eq!(serde_json::to_vec(&exact).unwrap().len(), 1024 * 1024);
        let accepted = env
            .svc
            .create_run(
                &caller,
                NewRunRequest {
                    workflow_type: "t".to_owned(),
                    input: Some(exact),
                    metadata: None,
                },
            )
            .await;
        assert!(accepted.is_ok());
        let big = json!({"blob": "x".repeat(1024 * 1024)});
        for (input, metadata) in [(Some(big.clone()), None), (None, Some(big))] {
            let refused = env
                .svc
                .create_run(
                    &caller,
                    NewRunRequest {
                        workflow_type: "t".to_owned(),
                        input,
                        metadata,
                    },
                )
                .await;
            assert_eq!(refused, Err(WorkflowError::TooLarge));
        }
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_event_inserts_get_dense_monotonic_sequences_without_409() {
    bounded(async {
        let env = env("workflow_sequences").await;
        let caller = org_admin(&env);
        let id = new_run(&env, &caller, "load").await;

        let appends: Vec<_> = (0..64)
            .map(|_| {
                let (svc, caller) = (Arc::clone(&env.svc), Arc::clone(&caller));
                tokio::spawn(
                    async move { svc.append_event(&caller, id, event("step.progress")).await },
                )
            })
            .collect();
        let messages: Vec<_> = (0..16)
            .map(|index| {
                let (svc, caller) = (Arc::clone(&env.svc), Arc::clone(&caller));
                tokio::spawn(async move {
                    svc.append_message(&caller, id, message("user", &format!("m{index}")))
                        .await
                })
            })
            .collect();
        let mut sequences = Vec::new();
        for append in appends {
            sequences.push(append.await.unwrap().unwrap().sequence);
        }
        let mut message_sequences = Vec::new();
        for append in messages {
            message_sequences.push(append.await.unwrap().unwrap().sequence);
        }
        sequences.sort_unstable();
        message_sequences.sort_unstable();
        assert_eq!(sequences, (1..=64).collect::<Vec<u64>>());
        assert_eq!(message_sequences, (1..=16).collect::<Vec<u64>>());

        let listed: Vec<u64> = env
            .svc
            .list_events(&caller, id, 500)
            .await
            .unwrap()
            .iter()
            .map(|event| event.sequence)
            .collect();
        assert_eq!(listed, (1..=64).collect::<Vec<u64>>());
        assert_eq!(next_seq(&env, id).await, 65);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn event_kinds_drive_status_as_mapped_and_completed_is_patch_only() {
    bounded(async {
        let env = env("workflow_status").await;
        let caller = org_admin(&env);
        let id = new_run(&env, &caller, "flow").await;
        assert_eq!(status_of(&env, &caller, id).await, "pending");

        for (kind, expected) in [
            ("step.started", "running"),
            ("hook.waiting", "paused"),
            ("step.progress", "paused"),
            ("hook.received", "running"),
            ("step.failed", "failed"),
            ("workflow.completed", "failed"),
            ("step.completed", "failed"),
            ("step.started", "running"),
        ] {
            env.svc
                .append_event(&caller, id, event(kind))
                .await
                .unwrap();
            assert_eq!(status_of(&env, &caller, id).await, expected, "{kind}");
        }

        let patch = RunPatch {
            status: Some(RunStatus::Completed),
            output: Some(json!({"answer": 42})),
            metadata: None,
        };
        let done = env.svc.update_run(&caller, id, patch).await.unwrap();
        assert_eq!(done.status, "completed");
        assert_eq!(done.output, Some(json!({"answer": 42})));
        assert_eq!(done.metadata, None);

        let patch = RunPatch {
            status: None,
            output: None,
            metadata: Some(json!({"note": 1})),
        };
        let noted = env.svc.update_run(&caller, id, patch).await.unwrap();
        assert_eq!(
            (noted.status.as_str(), noted.output, noted.metadata),
            (
                "completed",
                Some(json!({"answer": 42})),
                Some(json!({"note": 1}))
            )
        );
        let nothing = RunPatch {
            status: None,
            output: None,
            metadata: None,
        };
        assert_eq!(
            env.svc.update_run(&caller, id, nothing).await,
            Err(WorkflowError::EmptyUpdate)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn event_insert_and_status_update_are_one_transaction() {
    bounded(async {
        let env = env("workflow_atomic").await;
        let caller = org_admin(&env);
        let id = new_run(&env, &caller, "flow").await;
        sqlx::query!(
            "CREATE FUNCTION refuse_failed() RETURNS trigger LANGUAGE plpgsql AS $$
             BEGIN
               IF NEW.status = 'failed' THEN RAISE EXCEPTION 'injected fault'; END IF;
               RETURN NEW;
             END $$"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER refuse_failed BEFORE UPDATE ON workflow_runs
               FOR EACH ROW EXECUTE FUNCTION refuse_failed()"
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let refused = env
            .svc
            .append_event(&caller, id, event("step.failed"))
            .await;
        assert_eq!(refused, Err(WorkflowError::Unavailable));
        assert!(
            env.svc
                .list_events(&caller, id, 500)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(next_seq(&env, id).await, 1);
        assert_eq!(status_of(&env, &caller, id).await, "pending");

        let next = env
            .svc
            .append_event(&caller, id, event("step.started"))
            .await
            .unwrap();
        assert_eq!(next.sequence, 1);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn writing_needs_the_workflows_write_scope_and_an_administrator_or_service_account() {
    bounded(async {
        let env = env("workflow_write_gate").await;
        let admin = org_admin(&env);
        let id = new_run(&env, &admin, "flow").await;

        let unscoped_admin = {
            let mut principal = (*admin).clone();
            principal.scopes.remove(&KeyScope::WorkflowsWrite);
            Arc::new(principal)
        };
        let plain_member = user(
            &env,
            UserId::new(Ulid::new()),
            env.owner.team,
            vec![grant(Role::Member, RoleScope::Team(env.owner.team))],
            true,
        );
        let team_admin = user(
            &env,
            UserId::new(Ulid::new()),
            env.owner.team,
            vec![grant(Role::TeamAdmin, RoleScope::Team(env.owner.team))],
            true,
        );
        let unscoped_account = {
            let mut principal = (*service_account(&env, env.owner.team)).clone();
            principal.scopes.remove(&KeyScope::WorkflowsWrite);
            Arc::new(principal)
        };
        for denied in [
            &unscoped_admin,
            &plain_member,
            &team_admin,
            &unscoped_account,
        ] {
            assert_eq!(
                env.svc
                    .create_run(denied, run_request("x"))
                    .await
                    .map(|run| run.id),
                Err(WorkflowError::Forbidden)
            );
            let patch = RunPatch {
                status: Some(RunStatus::Running),
                output: None,
                metadata: None,
            };
            assert_eq!(
                env.svc
                    .update_run(denied, id, patch)
                    .await
                    .map(|run| run.id),
                Err(WorkflowError::Forbidden)
            );
            assert_eq!(
                env.svc
                    .append_event(denied, id, event("step.started"))
                    .await
                    .map(|e| e.id),
                Err(WorkflowError::Forbidden)
            );
            assert_eq!(
                env.svc
                    .append_message(denied, id, message("user", "hi"))
                    .await
                    .map(|m| m.id),
                Err(WorkflowError::Forbidden)
            );
        }
        assert!(
            env.svc
                .list_events(&admin, id, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(status_of(&env, &admin, id).await, "pending");

        let account = service_account(&env, env.owner.team);
        let own = new_run(&env, &account, "external").await;
        env.svc
            .append_event(&account, own, event("step.started"))
            .await
            .unwrap();
        assert_eq!(status_of(&env, &account, own).await, "running");
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reads_are_scoped_to_principal_then_team_admin_then_platform_viewer() {
    bounded(async {
        let env = env("workflow_reads").await;
        let team_b = add_team(&env, env.owner.org, "team-b").await;
        let account_a = service_account(&env, env.owner.team);
        let account_a2 = service_account(&env, env.owner.team);
        let account_b = service_account(&env, team_b);
        let run_a = new_run(&env, &account_a, "flow").await;
        let run_a2 = new_run(&env, &account_a2, "flow").await;
        let run_b = new_run(&env, &account_b, "flow").await;
        env.svc
            .append_event(&account_a, run_a, event("step.started"))
            .await
            .unwrap();
        env.svc
            .append_message(&account_a, run_a, message("user", "hi"))
            .await
            .unwrap();

        assert_eq!(
            visible_runs(&env, &account_a).await,
            BTreeSet::from([run_a])
        );
        assert_eq!(
            visible_runs(&env, &account_b).await,
            BTreeSet::from([run_b])
        );

        let team_admin_a = user(
            &env,
            UserId::new(Ulid::new()),
            env.owner.team,
            vec![grant(Role::TeamAdmin, RoleScope::Team(env.owner.team))],
            false,
        );
        assert_eq!(
            visible_runs(&env, &team_admin_a).await,
            BTreeSet::from([run_a, run_a2])
        );
        assert_eq!(
            env.svc
                .list_events(&team_admin_a, run_a, 10)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            env.svc
                .list_messages(&team_admin_a, run_a, 10)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            env.svc
                .get_run(&team_admin_a, run_b)
                .await
                .map(|d| d.run.id),
            Err(WorkflowError::NotFound)
        );

        let member_a = user(
            &env,
            UserId::new(Ulid::new()),
            env.owner.team,
            vec![grant(Role::Member, RoleScope::Team(env.owner.team))],
            false,
        );
        assert!(visible_runs(&env, &member_a).await.is_empty());
        for id in [run_a, run_b] {
            assert_eq!(
                env.svc.get_run(&member_a, id).await.map(|d| d.run.id),
                Err(WorkflowError::NotFound)
            );
            assert_eq!(
                env.svc
                    .list_events(&member_a, id, 10)
                    .await
                    .map(|e| e.len()),
                Err(WorkflowError::NotFound)
            );
            assert_eq!(
                env.svc
                    .list_messages(&member_a, id, 10)
                    .await
                    .map(|m| m.len()),
                Err(WorkflowError::NotFound)
            );
        }

        let viewer = user(
            &env,
            UserId::new(Ulid::new()),
            env.owner.team,
            vec![grant(Role::PlatformViewer, RoleScope::Platform)],
            false,
        );
        assert_eq!(
            visible_runs(&env, &viewer).await,
            BTreeSet::from([run_a, run_a2, run_b])
        );
        assert_eq!(
            env.svc
                .update_run(
                    &viewer,
                    run_a,
                    RunPatch {
                        status: Some(RunStatus::Paused),
                        output: None,
                        metadata: None
                    }
                )
                .await
                .map(|run| run.id),
            Err(WorkflowError::Forbidden)
        );

        let other_org = add_org(&env, "other-org").await;
        let other_team = add_team(&env, other_org, "other-team").await;
        let foreign_admin = in_org(&org_admin(&env), other_org, other_team);
        let foreign_viewer = in_org(&viewer, other_org, other_team);
        for outsider in [&foreign_admin, &foreign_viewer] {
            assert!(visible_runs(&env, outsider).await.is_empty());
            assert_eq!(
                env.svc.get_run(outsider, run_a).await.map(|d| d.run.id),
                Err(WorkflowError::NotFound)
            );
        }
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn foreign_run_is_404() {
    bounded(async {
        let env = env("workflow_foreign").await;
        let owner = service_account(&env, env.owner.team);
        let intruder = service_account(&env, env.owner.team);
        let id = new_run(&env, &owner, "flow").await;
        let missing = WorkflowRunId::new(Ulid::new());

        for target in [id, missing] {
            assert_eq!(
                env.svc
                    .append_event(&intruder, target, event("step.failed"))
                    .await
                    .map(|e| e.id),
                Err(WorkflowError::NotFound)
            );
            assert_eq!(
                env.svc
                    .append_message(&intruder, target, message("user", "x"))
                    .await
                    .map(|m| m.id),
                Err(WorkflowError::NotFound)
            );
            let patch = RunPatch {
                status: Some(RunStatus::Failed),
                output: None,
                metadata: None,
            };
            assert_eq!(
                env.svc
                    .update_run(&intruder, target, patch)
                    .await
                    .map(|run| run.id),
                Err(WorkflowError::NotFound)
            );
        }
        assert!(
            env.svc
                .list_events(&owner, id, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            env.svc
                .list_messages(&owner, id, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(status_of(&env, &owner, id).await, "pending");
        assert_eq!(next_seq(&env, id).await, 1);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_rotation_keeps_run_access() {
    bounded(async {
        let env = env("workflow_rotation").await;
        let first = org_admin(&env);
        let id = new_run(&env, &first, "flow").await;
        let rotated = {
            let mut principal = (*first).clone();
            principal.key = Some(ApiKeyId::new(Ulid::new()));
            principal.subject.grants = Vec::new();
            principal.scopes.insert(KeyScope::WorkflowsWrite);
            Arc::new(principal)
        };
        assert_ne!(first.key, rotated.key);
        assert_eq!(
            env.svc
                .get_run(&rotated, id)
                .await
                .map(|detail| detail.run.id),
            Ok(id)
        );
        assert_eq!(visible_runs(&env, &rotated).await, BTreeSet::from([id]));

        let account = service_account(&env, env.owner.team);
        let account_run = new_run(&env, &account, "flow").await;
        let mut successor = (*account).clone();
        successor.key = Some(ApiKeyId::new(Ulid::new()));
        assert_eq!(
            visible_runs(&env, &successor).await,
            BTreeSet::from([account_run])
        );
        env.svc
            .append_event(&successor, account_run, event("step.started"))
            .await
            .unwrap();
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn limits_are_enforced_and_runs_filter_by_type_and_status_newest_first() {
    bounded(async {
        let env = env("workflow_limits").await;
        let caller = org_admin(&env);
        let first = new_run(&env, &caller, "alpha").await;
        let second = new_run(&env, &caller, "beta").await;
        let third = new_run(&env, &caller, "alpha").await;
        env.svc
            .append_event(&caller, second, event("step.started"))
            .await
            .unwrap();
        env.svc
            .append_event(&caller, third, event("step.failed"))
            .await
            .unwrap();

        let ids = |runs: Vec<litellm_app::platform::workflows::WorkflowRun>| -> Vec<WorkflowRunId> {
            runs.into_iter().map(|run| run.id).collect()
        };
        let all = env.svc.list_runs(&caller, runs_query()).await.unwrap();
        assert_eq!(ids(all), vec![third, second, first]);
        let alpha = RunListQuery {
            workflow_type: Some("alpha".to_owned()),
            ..runs_query()
        };
        assert_eq!(
            ids(env.svc.list_runs(&caller, alpha).await.unwrap()),
            vec![third, first]
        );
        let running_or_failed = RunListQuery {
            statuses: vec!["running".to_owned(), "failed".to_owned()],
            ..runs_query()
        };
        assert_eq!(
            ids(env.svc.list_runs(&caller, running_or_failed).await.unwrap()),
            vec![third, second]
        );
        let one = RunListQuery {
            limit: 1,
            ..runs_query()
        };
        assert_eq!(
            ids(env.svc.list_runs(&caller, one).await.unwrap()),
            vec![third]
        );

        for limit in [0, 251] {
            let query = RunListQuery {
                limit,
                ..runs_query()
            };
            assert_eq!(
                env.svc.list_runs(&caller, query).await,
                Err(WorkflowError::InvalidLimit)
            );
        }
        for limit in [0, 501] {
            assert_eq!(
                env.svc.list_events(&caller, first, limit).await,
                Err(WorkflowError::InvalidLimit)
            );
            assert_eq!(
                env.svc.list_messages(&caller, first, limit).await,
                Err(WorkflowError::InvalidLimit)
            );
        }
        for index in 0..3 {
            env.svc
                .append_event(&caller, first, event("step.progress"))
                .await
                .unwrap();
            env.svc
                .append_message(&caller, first, message("user", &index.to_string()))
                .await
                .unwrap();
        }
        let first_two: Vec<u64> = env
            .svc
            .list_events(&caller, first, 2)
            .await
            .unwrap()
            .iter()
            .map(|event| event.sequence)
            .collect();
        assert_eq!(first_two, vec![1, 2]);
        let contents: Vec<String> = env
            .svc
            .list_messages(&caller, first, 500)
            .await
            .unwrap()
            .into_iter()
            .map(|message| message.content)
            .collect();
        assert_eq!(contents, vec!["0", "1", "2"]);
        let latest = env
            .svc
            .get_run(&caller, first)
            .await
            .unwrap()
            .latest_event
            .unwrap();
        assert_eq!(latest.sequence, 3);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn names_and_payload_sizes_are_bounded_and_nothing_is_stored_when_refused() {
    bounded(async {
        let env = env("workflow_bounds").await;
        let caller = org_admin(&env);
        let id = new_run(&env, &caller, "flow").await;
        let long = "n".repeat(257);
        for request in [
            NewEventRequest {
                event_type: String::new(),
                ..event("x")
            },
            NewEventRequest {
                step_name: String::new(),
                ..event("x")
            },
            NewEventRequest {
                event_type: long.clone(),
                ..event("x")
            },
            NewEventRequest {
                step_name: long.clone(),
                ..event("x")
            },
        ] {
            assert_eq!(
                env.svc
                    .append_event(&caller, id, request)
                    .await
                    .map(|e| e.id),
                Err(WorkflowError::InvalidName)
            );
        }
        let big = NewEventRequest {
            data: Some(json!({"blob": "x".repeat(1024 * 1024)})),
            ..event("step.started")
        };
        assert_eq!(
            env.svc.append_event(&caller, id, big).await.map(|e| e.id),
            Err(WorkflowError::TooLarge)
        );
        assert_eq!(
            env.svc
                .append_message(&caller, id, message("", "x"))
                .await
                .map(|m| m.id),
            Err(WorkflowError::InvalidName)
        );
        assert_eq!(
            env.svc
                .append_message(&caller, id, message("user", &"c".repeat(1024 * 1024 + 1)))
                .await
                .map(|m| m.id),
            Err(WorkflowError::TooLarge)
        );
        let exact = env
            .svc
            .append_message(&caller, id, message("user", &"c".repeat(1024 * 1024)))
            .await
            .unwrap();
        assert_eq!(exact.sequence, 1);
        assert!(
            env.svc
                .list_events(&caller, id, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(next_seq(&env, id).await, 1);
        assert_eq!(status_of(&env, &caller, id).await, "pending");

        let with_data = NewEventRequest {
            data: Some(json!({"k": [1, 2]})),
            ..event("step.progress")
        };
        let stored = env.svc.append_event(&caller, id, with_data).await.unwrap();
        assert_eq!(stored.data, Some(json!({"k": [1, 2]})));
        let session = NewMessageRequest {
            session_id: Some("s-1".to_owned()),
            ..message("assistant", "ok")
        };
        let reply = env.svc.append_message(&caller, id, session).await.unwrap();
        assert_eq!(
            (reply.sequence, reply.session_id, reply.role),
            (2, Some("s-1".to_owned()), "assistant".to_owned())
        );
        env.rig.close().await;
    })
    .await;
}

fn actor(caller: Caller, grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject { caller, grants },
        audit_id: "workflows-test".to_owned(),
    }
}

fn session(user: UserId, grants: Vec<RoleGrant>) -> Actor {
    actor(Caller::Session { user }, grants)
}

async fn admin_visible(
    env: &Env,
    reader: &Actor,
) -> Result<BTreeSet<WorkflowRunId>, WorkflowError> {
    let runs = env.svc.read_runs(reader, runs_query()).await?;
    Ok(runs.into_iter().map(|run| run.id).collect())
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn management_reads_cover_exactly_the_visible_scope_of_the_workflows_resource() {
    bounded(async {
        let env = env("workflow_admin_scope").await;
        let org_a = env.owner.org;
        let team_a = env.owner.team;
        let team_b = add_team(&env, org_a, "workflow-team-b").await;
        let org_c = add_org(&env, "workflow-org-c").await;
        let team_c = add_team(&env, org_c, "workflow-team-c").await;

        let writer = org_admin(&env);
        let writer_user = writer.user.unwrap();
        let run_a1 = new_run(&env, &writer, "triage").await;
        let run_a2 = new_run(&env, &writer, "other").await;
        let account = service_account(&env, team_b);
        let run_b = new_run(&env, &account, "triage").await;
        let foreign = in_org(&account, org_c, team_c);
        let run_c = new_run(&env, &foreign, "triage").await;
        env.svc
            .append_event(&writer, run_a1, event("step.started"))
            .await
            .unwrap();
        env.svc
            .append_message(&writer, run_a1, message("user", "hello"))
            .await
            .unwrap();

        let everyone = BTreeSet::from([run_a1, run_a2, run_b, run_c]);
        for (role, scope) in [
            (Role::PlatformViewer, RoleScope::Platform),
            (Role::PlatformAdmin, RoleScope::Platform),
        ] {
            let reader = session(UserId::new(Ulid::new()), vec![grant(role, scope)]);
            assert_eq!(
                admin_visible(&env, &reader).await,
                Ok(everyone.clone()),
                "{role:?}"
            );
        }

        let org_reader = session(
            UserId::new(Ulid::new()),
            vec![grant(Role::OrgAdmin, RoleScope::Org(org_a))],
        );
        assert_eq!(
            admin_visible(&env, &org_reader).await,
            Ok(BTreeSet::from([run_a1, run_a2, run_b]))
        );

        let team_reader = session(
            UserId::new(Ulid::new()),
            vec![grant(Role::TeamAdmin, RoleScope::Team(team_b))],
        );
        assert_eq!(
            admin_visible(&env, &team_reader).await,
            Ok(BTreeSet::from([run_b]))
        );
        let team_and_own = session(
            writer_user,
            vec![grant(Role::TeamAdmin, RoleScope::Team(team_b))],
        );
        assert_eq!(
            admin_visible(&env, &team_and_own).await,
            Ok(BTreeSet::from([run_b])),
            "a team administrator reads its team's runs, not the runs it owns in another team"
        );

        let owner_member = session(
            writer_user,
            vec![grant(Role::Member, RoleScope::Team(team_a))],
        );
        assert_eq!(
            admin_visible(&env, &owner_member).await,
            Ok(BTreeSet::from([run_a1, run_a2]))
        );
        let other_member = session(
            UserId::new(Ulid::new()),
            vec![grant(Role::Member, RoleScope::Team(team_a))],
        );
        assert_eq!(
            admin_visible(&env, &other_member).await,
            Ok(BTreeSet::new())
        );

        for (role, scope) in [
            (Role::Viewer, RoleScope::Team(team_a)),
            (Role::BillingAdmin, RoleScope::Platform),
        ] {
            let reader = session(UserId::new(Ulid::new()), vec![grant(role, scope)]);
            assert_eq!(
                admin_visible(&env, &reader).await,
                Err(WorkflowError::Forbidden),
                "{role:?}"
            );
            assert_eq!(
                env.svc.read_run(&reader, run_a1).await.map(|d| d.run.id),
                Err(WorkflowError::Forbidden),
                "{role:?} gets 403, not a 404 that tells it nothing"
            );
        }
        let roleless = session(UserId::new(Ulid::new()), Vec::new());
        assert_eq!(
            admin_visible(&env, &roleless).await,
            Err(WorkflowError::Forbidden)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn management_reads_of_an_invisible_run_are_not_found_and_keys_need_the_read_scope() {
    bounded(async {
        let env = env("workflow_admin_hidden").await;
        let org_a = env.owner.org;
        let org_c = add_org(&env, "workflow-org-hidden").await;
        let team_c = add_team(&env, org_c, "workflow-team-hidden").await;
        let writer = org_admin(&env);
        let run_a = new_run(&env, &writer, "triage").await;
        let foreign_account = in_org(&service_account(&env, env.owner.team), org_c, team_c);
        let run_c = new_run(&env, &foreign_account, "triage").await;
        env.svc
            .append_event(&foreign_account, run_c, event("step.started"))
            .await
            .unwrap();

        let org_reader = session(
            UserId::new(Ulid::new()),
            vec![grant(Role::OrgAdmin, RoleScope::Org(org_a))],
        );
        assert_eq!(
            env.svc.read_run(&org_reader, run_c).await.map(|d| d.run.id),
            Err(WorkflowError::NotFound)
        );
        assert_eq!(
            env.svc
                .read_events(&org_reader, run_c, 10)
                .await
                .map(|e| e.len()),
            Err(WorkflowError::NotFound)
        );
        assert_eq!(
            env.svc
                .read_messages(&org_reader, run_c, 10)
                .await
                .map(|m| m.len()),
            Err(WorkflowError::NotFound)
        );
        let detail = env.svc.read_run(&org_reader, run_a).await.unwrap();
        assert_eq!(detail.run.id, run_a);

        let grants = vec![grant(Role::PlatformAdmin, RoleScope::Platform)];
        let key = |scopes: &[KeyScope]| {
            actor(
                Caller::Key {
                    key: ApiKeyId::new(Ulid::new()),
                    scopes: scopes.iter().copied().collect(),
                    owner_user: None,
                },
                grants.clone(),
            )
        };
        assert_eq!(
            admin_visible(&env, &key(&[KeyScope::Inference, KeyScope::WorkflowsWrite])).await,
            Ok(BTreeSet::new()),
            "a key without admin:read reads only the runs recorded under itself, whatever roles it carries"
        );
        assert_eq!(
            admin_visible(&env, &key(&[KeyScope::AdminRead])).await,
            Ok(BTreeSet::from([run_a, run_c]))
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn management_reads_filter_by_type_and_status_and_bound_every_limit() {
    bounded(async {
        let env = env("workflow_admin_filters").await;
        let writer = org_admin(&env);
        let triage = new_run(&env, &writer, "triage").await;
        let other = new_run(&env, &writer, "other").await;
        env.svc
            .append_event(&writer, other, event("step.failed"))
            .await
            .unwrap();
        let reader = session(
            UserId::new(Ulid::new()),
            vec![grant(Role::PlatformViewer, RoleScope::Platform)],
        );
        let ask = |workflow_type: Option<&str>, statuses: &[&str], limit: u64| RunListQuery {
            workflow_type: workflow_type.map(str::to_owned),
            statuses: statuses.iter().map(|status| (*status).to_owned()).collect(),
            limit,
        };
        let ids = |runs: Vec<litellm_app::platform::workflows::WorkflowRun>| {
            runs.into_iter().map(|run| run.id).collect::<Vec<_>>()
        };
        assert_eq!(
            ids(env
                .svc
                .read_runs(&reader, ask(Some("triage"), &[], 50))
                .await
                .unwrap()),
            [triage]
        );
        assert_eq!(
            ids(env
                .svc
                .read_runs(&reader, ask(None, &["failed", "nonsense"], 50))
                .await
                .unwrap()),
            [other]
        );
        assert_eq!(
            ids(env.svc.read_runs(&reader, ask(None, &[], 1)).await.unwrap()),
            [other],
            "newest first"
        );
        for limit in [0, 251] {
            assert_eq!(
                env.svc
                    .read_runs(&reader, ask(None, &[], limit))
                    .await
                    .map(|r| r.len()),
                Err(WorkflowError::InvalidLimit)
            );
        }
        assert_eq!(
            env.svc
                .read_events(&reader, triage, 501)
                .await
                .map(|e| e.len()),
            Err(WorkflowError::InvalidLimit)
        );
        assert_eq!(
            env.svc
                .read_messages(&reader, triage, 0)
                .await
                .map(|m| m.len()),
            Err(WorkflowError::InvalidLimit)
        );
        assert_eq!(
            env.svc
                .read_events(&reader, other, 500)
                .await
                .unwrap()
                .len(),
            1
        );
        env.rig.close().await;
    })
    .await;
}

/// A run row written directly, so that a caller that cannot write through the service can own one.
async fn raw_run(env: &Env, team: TeamId, owner: &str) -> WorkflowRunId {
    let id = WorkflowRunId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO workflow_runs (id, org_id, team_id, owner_principal, session_id, workflow_type)
         VALUES ($1, $2, $3, $4, $5, 'raw')",
        to_uuid(id.ulid()),
        to_uuid(env.owner.org.ulid()),
        to_uuid(team.ulid()),
        owner,
        format!("wfs_{}", Ulid::new())
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn own_object_reads_are_limited_to_the_teams_whose_grants_allow_them() {
    bounded(async {
        let env = env("workflow_admin_own_teams").await;
        let team_a = env.owner.team;
        let team_b = add_team(&env, env.owner.org, "workflow-own-b").await;
        let me = UserId::new(Ulid::new());
        let mine = format!("user:{me}");
        let own_a = raw_run(&env, team_a, &mine).await;
        let own_b = raw_run(&env, team_b, &mine).await;
        let other_a = raw_run(&env, team_a, "user:someone-else").await;
        let other_b = raw_run(&env, team_b, "user:someone-else").await;

        // A member of team A: its own run in team A, not its own run in team B, no one else's.
        let member = session(me, vec![grant(Role::Member, RoleScope::Team(team_a))]);
        assert_eq!(
            admin_visible(&env, &member).await,
            Ok(BTreeSet::from([own_a]))
        );
        for hidden in [own_b, other_a, other_b] {
            assert_eq!(
                env.svc.read_run(&member, hidden).await.map(|d| d.run.id),
                Err(WorkflowError::NotFound)
            );
            assert_eq!(
                env.svc
                    .read_events(&member, hidden, 10)
                    .await
                    .map(|e| e.len()),
                Err(WorkflowError::NotFound)
            );
        }
        assert_eq!(
            env.svc.read_run(&member, own_a).await.unwrap().run.id,
            own_a
        );

        // A team admin of team B: all runs of team B, not its own run in team A.
        let admin = session(me, vec![grant(Role::TeamAdmin, RoleScope::Team(team_b))]);
        assert_eq!(
            admin_visible(&env, &admin).await,
            Ok(BTreeSet::from([own_b, other_b]))
        );
        assert_eq!(
            env.svc.read_run(&admin, own_a).await.map(|d| d.run.id),
            Err(WorkflowError::NotFound)
        );

        // Member of A and team admin of B together: A's own runs and all of B's.
        let both = session(
            me,
            vec![
                grant(Role::Member, RoleScope::Team(team_a)),
                grant(Role::TeamAdmin, RoleScope::Team(team_b)),
            ],
        );
        assert_eq!(
            admin_visible(&env, &both).await,
            Ok(BTreeSet::from([own_a, own_b, other_b]))
        );

        // A viewer holds no read of workflows: nothing, and not a derived own-object read.
        let viewer = session(me, vec![grant(Role::Viewer, RoleScope::Team(team_a))]);
        assert_eq!(
            admin_visible(&env, &viewer).await,
            Err(WorkflowError::Forbidden)
        );
        assert_eq!(
            env.svc.read_run(&viewer, own_a).await.map(|d| d.run.id),
            Err(WorkflowError::Forbidden)
        );

        // A key without admin:read sees only runs recorded under that key's own principal.
        let key = ApiKeyId::new(Ulid::new());
        let keyed = raw_run(&env, team_a, &format!("key:{key}")).await;
        let key_actor = actor(
            Caller::Key {
                key,
                scopes: BTreeSet::from([KeyScope::Inference]),
                owner_user: Some(me),
            },
            vec![grant(Role::Member, RoleScope::Team(team_a))],
        );
        assert_eq!(
            admin_visible(&env, &key_actor).await,
            Ok(BTreeSet::from([keyed])),
            "not the owner's own runs, only the key's"
        );
        env.rig.close().await;
    })
    .await;
}
