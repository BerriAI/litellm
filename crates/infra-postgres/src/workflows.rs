//! Workflow runs in PostgreSQL (design §8.23.14): a run row owns the counter that numbers its
//! events, and appending takes the row's lock so concurrent appends get consecutive numbers.

use litellm_domain::ids::{EventId, OrgId, TeamId, WorkflowRunId};
use litellm_ports::platform::{
    NewWorkflowEvent, NewWorkflowMessage, NewWorkflowRun, StoredWorkflowEvent,
    StoredWorkflowMessage, StoredWorkflowRun, WorkflowReach, WorkflowRepo, WorkflowRepoError,
    WorkflowRunChange, WorkflowRunQuery, WorkflowVisible,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use sqlx::error::ErrorKind;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgWorkflowRepo {
    pool: PgPool,
}

impl PgWorkflowRepo {
    pub fn new(pools: &PgPools) -> PgWorkflowRepo {
        PgWorkflowRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> WorkflowRepoError {
    WorkflowRepoError::Db(error.to_string())
}

struct RunDbRow {
    id: Uuid,
    org_id: Uuid,
    team_id: Uuid,
    owner_principal: String,
    session_id: String,
    workflow_type: String,
    status: String,
    input: Option<serde_json::Value>,
    output: Option<serde_json::Value>,
    metadata: Option<serde_json::Value>,
    created_us: i64,
    updated_us: i64,
}

impl RunDbRow {
    fn into_run(self) -> Result<StoredWorkflowRun, WorkflowRepoError> {
        Ok(StoredWorkflowRun {
            id: WorkflowRunId::new(from_uuid(self.id)),
            org: OrgId::new(from_uuid(self.org_id)),
            team: TeamId::new(from_uuid(self.team_id)),
            owner_principal: self.owner_principal,
            session_id: self.session_id,
            workflow_type: self.workflow_type,
            status: self.status,
            input: self.input,
            output: self.output,
            metadata: self.metadata,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
        })
    }
}

struct EventDbRow {
    id: Uuid,
    run_id: Uuid,
    event_type: String,
    step_name: String,
    sequence_number: i64,
    data: Option<serde_json::Value>,
    created_us: i64,
}

impl EventDbRow {
    fn into_event(self) -> Result<StoredWorkflowEvent, WorkflowRepoError> {
        Ok(StoredWorkflowEvent {
            id: EventId::new(from_uuid(self.id)),
            run: WorkflowRunId::new(from_uuid(self.run_id)),
            event_type: self.event_type,
            step_name: self.step_name,
            sequence: u64::try_from(self.sequence_number).map_err(db)?,
            data: self.data,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
        })
    }
}

struct MessageDbRow {
    id: Uuid,
    run_id: Uuid,
    role: String,
    content: String,
    sequence_number: i64,
    session_id: Option<String>,
    created_us: i64,
}

impl MessageDbRow {
    fn into_message(self) -> Result<StoredWorkflowMessage, WorkflowRepoError> {
        Ok(StoredWorkflowMessage {
            id: EventId::new(from_uuid(self.id)),
            run: WorkflowRunId::new(from_uuid(self.run_id)),
            role: self.role,
            content: self.content,
            sequence: u64::try_from(self.sequence_number).map_err(db)?,
            session_id: self.session_id,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
        })
    }
}

struct Reach {
    all: bool,
    owner: Option<String>,
    teams: Vec<Uuid>,
}

impl Reach {
    fn of(reach: &WorkflowReach) -> Reach {
        match reach {
            WorkflowReach::Org => Reach {
                all: true,
                owner: None,
                teams: Vec::new(),
            },
            WorkflowReach::Own { owner, teams } => Reach {
                all: false,
                owner: Some(owner.clone()),
                teams: teams.iter().map(|team| to_uuid(team.ulid())).collect(),
            },
        }
    }
}

/// The predicate parameters of a management read: every run, the runs of these organizations and
/// teams, and the runs of this owner.
struct Cover {
    platform: bool,
    orgs: Vec<Uuid>,
    teams: Vec<Uuid>,
    own_owner: Option<String>,
    own_teams: Vec<Uuid>,
    principal: Option<String>,
}

impl Cover {
    fn of(visible: &WorkflowVisible) -> Cover {
        let uuids = |teams: &[TeamId]| -> Vec<Uuid> {
            teams.iter().map(|team| to_uuid(team.ulid())).collect()
        };
        Cover {
            platform: visible.platform,
            orgs: visible.orgs.iter().map(|org| to_uuid(org.ulid())).collect(),
            teams: uuids(&visible.teams),
            own_owner: visible.own.as_ref().map(|(owner, _)| owner.clone()),
            own_teams: visible
                .own
                .as_ref()
                .map(|(_, teams)| uuids(teams))
                .unwrap_or_default(),
            principal: visible.principal.clone(),
        }
    }
}

fn write_failure(error: sqlx::Error) -> WorkflowRepoError {
    match error
        .as_database_error()
        .map(sqlx::error::DatabaseError::kind)
    {
        Some(ErrorKind::ForeignKeyViolation) => WorkflowRepoError::UnknownScope,
        _ => db(error),
    }
}

async fn audit(
    tx: &mut sqlx::PgConnection,
    entry: &AuditEntry,
    action: &str,
    run: (WorkflowRunId, OrgId, TeamId),
) -> Result<(), WorkflowRepoError> {
    let what = Audited {
        action,
        target_kind: "workflow_run",
        target_id: run.0.to_string(),
        org: Some(run.1),
        team: Some(run.2),
    };
    write_audit_details(tx, entry, what, &json!({}))
        .await
        .map_err(db)
}

async fn lock_run(
    tx: &mut sqlx::PgConnection,
    org: OrgId,
    run: WorkflowRunId,
) -> Result<i64, WorkflowRepoError> {
    sqlx::query_scalar!(
        "SELECT next_seq FROM workflow_runs WHERE id = $1 AND org_id = $2 FOR UPDATE",
        to_uuid(run.ulid()),
        to_uuid(org.ulid())
    )
    .fetch_optional(tx)
    .await
    .map_err(db)?
    .ok_or(WorkflowRepoError::NotFound)
}

impl WorkflowRepo for PgWorkflowRepo {
    async fn create_run(
        &self,
        entry: &AuditEntry,
        new: &NewWorkflowRun,
    ) -> Result<StoredWorkflowRun, WorkflowRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            RunDbRow,
            r#"INSERT INTO workflow_runs (id, org_id, team_id, owner_principal, session_id,
                                          workflow_type, input, metadata)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
               RETURNING id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                         input, output, metadata,
                         (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                         (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!""#,
            to_uuid(new.id.ulid()),
            to_uuid(new.org.ulid()),
            to_uuid(new.team.ulid()),
            new.owner_principal,
            new.session_id,
            new.workflow_type,
            new.input,
            new.metadata
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_failure)?;
        audit(
            &mut tx,
            entry,
            "workflow_run.create",
            (new.id, new.org, new.team),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        row.into_run()
    }

    async fn find_run(
        &self,
        org: OrgId,
        id: WorkflowRunId,
        reach: &WorkflowReach,
    ) -> Result<Option<StoredWorkflowRun>, WorkflowRepoError> {
        let reach = Reach::of(reach);
        let row = sqlx::query_as!(
            RunDbRow,
            r#"SELECT id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                      input, output, metadata,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM workflow_runs
                WHERE id = $1 AND org_id = $2
                  AND ($3::bool OR owner_principal = $4 OR team_id = ANY($5::uuid[]))"#,
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            reach.all,
            reach.owner,
            &reach.teams
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(RunDbRow::into_run).transpose()
    }

    async fn list_runs(
        &self,
        org: OrgId,
        query: &WorkflowRunQuery,
    ) -> Result<Vec<StoredWorkflowRun>, WorkflowRepoError> {
        let reach = Reach::of(&query.reach);
        let limit = i64::try_from(query.limit).map_err(db)?;
        let rows = sqlx::query_as!(
            RunDbRow,
            r#"SELECT id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                      input, output, metadata,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM workflow_runs
                WHERE org_id = $1
                  AND ($2::bool OR owner_principal = $3 OR team_id = ANY($4::uuid[]))
                  AND ($5::text IS NULL OR workflow_type = $5)
                  AND (cardinality($6::text[]) = 0 OR status = ANY($6::text[]))
                ORDER BY created_at DESC, id DESC
                LIMIT $7"#,
            to_uuid(org.ulid()),
            reach.all,
            reach.owner,
            &reach.teams,
            query.workflow_type,
            &query.statuses,
            limit
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(RunDbRow::into_run).collect()
    }

    async fn find_visible_run(
        &self,
        id: WorkflowRunId,
        visible: &WorkflowVisible,
    ) -> Result<Option<StoredWorkflowRun>, WorkflowRepoError> {
        let cover = Cover::of(visible);
        let row = sqlx::query_as!(
            RunDbRow,
            r#"SELECT id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                      input, output, metadata,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM workflow_runs
                WHERE id = $1
                  AND ($2::bool OR org_id = ANY($3::uuid[]) OR team_id = ANY($4::uuid[])
                       OR (owner_principal = $5 AND team_id = ANY($6::uuid[]))
                       OR owner_principal = $7)"#,
            to_uuid(id.ulid()),
            cover.platform,
            &cover.orgs,
            &cover.teams,
            cover.own_owner,
            &cover.own_teams,
            cover.principal
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(RunDbRow::into_run).transpose()
    }

    async fn list_visible_runs(
        &self,
        visible: &WorkflowVisible,
        workflow_type: Option<&str>,
        statuses: &[String],
        limit: u64,
    ) -> Result<Vec<StoredWorkflowRun>, WorkflowRepoError> {
        let cover = Cover::of(visible);
        let limit = i64::try_from(limit).map_err(db)?;
        let rows = sqlx::query_as!(
            RunDbRow,
            r#"SELECT id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                      input, output, metadata,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM workflow_runs
                WHERE ($1::bool OR org_id = ANY($2::uuid[]) OR team_id = ANY($3::uuid[])
                       OR (owner_principal = $4 AND team_id = ANY($5::uuid[]))
                       OR owner_principal = $6)
                  AND ($7::text IS NULL OR workflow_type = $7)
                  AND (cardinality($8::text[]) = 0 OR status = ANY($8::text[]))
                ORDER BY created_at DESC, id DESC
                LIMIT $9"#,
            cover.platform,
            &cover.orgs,
            &cover.teams,
            cover.own_owner,
            &cover.own_teams,
            cover.principal,
            workflow_type,
            statuses,
            limit
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(RunDbRow::into_run).collect()
    }

    async fn update_run(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        id: WorkflowRunId,
        change: &WorkflowRunChange<'_>,
    ) -> Result<StoredWorkflowRun, WorkflowRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            RunDbRow,
            r#"UPDATE workflow_runs
                  SET status = COALESCE($3, status),
                      output = COALESCE($4, output),
                      metadata = COALESCE($5, metadata),
                      updated_at = now()
                WHERE id = $1 AND org_id = $2
            RETURNING id, org_id, team_id, owner_principal, session_id, workflow_type, status,
                      input, output, metadata,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!""#,
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            change.status.map(|status| status.as_str()),
            change.output,
            change.metadata
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(WorkflowRepoError::NotFound)?;
        let team = TeamId::new(from_uuid(row.team_id));
        audit(&mut tx, entry, "workflow_run.update", (id, org, team)).await?;
        tx.commit().await.map_err(db)?;
        row.into_run()
    }

    async fn append_event(
        &self,
        org: OrgId,
        run: WorkflowRunId,
        new: &NewWorkflowEvent<'_>,
    ) -> Result<StoredWorkflowEvent, WorkflowRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let sequence = lock_run(&mut tx, org, run).await?;
        let row = sqlx::query_as!(
            EventDbRow,
            r#"INSERT INTO workflow_events (id, run_id, event_type, step_name, sequence_number, data)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING id, run_id, event_type, step_name, sequence_number, data,
                         (extract(epoch from created_at) * 1000000)::bigint AS "created_us!""#,
            to_uuid(new.id.ulid()),
            to_uuid(run.ulid()),
            new.event_type,
            new.step_name,
            sequence,
            new.data
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE workflow_runs
                SET next_seq = next_seq + 1, status = COALESCE($2, status), updated_at = now()
              WHERE id = $1",
            to_uuid(run.ulid()),
            new.status.map(|status| status.as_str())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        row.into_event()
    }

    async fn list_events(
        &self,
        run: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<StoredWorkflowEvent>, WorkflowRepoError> {
        let rows = sqlx::query_as!(
            EventDbRow,
            r#"SELECT id, run_id, event_type, step_name, sequence_number, data,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM workflow_events
                WHERE run_id = $1
                ORDER BY sequence_number
                LIMIT $2"#,
            to_uuid(run.ulid()),
            i64::try_from(limit).map_err(db)?
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(EventDbRow::into_event).collect()
    }

    async fn latest_event(
        &self,
        run: WorkflowRunId,
    ) -> Result<Option<StoredWorkflowEvent>, WorkflowRepoError> {
        let row = sqlx::query_as!(
            EventDbRow,
            r#"SELECT id, run_id, event_type, step_name, sequence_number, data,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM workflow_events
                WHERE run_id = $1
                ORDER BY sequence_number DESC
                LIMIT 1"#,
            to_uuid(run.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(EventDbRow::into_event).transpose()
    }

    async fn append_message(
        &self,
        org: OrgId,
        run: WorkflowRunId,
        new: &NewWorkflowMessage<'_>,
    ) -> Result<StoredWorkflowMessage, WorkflowRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_run(&mut tx, org, run).await?;
        let row = sqlx::query_as!(
            MessageDbRow,
            r#"INSERT INTO workflow_messages (id, run_id, role, content, sequence_number, session_id)
               SELECT $1::uuid, $2::uuid, $3::text, $4::text, COALESCE(max(sequence_number), 0) + 1, $5::text
                 FROM workflow_messages WHERE run_id = $2
               RETURNING id, run_id, role, content, sequence_number, session_id,
                         (extract(epoch from created_at) * 1000000)::bigint AS "created_us!""#,
            to_uuid(new.id.ulid()),
            to_uuid(run.ulid()),
            new.role,
            new.content,
            new.session_id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        row.into_message()
    }

    async fn list_messages(
        &self,
        run: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<StoredWorkflowMessage>, WorkflowRepoError> {
        let rows = sqlx::query_as!(
            MessageDbRow,
            r#"SELECT id, run_id, role, content, sequence_number, session_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM workflow_messages
                WHERE run_id = $1
                ORDER BY sequence_number
                LIMIT $2"#,
            to_uuid(run.ulid()),
            i64::try_from(limit).map_err(db)?
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(MessageDbRow::into_message).collect()
    }
}
