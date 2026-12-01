//! Runs one migration under its own history row: start, claim, run, finish. The coordinator's lock
//! fences each step, so a lost lock stops the attempt before its SQL or its completion is recorded.

use std::sync::LazyLock;

use litellm_redaction::SecretRedactor;
use tokio::time::Instant;
use uuid::Uuid;

use crate::{
    DbError, Error, LedgerFault, Session, SqlState, UNCONFIRMED_LOG, WriterRoute,
    conn::{Conn, Fault},
    ledger::{Ledger, PENDING_LOG},
    policy::{self, ReplayableIndex},
    session::identifier,
    settle::{Claim, Failed, settle},
    source::Script,
};

/// The script as one DO block, inside which PostgreSQL refuses statements that end or start a transaction.
pub(crate) const DO_BLOCK: &str = "SELECT pg_catalog.format('DO LANGUAGE plpgsql %L',
    pg_catalog.format('BEGIN EXECUTE %L; END', $1::text))";

pub(crate) static REDACTOR: LazyLock<SecretRedactor> = LazyLock::new(|| SecretRedactor::new(8));

/// Why an attempt stopped before its completion was recorded.
#[derive(Debug)]
enum Failure {
    /// PostgreSQL reported the failure and the attempt's work rolled back.
    Reported(DbError),
    /// PostgreSQL reported the failure after the script may have committed part of its work.
    Partial(DbError),
    /// The engine proved the SQL never ran.
    Unapplied(Error),
    /// The engine can prove nothing about the row, so it is left for an operator.
    Control(Error),
}

impl Failure {
    fn reported(error: DbError) -> Self {
        match &error.sqlstate {
            Some(state) if !state.is_connection() => Self::Reported(error),
            _ => Self::Control(Fault::Db(error).into()),
        }
    }

    fn partial(error: DbError) -> Self {
        match &error.sqlstate {
            Some(state) if !state.is_connection() => Self::Partial(error),
            _ => Self::Control(Fault::Db(error).into()),
        }
    }
}

impl From<Fault> for Failure {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::Db(error) => Self::reported(error),
            Fault::Timeout => Self::Control(Error::Timeout),
        }
    }
}

impl From<LedgerFault> for Failure {
    fn from(fault: LedgerFault) -> Self {
        Self::Control(fault.into())
    }
}

fn boolean(value: bool) -> &'static str {
    if value { "true" } else { "false" }
}

/// A script run inside a DO block cannot end or start transactions.
fn refuses_transaction_control(error: &DbError) -> bool {
    match &error.sqlstate {
        Some(SqlState::InvalidTransactionTermination) => true,
        Some(SqlState::FeatureNotSupported) => error
            .message
            .contains("EXECUTE of transaction commands is not implemented"),
        _ => false,
    }
}

/// One attempt owns its history row, by id, until it finishes or an operator resolves it.
struct Attempt<'a> {
    ledger: &'a Ledger<'a>,
    route: &'a WriterRoute,
    id: String,
    name: &'a str,
    index: Option<ReplayableIndex>,
    deadline: Instant,
}

impl Attempt<'_> {
    fn unpinned(&self) -> Error {
        Error::UnpinnedSchema {
            schema: self.ledger.schema.to_owned(),
        }
    }

    /// Whether the writer still has the search path it was started with, so no pooler moved it.
    async fn keeps_schema<S: Session>(&self, writer: &mut Conn<S>) -> Result<bool, Fault> {
        let pinned = writer
            .scalar(
                "SELECT (current_setting('search_path') = $1::text OR ($2::bool
                AND current_schemas(true) = ARRAY['pg_catalog', 'public']::name[]))::text",
                &[
                    Some(&self.route.search_path),
                    Some(boolean(self.ledger.schema == "public")),
                ],
            )
            .await?;
        Ok(pinned.as_deref() == Some("true"))
    }

    async fn check_lock<S: Session>(&self, coordinator: &mut Conn<S>) -> Result<(), Error> {
        Ok(coordinator.batch("SELECT 1").await?)
    }

    async fn claim<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
    ) -> Result<(), Failure> {
        let claim = format!(
            "UPDATE {} SET logs = $1::text WHERE id = $2::text AND rolled_back_at IS NULL
            AND finished_at IS NULL RETURNING set_config('litellm.migration_attempt', id, true)",
            self.ledger.table
        );
        if !writer
            .exists(&claim, &[Some(UNCONFIRMED_LOG), Some(&self.id)])
            .await?
        {
            return Err(LedgerFault::ClaimLost.into());
        }
        self.check_lock(coordinator)
            .await
            .map_err(Failure::Unapplied)
    }

    async fn finish<S: Session>(&self, writer: &mut Conn<S>) -> Result<(), Failure> {
        // COMMIT clears the transaction-local claim. Independent DDL needs a durable receipt before completion.
        let record = format!(
            "UPDATE {} SET applied_steps_count = 1, logs = NULL,
            finished_at = CASE WHEN current_setting('litellm.migration_attempt', true) = id THEN clock_timestamp() END
            WHERE id = $1::text AND applied_steps_count = 0 AND rolled_back_at IS NULL AND finished_at IS NULL
            RETURNING (finished_at IS NOT NULL)::text",
            self.ledger.table
        );
        let id = [Some(self.id.as_str())];
        let control = |fault: Fault| Failure::Control(fault.into());
        match writer
            .scalar(&record, &id)
            .await
            .map_err(control)?
            .as_deref()
        {
            Some("true") => return Ok(()),
            Some("false") => {}
            _ => return Err(LedgerFault::FinishLost.into()),
        }
        let finish = format!(
            "UPDATE {} SET finished_at = clock_timestamp() WHERE id = $1::text AND rolled_back_at IS NULL
            AND finished_at IS NULL AND applied_steps_count = 1 RETURNING ''::text",
            self.ledger.table
        );
        if !writer.exists(&finish, &id).await.map_err(control)? {
            return Err(LedgerFault::FinishLost.into());
        }
        Ok(())
    }

    /// Runs the SQL tagged with the attempt id, and cancels it from the coordinator when the deadline passes.
    async fn run_sql<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        sql: &str,
    ) -> Result<(), Fault> {
        let tag = format!("/*litellm-migration:{}*/", self.id);
        writer
            .batch_or_cancel(&format!("{tag} {sql}"), self.cancel(coordinator, &tag))
            .await
    }

    /// Best effort. A statement the server does not cancel ends the attempt as a timeout.
    async fn cancel<S: Session>(&self, coordinator: &mut Conn<S>, tag: &str) {
        coordinator.clean_up_soon();
        if coordinator
            .batch("SELECT pg_stat_clear_snapshot()")
            .await
            .is_err()
        {
            return;
        }
        let cancel = coordinator
            .query(
                "SELECT pg_cancel_backend(pid)::text FROM pg_stat_activity WHERE datname = current_database()
                AND pid <> pg_backend_pid() AND ((state = 'active' AND starts_with(query, $1::text))
                OR (state = 'disabled' AND application_name = $2::text))",
                &[Some(tag), Some(&self.route.application_name)],
            )
            .await;
        if let Err(fault) = cancel {
            tracing::warn!(
                ?fault,
                migration = self.name,
                "could not cancel the migration statement"
            );
        }
    }

    async fn transactional<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        script: &str,
    ) -> Result<(), Failure> {
        let remaining = self
            .deadline
            .saturating_duration_since(Instant::now())
            .as_millis()
            .clamp(1, i32::MAX as u128)
            .to_string();
        writer
            .query(
                "SELECT set_config('statement_timeout', least(nullif(setting, '0')::bigint, $1::bigint)::text, true)
                FROM pg_settings WHERE name = 'statement_timeout'",
                &[Some(&remaining)],
            )
            .await?;
        self.claim(writer, coordinator).await?;
        let savepoint = identifier(&format!("litellm_{}", self.id));
        writer.batch(&format!("SAVEPOINT {savepoint}")).await?;
        let pinned = self.keeps_schema(writer).await?;
        writer
            .batch(&format!(
                "SET LOCAL search_path TO {}",
                identifier(self.ledger.schema)
            ))
            .await?;
        let wrapped;
        let statement = if pinned {
            script
        } else {
            wrapped = writer
                .scalar(DO_BLOCK, &[Some(script)])
                .await?
                .ok_or(LedgerFault::MalformedRow)?;
            &wrapped
        };
        let rollback = format!("ROLLBACK TO SAVEPOINT {savepoint}");
        match self.run_sql(writer, coordinator, statement).await {
            Ok(()) => {}
            Err(Fault::Timeout) => return Err(Failure::Control(Error::Timeout)),
            Err(Fault::Db(error)) => {
                writer.clean_up_soon();
                if !pinned && refuses_transaction_control(&error) {
                    return Err(Failure::Unapplied(self.unpinned()));
                }
                // A script may end the attempt's transaction itself. Only reaching the savepoint proves its work
                // can still roll back.
                return Err(match writer.batch(&rollback).await {
                    Ok(()) => Failure::reported(error),
                    Err(_) => Failure::partial(error),
                });
            }
        }
        if let Err(cause) = self.check_lock(coordinator).await {
            writer.clean_up_soon();
            return Err(match writer.batch(&rollback).await {
                Ok(()) => Failure::Unapplied(cause),
                Err(_) => Failure::Control(cause),
            });
        }
        self.finish(writer).await
    }

    async fn verify_index<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        index: ReplayableIndex,
    ) -> Result<(), Failure> {
        writer
            .batch(
                "BEGIN; SET LOCAL quote_all_identifiers = off; SET LOCAL search_path TO pg_catalog",
            )
            .await?;
        let valid = writer
            .scalar(
                "SELECT i.indisvalid::text FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                JOIN pg_class t ON t.oid = i.indrelid JOIN pg_namespace n ON n.oid = c.relnamespace
                CROSS JOIN LATERAL (SELECT pg_get_indexdef(i.indexrelid) AS actual,
                format('CREATE INDEX %I ON %I.%I USING %s', c.relname, n.nspname, t.relname, $1::text) AS expected) d
                WHERE n.nspname = $2::text AND c.relname = $3::text AND t.relname = $4::text
                AND pg_get_expr(i.indpred, i.indrelid) IS NOT DISTINCT FROM $5::text
                AND (actual = expected OR starts_with(actual, expected || ' WHERE ')
                OR starts_with(actual, expected || ' WITH (') OR starts_with(actual, expected || ' TABLESPACE '))",
                &[
                    Some(index.definition),
                    Some(self.ledger.schema),
                    Some(index.name),
                    Some(index.table),
                    index.predicate,
                ],
            )
            .await?;
        writer.batch("COMMIT").await?;
        match valid.as_deref() {
            Some("true") => Ok(()),
            Some(_) => Ok(self
                .run_sql(
                    writer,
                    coordinator,
                    &format!(
                        "REINDEX INDEX CONCURRENTLY {}.{}",
                        identifier(self.ledger.schema),
                        identifier(index.name)
                    ),
                )
                .await?),
            None => Err(Failure::Control(Error::MissingIndex {
                schema: self.ledger.schema.to_owned(),
                index: index.name,
                table: index.table,
            })),
        }
    }

    /// Runs a script PostgreSQL refuses inside a transaction, such as a concurrent index build. The claim commits
    /// first, and the coordinator holds the row until the SQL ends.
    async fn standalone<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        script: &str,
    ) -> Result<(), Failure> {
        writer.batch("BEGIN").await?;
        if !self.keeps_schema(writer).await? {
            return Err(Failure::Unapplied(self.unpinned()));
        }
        writer.prepare(script).await?;
        self.claim(writer, coordinator).await?;
        writer.batch("COMMIT").await?;
        coordinator.batch("SAVEPOINT before_standalone").await?;
        let result = self.fenced(writer, coordinator, script).await;
        if result.is_err() {
            coordinator.clean_up_soon();
        }
        coordinator
            .batch("ROLLBACK TO SAVEPOINT before_standalone; RELEASE SAVEPOINT before_standalone")
            .await
            .map_err(|fault| Failure::Control(fault.into()))?;
        result?;
        self.finish(writer).await
    }

    async fn fenced<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        script: &str,
    ) -> Result<(), Failure> {
        let fence = format!(
            "SELECT ''::text FROM {} WHERE id = $1::text AND logs = $2::text AND finished_at IS NULL
            AND rolled_back_at IS NULL FOR UPDATE",
            self.ledger.table
        );
        if !coordinator
            .exists(&fence, &[Some(&self.id), Some(UNCONFIRMED_LOG)])
            .await?
        {
            return Err(LedgerFault::ClaimLost.into());
        }
        // Ends the fence query's snapshot, which a concurrent index build would otherwise wait for.
        self.check_lock(coordinator)
            .await
            .map_err(Failure::Control)?;
        self.run_sql(writer, coordinator, script).await?;
        match self.index {
            Some(index) => self.verify_index(writer, coordinator, index).await,
            None => Ok(()),
        }
    }

    async fn run<A: Session, B: Session>(
        &self,
        writer: &mut Conn<A>,
        coordinator: &mut Conn<B>,
        script: &str,
    ) -> Result<(), Failure> {
        writer.batch("BEGIN").await?;
        match self.transactional(writer, coordinator, script).await {
            Ok(()) => Ok(writer.batch("COMMIT").await?),
            Err(Failure::Reported(error))
                if error.sqlstate == Some(SqlState::ActiveSqlTransaction) =>
            {
                writer.clean_up_soon();
                writer
                    .batch("ROLLBACK")
                    .await
                    .map_err(|fault| Failure::Control(fault.into()))?;
                writer.set_deadline(self.deadline);
                self.standalone(writer, coordinator, script).await
            }
            Err(failure) => Err(failure),
        }
    }

    /// Records what PostgreSQL proved about the failure and returns the error for the caller.
    async fn failed<S: Session>(&self, writer: &mut Conn<S>, failure: Failure) -> Error {
        let (error, detail) = match failure {
            Failure::Control(error) => return error,
            Failure::Unapplied(error) => (error, None),
            Failure::Reported(source) => self.migration_failed(source, false),
            Failure::Partial(source) => self.migration_failed(source, true),
        };
        writer.clean_up_soon();
        if writer.batch("ROLLBACK").await.is_err() {
            return error;
        }
        let failed = detail.as_ref().map_or(Failed::Unapplied, Detail::failed);
        let rebuilds_index = self.index.is_some();
        let released = settle(failed, Claim::Released, rebuilds_index);
        let held = settle(failed, Claim::Held, rebuilds_index);
        let record = format!(
            "UPDATE {} SET logs = CASE WHEN logs = $7::text THEN $1::text ELSE $2::text END,
            rolled_back_at = CASE WHEN (CASE WHEN logs = $7::text THEN $3::bool ELSE $4::bool END) THEN now() END
            WHERE id = $5::text AND logs IN ($6::text, $7::text) AND applied_steps_count = 0
            AND rolled_back_at IS NULL AND finished_at IS NULL",
            self.ledger.table
        );
        let params = [
            released.logs.as_deref(),
            held.logs.as_deref(),
            Some(boolean(released.rolled_back)),
            Some(boolean(held.rolled_back)),
            Some(self.id.as_str()),
            Some(UNCONFIRMED_LOG),
            Some(PENDING_LOG),
        ];
        match writer.query(&record, &params).await {
            Ok(_) => error,
            Err(fault) => fault.into(),
        }
    }

    fn migration_failed(&self, source: DbError, partial: bool) -> (Error, Option<Detail>) {
        let text = REDACTOR.redact(&source.message);
        let retryable = !partial && source.sqlstate.as_ref().is_some_and(SqlState::is_retryable);
        let error = Error::MigrationFailed {
            name: self.name.to_owned(),
            source: DbError {
                sqlstate: source.sqlstate,
                message: text.clone(),
            },
        };
        (
            error,
            Some(Detail {
                text,
                retryable,
                partial,
            }),
        )
    }
}

/// The redacted server message of a failure PostgreSQL reported.
struct Detail {
    text: String,
    retryable: bool,
    partial: bool,
}

impl Detail {
    fn failed(&self) -> Failed<'_> {
        match self.partial {
            true => Failed::Partial { detail: &self.text },
            false => Failed::Reported {
                detail: &self.text,
                retryable: self.retryable,
            },
        }
    }
}

/// Applies `script` and marks it finished. The writer runs the SQL, the coordinator holds the migration lock.
pub(crate) async fn apply<A: Session, B: Session>(
    ledger: &Ledger<'_>,
    route: &WriterRoute,
    writer: &mut Conn<A>,
    coordinator: &mut Conn<B>,
    script: &Script,
    deadline: Instant,
) -> Result<(), Error> {
    let attempt = Attempt {
        ledger,
        route,
        id: Uuid::new_v4().to_string(),
        name: &script.name,
        index: policy::replayable_index(&script.name, &script.checksum),
        deadline,
    };
    let start = format!(
        "INSERT INTO {} (id, checksum, migration_name, logs) VALUES ($1::text, $2::text, $3::text, $4::text) RETURNING ''::text",
        ledger.table
    );
    let params = [
        Some(attempt.id.as_str()),
        Some(&script.checksum),
        Some(&script.name),
        Some(PENDING_LOG),
    ];
    if !writer.exists(&start, &params).await? {
        return Err(LedgerFault::StartNotRecorded.into());
    }
    tracing::info!(migration = script.name, "applying migration");
    let sql = script.sql.trim_start_matches('\u{feff}');
    if let Err(failure) = attempt.run(writer, coordinator, sql).await {
        return Err(attempt.failed(writer, failure).await);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::invalid_termination("2D000", "", true)]
    #[case::execute_of_commit("0A000", "EXECUTE of transaction commands is not implemented", true)]
    #[case::other_feature("0A000", "cannot do that", false)]
    #[case::syntax("42601", "", false)]
    fn recognizes_transaction_control_inside_a_do_block(
        #[case] code: &str,
        #[case] message: &str,
        #[case] refused: bool,
    ) {
        let error = DbError {
            sqlstate: Some(code.parse().unwrap()),
            message: message.into(),
        };
        assert_eq!(refuses_transaction_control(&error), refused);
    }
}
