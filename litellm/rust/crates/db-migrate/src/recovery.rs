//! Settles an unfinished attempt only when its history row and the shipped file prove whether it committed.

use crate::{
    Connector, Error, LedgerFault, MigrationSource, Row, TRANSACTION_ROLLED_BACK_LOG, Target,
    UNCONFIRMED_LOG,
    deploy::acquire,
    inert::is_inert_migration,
    ledger::{Ledger, PENDING_LOG, fields},
    policy,
};

/// Words that end, start or escape a transaction, or need to run outside one.
const TRANSACTION_CONTROL: [&str; 8] = [
    "ABORT",
    "CALL",
    "COMMIT",
    "CONCURRENTLY",
    "DO",
    "END",
    "PREPARE",
    "ROLLBACK",
];

/// Prisma's log lines for failures that roll back the whole statement.
const ROLLED_BACK_ERRORS: [&str; 2] = [
    "ERROR: deadlock detected",
    "ERROR: canceling statement due to lock timeout",
];

fn controls_transactions(source: &[u8]) -> bool {
    source
        .split(|byte| !(byte.is_ascii_alphanumeric() || *byte == b'_'))
        .any(|word| {
            TRANSACTION_CONTROL
                .iter()
                .any(|keyword| word.eq_ignore_ascii_case(keyword.as_bytes()))
        })
}

/// What the history row of one attempt says, read under the migration lock.
#[derive(Debug)]
struct Progress {
    id: String,
    checksum: String,
    steps: i32,
    logs: String,
    finished: bool,
    same_attempt: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
enum Action {
    #[strum(serialize = "finished_at")]
    Finish,
    #[strum(serialize = "rolled_back_at")]
    RollBack,
}

impl Progress {
    fn read(row: Row) -> Result<Self, LedgerFault> {
        let [id, checksum, steps, logs, finished, same_attempt] = fields(row)?;
        Ok(Self {
            id,
            checksum,
            steps: steps.parse().map_err(|_| LedgerFault::MalformedRow)?,
            logs,
            finished: finished == "true",
            same_attempt: same_attempt == "true",
        })
    }

    /// `legacy` trusts the rolled back marker an older LiteLLM build wrote without a savepoint proof.
    fn action(&self, name: &str, source: &[u8], legacy: bool) -> Option<Action> {
        if self.finished || !self.same_attempt {
            return None;
        }
        let same_sql = || policy::accepts_checksum(name, source, &self.checksum);
        match self.steps {
            0 if self.logs == PENDING_LOG && policy::checksum(source) == self.checksum => {
                Some(Action::RollBack)
            }
            1 if self.logs.trim().is_empty() && same_sql() => Some(Action::Finish),
            0 if (std::str::from_utf8(source).is_ok_and(is_inert_migration)
                || policy::is_superseded(name, &self.checksum))
                && same_sql() =>
            {
                Some(Action::RollBack)
            }
            0 if legacy
                && self
                    .logs
                    .strip_prefix(TRANSACTION_ROLLED_BACK_LOG)
                    .is_some_and(|rest| rest.starts_with('\n')) =>
            {
                Some(Action::RollBack)
            }
            0 if self.legacy_prisma_rollback(source) => Some(Action::RollBack),
            _ => None,
        }
    }

    fn legacy_prisma_rollback(&self, source: &[u8]) -> bool {
        !self.logs.starts_with(UNCONFIRMED_LOG)
            && !self.logs.starts_with(TRANSACTION_ROLLED_BACK_LOG)
            && self
                .logs
                .lines()
                .any(|line| ROLLED_BACK_ERRORS.contains(&line.trim_end()))
            && !controls_transactions(source)
            && policy::checksum(source) == self.checksum
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict<'a> {
    Settle(&'a str, Action),
    Recovered,
    /// No active row is left, so the attempt counts as recovered if it was the one an operator rolled back.
    RolledBackEarlier,
    Unrecoverable,
}

fn verdict<'a>(rows: &'a [Progress], name: &str, source: &[u8], legacy: bool) -> Verdict<'a> {
    if let [row] = rows
        && let Some(action) = row.action(name, source, legacy)
    {
        return Verdict::Settle(&row.id, action);
    }
    if !rows.iter().all(|row| row.finished) {
        return Verdict::Unrecoverable;
    }
    if rows
        .iter()
        .any(|row| policy::accepts_checksum(name, source, &row.checksum))
    {
        return Verdict::Recovered;
    }
    Verdict::RolledBackEarlier
}

/// Whether the attempt of `name` that started at `started_at` has completed or is now safe to retry.
pub async fn recover<C: Connector>(
    connector: &C,
    source: &impl MigrationSource,
    target: &Target<'_>,
    name: &str,
    started_at: Option<&str>,
    legacy: bool,
) -> Result<bool, Error> {
    let Some(source) = source.read(name)? else {
        return Ok(false);
    };
    let mut coordinator = acquire(connector, target.lock_timeout).await?;
    coordinator.batch("SET LOCAL row_security = off").await?;
    let table = Ledger::new(target.schema).table;
    let rows = coordinator
        .query(
            &format!(
                "SELECT id, checksum, applied_steps_count::text, coalesce(logs, ''),
                (finished_at IS NOT NULL)::text, ($2::text IS NULL OR started_at = $2::text::timestamptz)::text
                FROM {table} WHERE migration_name = $1::text AND rolled_back_at IS NULL FOR UPDATE"
            ),
            &[Some(name), started_at],
        )
        .await?
        .into_iter()
        .map(Progress::read)
        .collect::<Result<Vec<_>, _>>()?;
    let recovered = match verdict(&rows, name, &source, legacy) {
        Verdict::Settle(id, action) => {
            let column: &'static str = action.into();
            let settle = format!(
                "UPDATE {table} SET {column} = now() WHERE id = $1::text AND finished_at IS NULL
                AND rolled_back_at IS NULL RETURNING ''::text"
            );
            coordinator.exists(&settle, &[Some(id)]).await?
        }
        Verdict::Recovered => true,
        Verdict::RolledBackEarlier => {
            let rolled_back = format!(
                "SELECT ''::text FROM {table} WHERE migration_name = $1::text
                AND started_at = $2::text::timestamptz AND rolled_back_at IS NOT NULL"
            );
            coordinator
                .exists(&rolled_back, &[Some(name), started_at])
                .await?
        }
        Verdict::Unrecoverable => false,
    };
    coordinator.batch("COMMIT").await?;
    Ok(recovered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    const SQL: &[u8] = b"CREATE TABLE item (id int);";

    fn progress(steps: i32, logs: &str, checksum: &[u8]) -> Progress {
        Progress {
            id: "attempt".into(),
            checksum: policy::checksum(checksum),
            steps,
            logs: logs.into(),
            finished: false,
            same_attempt: true,
        }
    }

    #[rstest]
    #[case::aborted_before_commit(
        progress(0, PENDING_LOG, SQL),
        SQL,
        false,
        Some(Action::RollBack)
    )]
    #[case::changed_after_abort(progress(0, PENDING_LOG, SQL), b"SELECT 2", false, None)]
    #[case::committed(progress(1, "", SQL), SQL, false, Some(Action::Finish))]
    #[case::failed_after_checkpoint(progress(1, "permission denied", SQL), SQL, false, None)]
    #[case::different_sql(progress(1, "", SQL), b"CREATE TABLE item (id text);", false, None)]
    #[case::unexpected_steps(progress(2, "", SQL), SQL, false, None)]
    #[case::no_checkpoint(progress(0, "", SQL), SQL, false, None)]
    #[case::inert(
        progress(0, UNCONFIRMED_LOG, b"SELECT 1;"),
        b"SELECT 1;",
        false,
        Some(Action::RollBack)
    )]
    #[case::legacy_rolled_back(
        progress(0, "PostgreSQL rolled back the migration transaction.\nboom", SQL),
        SQL,
        true,
        Some(Action::RollBack)
    )]
    #[case::rolled_back_without_legacy(
        progress(0, "PostgreSQL rolled back the migration transaction.\nboom", SQL),
        SQL,
        false,
        None
    )]
    #[case::prisma_deadlock(
        progress(0, "Database error\nERROR: deadlock detected\n", SQL),
        SQL,
        false,
        Some(Action::RollBack)
    )]
    #[case::prisma_deadlock_with_commit(
        progress(0, "ERROR: deadlock detected", b"COMMIT; CREATE TABLE item (id int);"),
        b"COMMIT; CREATE TABLE item (id int);",
        false,
        None
    )]
    #[case::unconfirmed_deadlock(
        progress(
            0,
            "SQL migration may have committed independently. Verify its effects before resolving.\nERROR: deadlock detected",
            SQL
        ),
        SQL,
        false,
        None
    )]
    fn settles_only_proven_attempts(
        #[case] progress: Progress,
        #[case] source: &[u8],
        #[case] legacy: bool,
        #[case] expected: Option<Action>,
    ) {
        assert_eq!(progress.action("item", source, legacy), expected);
    }

    #[rstest]
    fn never_settles_another_or_a_finished_attempt() {
        let other = Progress {
            same_attempt: false,
            ..progress(1, "", SQL)
        };
        let finished = Progress {
            finished: true,
            ..progress(1, "", SQL)
        };
        assert_eq!(other.action("item", SQL, false), None);
        assert_eq!(finished.action("item", SQL, false), None);
    }

    #[rstest]
    #[case::finished_same_sql(vec![Progress { finished: true, ..progress(1, "", SQL) }], Verdict::Recovered)]
    #[case::finished_other_sql(vec![Progress { finished: true, ..progress(1, "", b"SELECT 2;") }], Verdict::RolledBackEarlier)]
    #[case::no_rows(vec![], Verdict::RolledBackEarlier)]
    #[case::unproven(vec![progress(0, "", SQL)], Verdict::Unrecoverable)]
    #[case::two_unfinished(vec![progress(1, "", SQL), progress(1, "", SQL)], Verdict::Unrecoverable)]
    #[case::settles(vec![progress(1, "", SQL)], Verdict::Settle("attempt", Action::Finish))]
    fn decides_from_every_active_row(
        #[case] rows: Vec<Progress>,
        #[case] expected: Verdict<'static>,
    ) {
        assert_eq!(verdict(&rows, "item", SQL, false), expected);
    }

    #[rstest]
    #[case::commit(b"CREATE TABLE a (id int); commit;", true)]
    #[case::concurrently(b"CREATE INDEX CONCURRENTLY i ON t (c);", true)]
    #[case::identifier_containing_keyword(b"CREATE TABLE do_items (ending int);", false)]
    fn finds_transaction_control_words(#[case] source: &[u8], #[case] found: bool) {
        assert_eq!(controls_transactions(source), found);
    }
}
