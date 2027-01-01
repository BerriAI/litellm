//! The spend log repository: the spend a key, team or user logged since a window start, read when a budget window
//! counter is cold and the maintained `LiteLLM_BudgetWindowSpend` row cannot answer
//!
//! It also writes the logs. A request the gateway charges itself commits its request log and
//! its charge together (`insert_with_charges`): the logs go in first, and only a request whose
//! log was new, or that keeps no log, is charged, so a replayed flush charges a logged request
//! once and stores no `LiteLLM_SpendLogDelivery` row.
//!
//! On the spend logs ledger one commit records each request's accounting delivery in
//! `LiteLLM_SpendLogDelivery` and its request log in `LiteLLM_SpendLogs`, so a replayed flush
//! can neither charge a request twice nor lose its log. That policy mirrors
//! `SpendLogsRepository.insert_with_deliveries`: logs with no charge go in on their own;
//! deliveries go in first with `ON CONFLICT DO NOTHING`, a batch or video job that a pre-ledger
//! cost row already charged loses its delivery again, and only the logs whose delivery this
//! commit accepted are written, all inside one transaction with its own deadline.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use chrono::{DateTime, Utc};
use litellm_db::Call;
use litellm_db::Error;
use serde::Serialize;
use serde_json::{Value, value::RawValue};
use sqlx::types::Json;

use super::charges;
use super::queries;
use super::record::{ChargedWrite, SpendLogDelivery, SpendLogRecord, SpendLogWrite};
use crate::database::{Connections, DefaultSchema, Session};
use crate::{Database, Side};

const WINDOW_SPEND: Call = Call {
    call_type: "group_by",
    table: Some("LiteLLM_SpendLogs"),
    operation: Some("group_by"),
};

const INSERT_SPEND_LOGS: Call = Call {
    call_type: "insert_spend_logs",
    table: Some("LiteLLM_SpendLogs"),
    operation: None,
};

/// Whose spend a window sum adds up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpendLogOwner {
    /// `api_key`, the hashed virtual key
    Key,
    Team,
    User,
}

/// Reads `LiteLLM_SpendLogs`.
///
/// Also writes request logs with their charges or their ledger deliveries on the writer.
pub struct SpendLogRepository {
    database: Database,
}

impl SpendLogRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The total spend `owner_id` logged at or after `since`, zero when it logged none.
    pub async fn find_window_spend(
        &self,
        owner: SpendLogOwner,
        owner_id: &str,
        since: DateTime<Utc>,
    ) -> Result<f64, litellm_db::Error> {
        let since = since.naive_utc();
        self.database
            .run(WINDOW_SPEND, || {
                self.database
                    .query(Side::Read, DefaultSchema::SearchPath, async |db| {
                        queries::window_spend(db, owner, owner_id, since).await
                    })
            })
            .await
    }

    /// Writes one statement's worth of requests as one reported operation: logs with no delivery
    /// go in on their own, the rest commit in one ledger transaction that gives up after
    /// `transaction_timeout`. Returns how many logs and deliveries were new.
    pub async fn insert_with_deliveries(
        &self,
        writes: &[SpendLogWrite],
        transaction_timeout: Duration,
    ) -> Result<usize, Error> {
        self.database
            .run(INSERT_SPEND_LOGS, || {
                self.write(writes, transaction_timeout)
            })
            .await
    }

    /// Writes one statement's worth of requests the gateway charges itself, in one transaction
    /// that gives up after `transaction_timeout`: the logs go in first, then the charge of every
    /// request whose log was new or is not kept, so a replayed flush charges a logged request
    /// once. Returns how many logs were new plus how many requests were charged with no log.
    pub async fn insert_with_charges(
        &self,
        writes: &[ChargedWrite<'_>],
        transaction_timeout: Duration,
        lock_timeout: Duration,
    ) -> Result<usize, Error> {
        self.database
            .run(INSERT_SPEND_LOGS, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                let commit = session.transaction(DefaultSchema::SearchPath, async |tx| {
                    write_charges(tx, writes, lock_timeout).await
                });
                tokio::time::timeout(transaction_timeout, commit)
                    .await
                    .unwrap_or(Err(Error::TransactionTimedOut))
            })
            .await
    }

    async fn write(
        &self,
        writes: &[SpendLogWrite],
        transaction_timeout: Duration,
    ) -> Result<usize, Error> {
        let logs: Vec<&SpendLogRecord> = writes
            .iter()
            .filter(|write| write.delivery.is_none())
            .filter_map(|write| write.log.as_ref())
            .collect();
        let ledger: Vec<&SpendLogWrite> = writes
            .iter()
            .filter(|write| write.delivery.is_some())
            .collect();
        let mut session = self.database.open_session(Side::Writer).await?;
        let logged = if logs.is_empty() {
            0
        } else {
            session
                .query(DefaultSchema::SearchPath, async |db| {
                    queries::insert_spend_log_rows(db, json_text(&logs)?).await
                })
                .await?
                .len()
        };
        if ledger.is_empty() {
            return Ok(logged);
        }
        Ok(logged + commit_ledger(&mut session, &ledger, transaction_timeout).await?)
    }
}

async fn commit_ledger(
    session: &mut Session<'_>,
    writes: &[&SpendLogWrite],
    timeout: Duration,
) -> Result<usize, Error> {
    let commit = session.transaction(DefaultSchema::SearchPath, async |tx| {
        write_ledger(tx, writes).await
    });
    tokio::time::timeout(timeout, commit)
        .await
        .unwrap_or(Err(Error::TransactionTimedOut))
}

/// Writes the logs of `writes` on `transaction`, then applies the charges of the requests whose
/// log this call inserted or that keep no log. A request whose own log was already stored was
/// charged by the write that stored it. A request whose `request_id` another row holds, which a
/// caller can arrange since it sees the id, is still charged: its log goes in under its
/// `charge_id`, so a replay finds it there. Returns how many logs and unlogged charges were new.
async fn write_charges(
    transaction: &mut impl Connections,
    writes: &[ChargedWrite<'_>],
    lock_timeout: Duration,
) -> Result<usize, Error> {
    let logs: Vec<&SpendLogRecord> = writes.iter().filter_map(|write| write.log).collect();
    let mut inserted = insert_logs(transaction, &logs).await?;
    let logged = inserted.len();
    let (new, taken): (Vec<&ChargedWrite<'_>>, Vec<&ChargedWrite<'_>>) =
        writes.iter().partition(|write| match write.log {
            Some(log) => inserted.remove(&log.request_id),
            None => true,
        });
    let renamed = rename_displaced(transaction, &taken).await?;
    let charged: Vec<&ChargedWrite<'_>> = new
        .into_iter()
        .chain(renamed.iter().copied())
        .filter(|write| !write.charge.is_empty())
        .collect();
    let unlogged = charged.iter().filter(|write| write.log.is_none()).count();
    let contributions = litellm_spend_log_row::totals(
        charged
            .iter()
            .flat_map(|write| write.charge.iter().cloned()),
    );
    charges::apply(transaction, &contributions, lock_timeout).await?;
    Ok(logged + renamed.len() + unlogged)
}

/// Inserts `logs`, skipping any `request_id` already stored, and returns the ids it inserted.
async fn insert_logs(
    transaction: &mut impl Connections,
    logs: &[&SpendLogRecord],
) -> Result<BTreeSet<String>, Error> {
    if logs.is_empty() {
        return Ok(BTreeSet::new());
    }
    let inserted = transaction
        .with(Side::Writer, async |db| {
            queries::insert_spend_log_rows(db, json_text(logs)?).await
        })
        .await?;
    Ok(inserted.into_iter().collect())
}

/// Of `taken`, the writes whose `request_id` was already stored, the ones another request's row
/// displaced: the stored row is not theirs, and their log was new under their `charge_id`.
async fn rename_displaced<'a, 'b>(
    transaction: &mut impl Connections,
    taken: &[&'a ChargedWrite<'b>],
) -> Result<Vec<&'a ChargedWrite<'b>>, Error> {
    let logged: Vec<(&'a ChargedWrite<'b>, &SpendLogRecord)> = taken
        .iter()
        .filter_map(|write| Some((*write, write.log?)))
        .collect();
    if logged.is_empty() {
        return Ok(Vec::new());
    }
    let logs: Vec<&SpendLogRecord> = logged.iter().map(|(_, log)| *log).collect();
    let own: BTreeSet<usize> = transaction
        .with(Side::Writer, async |db| {
            queries::stored_spend_logs(db, json_text(&logs)?).await
        })
        .await?
        .into_iter()
        .filter_map(|position| usize::try_from(position).ok())
        .collect();
    let displaced: Vec<(&'a ChargedWrite<'b>, SpendLogRecord)> = logged
        .iter()
        .enumerate()
        .filter(|(index, _)| !own.contains(&(index + 1)))
        .filter_map(|(_, (write, log))| {
            let request_id = write.charge_id?.to_owned();
            Some((
                *write,
                SpendLogRecord {
                    request_id,
                    ..(*log).clone()
                },
            ))
        })
        .collect();
    let renamed: Vec<&SpendLogRecord> = displaced.iter().map(|(_, log)| log).collect();
    let mut inserted = insert_logs(transaction, &renamed).await?;
    Ok(displaced
        .iter()
        .filter(|(_, log)| inserted.remove(&log.request_id))
        .map(|(write, _)| *write)
        .collect())
}

/// `rows` as the JSON array `jsonb_populate_recordset` and `jsonb_to_recordset` read.
fn json(rows: &impl Serialize) -> Result<Value, Error> {
    serde_json::to_value(rows).map_err(|error| Error::Query(sqlx::Error::Encode(Box::new(error))))
}

/// `records` as the JSON array text `jsonb_populate_recordset` reads, keeping each JSON column's
/// text as written.
fn json_text(records: &[&SpendLogRecord]) -> Result<Json<Box<RawValue>>, Error> {
    serde_json::to_string(records)
        .and_then(RawValue::from_string)
        .map(Json)
        .map_err(|error| Error::Query(sqlx::Error::Encode(Box::new(error))))
}

/// The first write per delivery id, ordered by delivery id so concurrent flushes lock delivery
/// rows in the same order.
fn first_write_per_delivery<'a>(
    writes: &[&'a SpendLogWrite],
) -> Vec<(&'a SpendLogDelivery, &'a SpendLogWrite)> {
    let mut by_delivery: BTreeMap<&str, (&SpendLogDelivery, &SpendLogWrite)> = BTreeMap::new();
    for write in writes {
        if let Some(delivery) = &write.delivery {
            by_delivery
                .entry(delivery.delivery_id.as_str())
                .or_insert((delivery, write));
        }
    }
    by_delivery.into_values().collect()
}

/// Writes `writes` on `connection`, which holds an open transaction: the first write per
/// delivery id wins, a delivery already stored is skipped, and only the logs of accepted
/// deliveries are written. Returns how many deliveries were accepted.
async fn write_ledger(
    transaction: &mut impl Connections,
    writes: &[&SpendLogWrite],
) -> Result<usize, Error> {
    let ledger = first_write_per_delivery(writes);
    if ledger.is_empty() {
        return Ok(0);
    }
    let deliveries: Vec<&SpendLogDelivery> = ledger.iter().map(|(delivery, _)| *delivery).collect();
    let accepted = transaction
        .with(Side::Writer, async |db| {
            queries::insert_spend_log_deliveries(db, json(&deliveries)?).await
        })
        .await?;
    let settled_once: Vec<String> = deliveries
        .iter()
        .filter(|delivery| delivery.is_batch && accepted.contains(&delivery.delivery_id))
        .map(|delivery| delivery.delivery_id.clone())
        .collect();
    let charged_by_legacy = if settled_once.is_empty() {
        Vec::new()
    } else {
        transaction
            .with(Side::Writer, async |db| {
                queries::spend_log_jobs_charged_by_legacy(db, &settled_once).await
            })
            .await?
    };
    if !charged_by_legacy.is_empty() {
        transaction
            .with(Side::Writer, async |db| {
                queries::delete_spend_log_deliveries(db, &charged_by_legacy).await
            })
            .await?;
    }
    let kept = |delivery_id: &String| {
        accepted.contains(delivery_id) && !charged_by_legacy.contains(delivery_id)
    };
    let logs: Vec<&SpendLogRecord> = ledger
        .iter()
        .filter(|(delivery, _)| kept(&delivery.delivery_id))
        .filter_map(|(_, write)| write.log.as_ref())
        .collect();
    if !logs.is_empty() {
        transaction
            .with(Side::Writer, async |db| {
                queries::insert_spend_log_rows(db, json_text(&logs)?).await
            })
            .await?;
    }
    Ok(accepted.iter().filter(|id| kept(id)).count())
}

#[cfg(test)]
mod tests {
    use std::{error::Error as StdError, time::Duration};

    use chrono::NaiveDateTime;
    use litellm_db::{Error, ErrorKind, Statements};
    use rstest::{fixture, rstest};
    use serde_json::{Map, Value, json};
    use sqlx::{PgExecutor, PgPool};

    use super::{
        ChargedWrite, commit_ledger, first_write_per_delivery, json_text, queries, write_charges,
        write_ledger,
    };
    use crate::{
        spend_log::record::{JsonText, SpendLogDelivery, SpendLogRecord, SpendLogWrite},
        test_support::{OneTransaction, database_pool},
    };

    async fn session(pool: &PgPool) -> Result<super::Session<'static>, sqlx::Error> {
        Ok(super::Session::new(
            litellm_db::Checkout::unpooled(pool.acquire().await?),
            true,
        ))
    }

    fn at(text: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f").expect("timestamp parses")
    }

    fn text(value: Value) -> JsonText {
        JsonText::new(value.to_string()).expect("JSON text")
    }

    fn object(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(map) => map,
            _ => Map::new(),
        }
    }

    fn row(request_id: &str) -> SpendLogRecord {
        SpendLogRecord {
            request_id: request_id.into(),
            call_type: "acompletion".into(),
            api_key: "hashed".into(),
            spend: 0.5,
            total_tokens: 3,
            prompt_tokens: 1,
            completion_tokens: 2,
            start_time: at("2026-11-02 12:00:00"),
            end_time: at("2026-11-02 12:00:01"),
            request_duration_ms: Some(1000),
            completion_start_time: None,
            model: "gpt".into(),
            model_id: Some(String::new()),
            model_group: Some(String::new()),
            custom_llm_provider: Some("openai".into()),
            api_base: Some(String::new()),
            user: Some(String::new()),
            metadata: Some(text(json!({"accounting_savings": {"compression": 0.2}}))),
            cache_hit: Some("False".into()),
            cache_key: Some(String::new()),
            request_tags: Some(text(json!(["a"]))),
            team_id: None,
            organization_id: None,
            end_user: None,
            requester_ip_address: None,
            messages: Some(text(json!([{"role": "user", "content": "hi"}]))),
            response: Some(text(json!({}))),
            session_id: None,
            status: Some("success".into()),
            mcp_namespaced_tool_name: None,
            billing_agent_id: None,
            agent_id: None,
            proxy_server_request: Some(text(json!({}))),
            litellm_call_id: None,
            created_at: at("2026-11-02 12:00:02"),
            updated_at: at("2026-11-02 12:00:02"),
        }
    }

    fn write(delivery_id: &str, request_id: &str, logged: bool) -> SpendLogWrite {
        SpendLogWrite {
            log: logged.then(|| row(request_id)),
            delivery: Some(SpendLogDelivery {
                delivery_id: delivery_id.into(),
                request_id: request_id.into(),
                accounting_payload: object(json!({"request_id": request_id, "spend": 0.5})),
                is_batch: false,
            }),
        }
    }

    #[fixture]
    fn ledger() -> Vec<SpendLogWrite> {
        vec![
            write("delivery-b", "ledger-b", true),
            write("delivery-a", "ledger-a", true),
            write("delivery-a", "ledger-a-replayed", true),
            write("delivery-c", "ledger-c", false),
        ]
    }

    struct NoEvents;

    impl litellm_db::Observer for NoEvents {
        fn record(&self, _: litellm_db::QueryEvent) {}
    }

    #[rstest]
    #[tokio::test]
    async fn spend_logs_are_written_and_summed_in_the_schema_the_role_selects()
    -> Result<(), Box<dyn StdError>> {
        use sqlx::{Executor, Row};
        let postgres = litellm_db_testing::MigratedPostgres::start().await?;
        postgres
            .pool()
            .execute(
                r#"CREATE SCHEMA accounting;
                CREATE TABLE accounting."LiteLLM_SpendLogs" (LIKE public."LiteLLM_SpendLogs" INCLUDING ALL);
                CREATE TABLE accounting."LiteLLM_SpendLogDelivery" (LIKE public."LiteLLM_SpendLogDelivery" INCLUDING ALL);
                ALTER ROLE postgres IN DATABASE postgres SET search_path = accounting, public"#,
            )
            .await?;
        let (endpoint, _) = litellm_db_resolve::interpret(
            litellm_db_resolve::WRITER_URL,
            postgres.url(),
            &litellm_db_resolve::Overlay {
                limits: litellm_db_resolve::Limits {
                    max_connections: litellm_db_resolve::Rule::OverUrl(2),
                    acquire_timeout: litellm_db_resolve::Rule::UnderUrl(Some(10.0)),
                    connect_timeout: litellm_db_resolve::Rule::UnderUrl(Some(10.0)),
                    idle_timeout: litellm_db_resolve::Rule::UnderUrl(None),
                    socket_timeout: litellm_db_resolve::Rule::UnderUrl(None),
                },
                unnamed_statements: false,
                session_timeouts: Vec::new(),
                client_identity: None,
            },
        )
        .await?;
        let repository = super::SpendLogRepository::new(crate::Database::new(
            litellm_db::Pools::new(&endpoint, None)?,
            std::sync::Arc::new(NoEvents),
            None,
            endpoint.names_statements(),
        ));

        let written = repository
            .insert_with_deliveries(
                &[
                    SpendLogWrite {
                        log: Some(row("plain")),
                        delivery: None,
                    },
                    write("delivery", "charged", true),
                ],
                Duration::from_secs(10),
            )
            .await?;
        let window = repository
            .find_window_spend(
                super::SpendLogOwner::Key,
                "hashed",
                chrono::DateTime::UNIX_EPOCH,
            )
            .await?;
        let counts = postgres
            .pool()
            .fetch_one(
                r#"SELECT (SELECT count(*) FROM accounting."LiteLLM_SpendLogs"),
                (SELECT count(*) FROM public."LiteLLM_SpendLogs")"#,
            )
            .await?;

        assert_eq!(
            (
                written,
                window,
                counts.try_get::<i64, _>(0)?,
                counts.try_get::<i64, _>(1)?
            ),
            (2, 1.0, 2, 0)
        );
        Ok(())
    }

    #[rstest]
    fn the_first_write_per_delivery_wins_in_delivery_order(ledger: Vec<SpendLogWrite>) {
        let writes: Vec<&SpendLogWrite> = ledger.iter().collect();

        let chosen: Vec<(&str, &str)> = first_write_per_delivery(&writes)
            .into_iter()
            .map(|(delivery, _)| (delivery.delivery_id.as_str(), delivery.request_id.as_str()))
            .collect();

        assert_eq!(
            chosen,
            [
                ("delivery-a", "ledger-a"),
                ("delivery-b", "ledger-b"),
                ("delivery-c", "ledger-c")
            ]
        );
    }

    #[rstest]
    fn rows_bind_under_their_column_names() {
        let encoded: Value =
            serde_json::from_str(json_text(&[&row("r")]).expect("encodes").0.get())
                .expect("parses");

        assert_eq!(encoded[0]["startTime"], json!("2026-11-02T12:00:00"));
        assert_eq!(encoded[0]["completionStartTime"], Value::Null);
        assert_eq!(encoded[0]["created_at"], json!("2026-11-02T12:00:02"));
        assert_eq!(encoded[0]["request_tags"], json!(["a"]));
    }

    async fn ids(
        executor: impl PgExecutor<'_>,
        query: &'static str,
        ids: &[&str],
    ) -> Result<Vec<String>, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Test assertions are outside the compile-checked query set"
        )]
        sqlx::query_scalar::<_, String>(sqlx::AssertSqlSafe(query))
            .bind(ids)
            .fetch_all(executor)
            .await
    }

    const DELIVERIES: &str = r#"SELECT delivery_id FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = ANY($1) ORDER BY 1"#;
    const LOGS: &str =
        r#"SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY($1) ORDER BY 1"#;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_json_column_keeps_every_digit_of_an_integer_past_64_bits(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let log = SpendLogRecord {
            metadata: Some(JsonText::new(r#"{"n":18446744073709551616}"#.to_owned())?),
            ..row("big")
        };
        queries::insert_spend_log_rows(Statements::new(&mut *tx, true), json_text(&[&log])?)
            .await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Test assertions are outside the compile-checked query set"
        )]
        let stored = sqlx::query_scalar::<_, String>(sqlx::AssertSqlSafe(
            r#"SELECT metadata::text FROM "LiteLLM_SpendLogs" WHERE request_id = 'big'"#,
        ))
        .fetch_one(&mut *tx)
        .await?;
        assert_eq!(stored, r#"{"n": 18446744073709551616}"#);
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn writes_each_delivery_once_with_its_logged_row(
        ledger: Vec<SpendLogWrite>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let writes: Vec<&SpendLogWrite> = ledger.iter().collect();
        assert_eq!(
            write_ledger(&mut OneTransaction(&mut tx), &writes).await?,
            3
        );
        assert_eq!(
            write_ledger(&mut OneTransaction(&mut tx), &writes).await?,
            0
        );
        let every_id = [
            "delivery-a",
            "delivery-b",
            "delivery-c",
            "ledger-a",
            "ledger-a-replayed",
            "ledger-b",
            "ledger-c",
        ];
        assert_eq!(
            ids(&mut *tx, DELIVERIES, &every_id).await?,
            ["delivery-a", "delivery-b", "delivery-c"]
        );
        assert_eq!(
            ids(&mut *tx, LOGS, &every_id).await?,
            ["ledger-a", "ledger-b"]
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[case::charged_before_the_ledger(0.25, "success", vec![])]
    #[case::left_a_zero_cost_row(0.0, "success", vec!["job-1"])]
    #[case::left_a_failed_row(0.25, "failure", vec!["job-1"])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_settle_once_job_keeps_its_delivery_unless_a_legacy_row_charged_it(
        #[case] legacy_spend: f64,
        #[case] legacy_status: &str,
        #[case] expected_deliveries: Vec<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let legacy = SpendLogRecord {
            spend: legacy_spend,
            status: Some(legacy_status.to_owned()),
            ..row("job-1")
        };
        queries::insert_spend_log_rows(Statements::new(&mut *tx, true), json_text(&[&legacy])?)
            .await?;
        let job = SpendLogWrite {
            log: Some(row("job-1")),
            delivery: Some(SpendLogDelivery {
                delivery_id: "job-1".into(),
                request_id: "job-1".into(),
                accounting_payload: object(json!({"spend": 0.25})),
                is_batch: true,
            }),
        };
        let accepted = write_ledger(&mut OneTransaction(&mut tx), &[&job]).await?;
        assert_eq!(accepted, expected_deliveries.len());
        assert_eq!(
            ids(&mut *tx, DELIVERIES, &["job-1"]).await?,
            expected_deliveries
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[case::non_finite_spend(SpendLogRecord { spend: f64::NAN, ..row("bad") })]
    #[case::nul_in_json(SpendLogRecord { response: Some(text(json!({"text": "a\u{0}b"}))), ..row("bad") })]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_row_postgres_cannot_store_rolls_back_the_whole_ledger(
        #[case] bad: SpendLogRecord,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut writer = session(&pool).await?;
        let mut poisoned = write("delivery-bad", "bad", true);
        poisoned.log = Some(bad);
        let good = write("delivery-good", "good", true);
        let error = commit_ledger(&mut writer, &[&good, &poisoned], Duration::from_secs(60))
            .await
            .expect_err("the poisoned row must fail the ledger");
        assert_eq!(error.kind(), ErrorKind::DataRejected);
        assert!(
            ids(&pool, DELIVERIES, &["delivery-good", "delivery-bad"])
                .await?
                .is_empty()
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_ledger_past_its_timeout_commits_nothing(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let held = write("delivery-timeout", "timeout", true);
        let mut holder = pool.begin().await?;
        write_ledger(&mut OneTransaction(&mut holder), &[&held]).await?;
        let mut waiter = session(&pool).await?;
        let result = commit_ledger(&mut waiter, &[&held], Duration::from_millis(200)).await;
        holder.rollback().await?;
        assert!(matches!(result, Err(Error::TransactionTimedOut)));
        assert!(
            ids(&pool, DELIVERIES, &["delivery-timeout"])
                .await?
                .is_empty()
        );
        Ok(())
    }

    /// The accounting payload of a request by a key on a team, for a user, an end user and a
    /// customer member, with a tag, a guardrail and a daily budget window on the key.
    fn charge(request_id: &str) -> Vec<litellm_spend_log_row::Contribution> {
        litellm_spend_log_row::project(&json!({
            "request_id": request_id,
            "call_type": "acompletion",
            "api_key": "hashed",
            "startTime": "2026-11-02T12:00:00+00:00",
            "model": "gpt",
            "user": "charged-user",
            "team_id": "charged-team",
            "organization_id": "",
            "spend": 0.5,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "request_tags": "[\"charged-tag\"]",
            "end_user": "charged-end-user",
            "model_group": "gpt-group",
            "mcp_namespaced_tool_name": null,
            "agent_id": "charged-agent",
            "custom_llm_provider": "openai",
            "request_duration_ms": 1000,
            "status": "success",
            "metadata": {
                "status": "success",
                "usage_object": {"cache_read_input_tokens": 4},
                "cache_cost_breakdown": {"cache_read_cost": 0.125},
                "user_api_key_customer_usage":
                    "{\"customer_org_id\": \"corg\", \"customer_team_id\": \"cteam\", \"customer_member_id\": \"cmember\"}",
                "guardrail_information": [{
                    "guardrail_id": "charged-guardrail",
                    "guardrail_usage": {"units": 3},
                    "guardrail_cost_by_unit": {"units": 0.25},
                }],
                "accounting_entities": {
                    "api_key": "hashed",
                    "user": "charged-user",
                    "team_id": "charged-team",
                    "organization_id": "charged-org",
                    "end_user": "charged-end-user",
                    "agent_id": "charged-agent",
                },
                "accounting_savings": {},
                "accounting_model_access_groups": [],
                "accounting_windows": [{
                    "entity_type": "key",
                    "entity_id": "hashed",
                    "window_duration": "1d",
                    "window_start": "2026-11-02T00:00:00+00:00",
                }],
            },
        }))
    }

    /// The rows a charge only adds to when they exist: the key, its user, and its team with the
    /// user on the roster.
    async fn insert_charged_owners(
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    ) -> Result<(), sqlx::Error> {
        for sql in [
            r#"INSERT INTO "LiteLLM_VerificationToken" (token) VALUES ('hashed')"#,
            r#"INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('charged-user')"#,
            r#"INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES ('charged-team', '[{"user_id": "charged-user", "role": "user"}]')"#,
            r#"INSERT INTO "LiteLLM_TagTable" (tag_name) VALUES ('charged-tag')"#,
        ] {
            sqlx::query(sql).execute(&mut **tx).await?;
        }
        Ok(())
    }

    async fn stored_number(
        executor: impl PgExecutor<'_>,
        sql: &'static str,
    ) -> Result<Option<f64>, sqlx::Error> {
        sqlx::query_scalar::<_, f64>(sql)
            .fetch_optional(executor)
            .await
    }

    const LOCK_TIMEOUT: Duration = Duration::from_millis(1234);

    const KEY_SPEND: &str =
        r#"SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = 'hashed'"#;

    #[rstest]
    #[case::key(KEY_SPEND, 0.5)]
    #[case::key_lifetime(r#"SELECT total_spend FROM "LiteLLM_VerificationToken" WHERE token = 'hashed' AND last_active IS NOT NULL"#, 0.5)]
    #[case::user(
        r#"SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = 'charged-user'"#,
        0.5
    )]
    #[case::team(
        r#"SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = 'charged-team'"#,
        0.5
    )]
    #[case::tag(
        r#"SELECT spend FROM "LiteLLM_TagTable" WHERE tag_name = 'charged-tag'"#,
        0.5
    )]
    #[case::end_user_created(r#"SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id = 'charged-end-user' AND NOT blocked"#, 0.5)]
    #[case::team_member_created(r#"SELECT total_spend FROM "LiteLLM_TeamMembership" WHERE team_id = 'charged-team' AND user_id = 'charged-user'"#, 0.5)]
    #[case::daily_user(r#"SELECT spend FROM "LiteLLM_DailyUserSpend" WHERE user_id = 'charged-user' AND date = '2026-11-02' AND endpoint = '/chat/completions'"#, 0.5)]
    #[case::daily_team(r#"SELECT spend FROM "LiteLLM_DailyTeamSpend" WHERE team_id = 'charged-team' AND model_group = 'gpt-group'"#, 0.5)]
    #[case::daily_organization(r#"SELECT spend FROM "LiteLLM_DailyOrganizationSpend" WHERE organization_id = 'charged-org'"#, 0.5)]
    #[case::daily_end_user(
        r#"SELECT spend FROM "LiteLLM_DailyEndUserSpend" WHERE end_user_id = 'charged-end-user'"#,
        0.5
    )]
    #[case::daily_agent(
        r#"SELECT spend FROM "LiteLLM_DailyAgentSpend" WHERE agent_id = 'charged-agent'"#,
        0.5
    )]
    #[case::daily_tag(r#"SELECT spend FROM "LiteLLM_DailyTagSpend" WHERE tag = 'charged-tag' AND request_id = 'charged'"#, 0.5)]
    #[case::daily_customer_member(r#"SELECT cache_cost FROM "LiteLLM_DailyCustomerMemberSpend" WHERE customer_member_id = 'cmember' AND customer_org_id = 'corg' AND app_id = '' AND priced_cache_tokens = 4"#, 0.125)]
    #[case::daily_counters(r#"SELECT (api_requests + successful_requests + cache_read_input_tokens + total_response_time_ms)::float8 FROM "LiteLLM_DailyUserSpend" WHERE user_id = 'charged-user'"#, 1006.0)]
    #[case::model_usage(r#"SELECT (request_count + prompt_tokens + completion_tokens)::float8 FROM "LiteLLM_DailyModelUsage" WHERE model_group = 'gpt-group' AND task_type = 'uncategorized'"#, 4.0)]
    #[case::guardrail_units(r#"SELECT units::float8 + cost FROM "LiteLLM_DailyGuardrailUsageUnits" WHERE guardrail_id = 'charged-guardrail' AND usage_unit = 'units' AND untracked_units = 0"#, 3.25)]
    #[case::budget_window(r#"SELECT spend FROM "LiteLLM_BudgetWindowSpend" WHERE entity_type = 'key' AND entity_id = 'hashed' AND window_start = '2026-11-02 00:00:00'"#, 0.5)]
    #[case::no_delivery(
        r#"SELECT COUNT(*)::float8 FROM "LiteLLM_SpendLogDelivery" WHERE request_id = 'charged'"#,
        0.0
    )]
    #[case::log(
        r#"SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id = 'charged'"#,
        0.5
    )]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_charge_is_applied_with_its_log_and_leaves_no_delivery(
        #[case] stored: &'static str,
        #[case] expected: f64,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let log = row("charged");
        let writes = [ChargedWrite {
            log: Some(&log),
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            1
        );
        assert_eq!(stored_number(&mut *tx, stored).await?, Some(expected));
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[case::logged_twice(true, 0, 0.5)]
    #[case::kept_no_log(false, 1, 1.0)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_replayed_write_charges_a_logged_request_once(
        #[case] logged: bool,
        #[case] replay_wrote: usize,
        #[case] key_spend: f64,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let log = row("charged");
        let writes = [ChargedWrite {
            log: logged.then_some(&log),
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?;
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            replay_wrote
        );
        assert_eq!(stored_number(&mut *tx, KEY_SPEND).await?, Some(key_spend));
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn requests_in_one_write_are_summed_and_a_repeated_request_id_counts_once(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let (first, second) = (row("charged"), row("charged-too"));
        let writes = [
            ChargedWrite {
                log: Some(&first),
                charge_id: None,
                charge: charge("charged"),
            },
            ChargedWrite {
                log: Some(&second),
                charge_id: None,
                charge: charge("charged-too"),
            },
            ChargedWrite {
                log: Some(&first),
                charge_id: None,
                charge: charge("charged"),
            },
            ChargedWrite {
                log: Some(&second),
                charge_id: None,
                charge: Vec::new(),
            },
        ];
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            2
        );
        assert_eq!(stored_number(&mut *tx, KEY_SPEND).await?, Some(1.0));
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_charge_waits_on_a_held_row_no_longer_than_its_lock_timeout(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let writes = [ChargedWrite {
            log: None,
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?;
        let waits: String = sqlx::query_scalar("SHOW lock_timeout")
            .fetch_one(&mut *tx)
            .await?;
        assert_eq!(waits, "1234ms");
        tx.rollback().await?;
        Ok(())
    }

    const RENAMED_LOG: &str =
        r#"SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id = 'charge-id'"#;

    #[rstest]
    #[case::charged_once_over_a_replay(KEY_SPEND, Some(0.5))]
    #[case::logged_under_its_charge_id(RENAMED_LOG, Some(0.5))]
    #[case::the_other_row_is_kept(
        r#"SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id = 'charged'"#,
        Some(0.0)
    )]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_request_whose_id_another_row_holds_is_still_charged_once(
        #[case] stored: &'static str,
        #[case] expected: Option<f64>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let log = row("charged");
        let another = SpendLogRecord {
            spend: 0.0,
            start_time: log.start_time - chrono::Duration::seconds(1),
            ..log.clone()
        };
        super::insert_logs(&mut OneTransaction(&mut tx), &[&another]).await?;
        let writes = [ChargedWrite {
            log: Some(&log),
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            1
        );
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            0
        );
        assert_eq!(stored_number(&mut *tx, stored).await?, expected);
        tx.rollback().await?;
        Ok(())
    }

    /// A replayed request and a different request under its id, in one statement: the stored row
    /// is the first one's, so only the second is charged.
    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_request_sharing_the_id_of_a_replayed_one_is_still_charged(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let log = row("charged");
        let replayed = [ChargedWrite {
            log: Some(&log),
            charge_id: Some("first-charge-id"),
            charge: charge("charged"),
        }];
        write_charges(&mut OneTransaction(&mut tx), &replayed, LOCK_TIMEOUT).await?;
        let another = SpendLogRecord {
            start_time: log.start_time - chrono::Duration::seconds(1),
            ..log.clone()
        };
        let writes = [
            ChargedWrite {
                log: Some(&log),
                charge_id: Some("first-charge-id"),
                charge: charge("charged"),
            },
            ChargedWrite {
                log: Some(&another),
                charge_id: Some("charge-id"),
                charge: charge("charged"),
            },
        ];
        assert_eq!(
            write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?,
            1
        );
        assert_eq!(stored_number(&mut *tx, KEY_SPEND).await?, Some(1.0));
        assert_eq!(stored_number(&mut *tx, RENAMED_LOG).await?, Some(0.5));
        tx.rollback().await?;
        Ok(())
    }

    const WINDOW: &str = r#"SELECT spend FROM "LiteLLM_BudgetWindowSpend" WHERE entity_type = 'key' AND entity_id = 'hashed' AND window_duration = '1d'"#;

    #[rstest]
    #[case::same_window_adds("2026-11-02 00:00:00", 2.5)]
    #[case::later_window_keeps_the_late_request("2026-11-03 00:00:00", 2.5)]
    #[case::earlier_window_rolls_forward("2026-11-01 00:00:00", 0.5)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_stored_budget_window_gains_the_charge_or_rolls_to_its_window(
        #[case] stored_start: &str,
        #[case] expected: f64,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        sqlx::query(
            r#"INSERT INTO "LiteLLM_BudgetWindowSpend" (entity_type, entity_id, window_duration, window_start, spend, updated_at)
               VALUES ('key', 'hashed', '1d', $1, 2.0, NOW())"#,
        )
        .bind(at(stored_start))
        .execute(&mut *tx)
        .await?;
        let log = row("charged");
        let writes = [ChargedWrite {
            log: Some(&log),
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?;
        assert_eq!(stored_number(&mut *tx, WINDOW).await?, Some(expected));
        tx.rollback().await?;
        Ok(())
    }

    /// A window with no row starts from what the key already logged in it: the earlier request,
    /// and not this write's own log, which the charge adds.
    #[rstest]
    #[case::log_kept(true)]
    #[case::log_not_kept(false)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_new_budget_window_starts_from_the_spend_already_logged_in_it(
        #[case] logged: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_charged_owners(&mut tx).await?;
        let earlier = SpendLogRecord {
            start_time: at("2026-11-02 08:00:00"),
            ..row("earlier")
        };
        queries::insert_spend_log_rows(&mut *tx, json_text(&[&earlier])?).await?;
        let log = row("charged");
        let writes = [ChargedWrite {
            log: logged.then_some(&log),
            charge_id: Some("charge-id"),
            charge: charge("charged"),
        }];
        write_charges(&mut OneTransaction(&mut tx), &writes, LOCK_TIMEOUT).await?;
        assert_eq!(stored_number(&mut *tx, WINDOW).await?, Some(1.0));
        tx.rollback().await?;
        Ok(())
    }
}
