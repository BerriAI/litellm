//! The spend log repository: the spend a key, team or user logged since a window start, read when a budget window
//! counter is cold and the maintained `LiteLLM_BudgetWindowSpend` row cannot answer
//!
//! It also writes the logs: one ledger commit records each request's accounting delivery in
//! `LiteLLM_SpendLogDelivery` and its request log in `LiteLLM_SpendLogs`, so a replayed flush
//! can neither charge a request twice nor lose its log.
//!
//! The policy mirrors `SpendLogsRepository.insert_with_deliveries`: logs with no charge go in
//! on their own; deliveries go in first with `ON CONFLICT DO NOTHING`, a batch or video job
//! that a pre-ledger cost row already charged loses its delivery again, and only the logs whose
//! delivery this commit accepted are written, all inside one transaction with its own deadline.
//!
//! A provider that answers every request with the same response id gives distinct requests one
//! `request_id`. The first keeps it; a later completion, embedding or response log is stored
//! under its own `litellm_call_id` with the provider's id in `metadata.response_id`, and its
//! delivery follows it, so no accepted charge is left without its log.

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
use uuid::Uuid;

use super::queries;
use super::record::{JsonText, SpendLogDelivery, SpendLogRecord, SpendLogWrite};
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
/// Also writes request logs and their ledger deliveries on the writer.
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

/// The call types whose log is one request's own row, so two of them sharing a `request_id` are
/// two requests the provider answered with one id, never one row written twice.
const CALL_TYPES_LOGGED_PER_REQUEST: [&str; 9] = [
    "acompletion",
    "completion",
    "atext_completion",
    "text_completion",
    "aembedding",
    "embedding",
    "aresponses",
    "responses",
    "anthropic_messages",
];

/// The endings of the ids a job's cost row is stored under. A caller picks its own call id, so one
/// with such an ending is never used as a `request_id`: it would read as that job's settlement.
const COST_ROW_REQUEST_ID_SUFFIXES: [&str; 5] = [
    "_batch_cost",
    "_video_cost",
    "_video_status",
    "_background_cost",
    "_guardrail_cost",
];

/// The call id of a log that is one request's own row, or `None` when the row is not one or names
/// no call.
fn call_id_of_its_request(log: &SpendLogRecord) -> Option<&str> {
    if !CALL_TYPES_LOGGED_PER_REQUEST.contains(&log.call_type.as_str()) {
        return None;
    }
    log.litellm_call_id
        .as_deref()
        .filter(|call_id| !call_id.is_empty())
}

/// Whether a log may be stored under `call_id` when its own `request_id` is taken.
fn is_free_to_hold_a_log(call_id: &str, log: &SpendLogRecord) -> bool {
    call_id != log.request_id
        && !COST_ROW_REQUEST_ID_SUFFIXES
            .iter()
            .any(|suffix| call_id.ends_with(suffix))
}

/// `log` under `request_id` with the provider's response id kept in `metadata.response_id`.
fn stored_under(log: &SpendLogRecord, request_id: &str) -> Option<SpendLogRecord> {
    let mut metadata: BTreeMap<String, Box<RawValue>> = log
        .metadata
        .as_ref()
        .and_then(|metadata| serde_json::from_str(metadata.get()).ok())
        .unwrap_or_default();
    metadata.insert(
        "response_id".to_owned(),
        serde_json::value::to_raw_value(&log.request_id).ok()?,
    );
    Some(SpendLogRecord {
        request_id: request_id.to_owned(),
        metadata: Some(JsonText::new(serde_json::to_string(&metadata).ok()?).ok()?),
        ..log.clone()
    })
}

/// One delivery's move to the request id its log was stored under.
#[derive(Serialize)]
struct DeliveryMove<'a> {
    delivery_id: &'a str,
    request_id: &'a str,
}

/// Inserts `moved` logs and returns the ones the table took.
async fn insert_moved<'a>(
    transaction: &mut impl Connections,
    moved: Vec<(&'a SpendLogDelivery, SpendLogRecord)>,
) -> Result<Vec<(&'a SpendLogDelivery, SpendLogRecord)>, Error> {
    if moved.is_empty() {
        return Ok(moved);
    }
    let logs: Vec<&SpendLogRecord> = moved.iter().map(|(_, log)| log).collect();
    let stored = transaction
        .with(Side::Writer, async |db| {
            queries::insert_spend_log_rows(db, json_text(&logs)?).await
        })
        .await?;
    Ok(moved
        .into_iter()
        .filter(|(_, log)| stored.contains(&log.request_id))
        .collect())
}

/// Writes the logs of accepted deliveries. A log whose `request_id` is taken, in this commit or
/// in the table, is written under its call id, or under an id made here when that is taken too,
/// and its delivery moved with it. A call that already has a log stays skipped.
async fn write_logs(
    transaction: &mut impl Connections,
    logged: &[(&SpendLogDelivery, &SpendLogRecord)],
) -> Result<(), Error> {
    if logged.is_empty() {
        return Ok(());
    }
    let mut seen = BTreeSet::new();
    let (firsts, repeats): (Vec<_>, Vec<_>) = logged
        .iter()
        .partition(|(_, log)| seen.insert(log.request_id.as_str()));
    let first_logs: Vec<&SpendLogRecord> = firsts.iter().map(|(_, log)| *log).collect();
    let inserted = transaction
        .with(Side::Writer, async |db| {
            queries::insert_spend_log_rows(db, json_text(&first_logs)?).await
        })
        .await?;
    let unstored: Vec<(&SpendLogDelivery, &SpendLogRecord, &str)> = firsts
        .iter()
        .filter(|(_, log)| !inserted.contains(&log.request_id))
        .chain(repeats.iter())
        .filter(|(delivery, _)| !delivery.is_batch)
        .filter_map(|(delivery, log)| Some((*delivery, *log, call_id_of_its_request(log)?)))
        .collect();
    if unstored.is_empty() {
        return Ok(());
    }
    let call_ids: Vec<String> = unstored
        .iter()
        .map(|(_, _, call_id)| (*call_id).to_owned())
        .collect();
    let started: Vec<_> = unstored.iter().map(|(_, log, _)| log.start_time).collect();
    let already_logged: BTreeSet<i64> = transaction
        .with(Side::Writer, async |db| {
            queries::spend_log_calls_already_logged(db, &call_ids, &started).await
        })
        .await?
        .into_iter()
        .collect();
    let mut calls = BTreeSet::new();
    let mut taken = BTreeSet::new();
    let (under_call_id, without_one): (Vec<_>, Vec<_>) = (1_i64..)
        .zip(unstored)
        .filter(|(position, _)| !already_logged.contains(position))
        .map(|(_, call)| call)
        .filter(|(_, log, call_id)| calls.insert((*call_id, log.start_time)))
        .partition(|(_, log, call_id)| {
            is_free_to_hold_a_log(call_id, log) && taken.insert(*call_id)
        });
    let moved = insert_moved(
        transaction,
        under_call_id
            .iter()
            .filter_map(|(delivery, log, call_id)| Some((*delivery, stored_under(log, call_id)?)))
            .collect(),
    )
    .await?;
    let made = insert_moved(
        transaction,
        under_call_id
            .iter()
            .filter(|(delivery, _, _)| {
                !moved
                    .iter()
                    .any(|(stored, _)| stored.delivery_id == delivery.delivery_id)
            })
            .chain(without_one.iter())
            .filter_map(|(delivery, log, _)| {
                Some((*delivery, stored_under(log, &Uuid::new_v4().to_string())?))
            })
            .collect(),
    )
    .await?;
    let moves: Vec<DeliveryMove<'_>> = moved
        .iter()
        .chain(made.iter())
        .map(|(delivery, log)| DeliveryMove {
            delivery_id: &delivery.delivery_id,
            request_id: &log.request_id,
        })
        .collect();
    if moves.is_empty() {
        return Ok(());
    }
    transaction
        .with(Side::Writer, async |db| {
            queries::update_spend_log_delivery_request_ids(db, json(&moves)?).await
        })
        .await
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
    let logged: Vec<(&SpendLogDelivery, &SpendLogRecord)> = ledger
        .iter()
        .filter(|(delivery, _)| kept(&delivery.delivery_id))
        .filter_map(|(delivery, write)| Some((*delivery, write.log.as_ref()?)))
        .collect();
    write_logs(transaction, &logged).await?;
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
        call_id_of_its_request, commit_ledger, first_write_per_delivery, is_free_to_hold_a_log,
        json_text, queries, stored_under, write_ledger,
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

    fn request(delivery_id: &str, request_id: &str, call_id: &str) -> SpendLogWrite {
        let charged = write(delivery_id, request_id, false);
        SpendLogWrite {
            log: Some(SpendLogRecord {
                litellm_call_id: Some(call_id.to_owned()),
                ..row(request_id)
            }),
            ..charged
        }
    }

    const DELIVERY_REQUEST_IDS: &str = r#"SELECT request_id FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = ANY($1) ORDER BY 1"#;
    const RESPONSE_IDS: &str = r#"SELECT metadata->>'response_id' FROM "LiteLLM_SpendLogs" WHERE request_id = ANY($1) ORDER BY request_id"#;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn requests_the_provider_answered_with_one_id_are_each_logged(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let earlier = [request("reused-delivery-1", "reused-id", "reused-call-1")];
        let later = [
            request("reused-delivery-2", "reused-id", "reused-call-2"),
            request("reused-delivery-3", "reused-id", "reused-call-3"),
            request("reused-delivery-4", "fresh-id", "reused-call-4"),
        ];
        let earlier_writes: Vec<&SpendLogWrite> = earlier.iter().collect();
        let later_writes: Vec<&SpendLogWrite> = later.iter().collect();

        let accepted = (
            write_ledger(&mut OneTransaction(&mut tx), &earlier_writes).await?,
            write_ledger(&mut OneTransaction(&mut tx), &later_writes).await?,
        );

        let stored = [
            "reused-id",
            "fresh-id",
            "reused-call-1",
            "reused-call-2",
            "reused-call-3",
            "reused-call-4",
        ];
        let deliveries = [
            "reused-delivery-1",
            "reused-delivery-2",
            "reused-delivery-3",
            "reused-delivery-4",
        ];
        assert_eq!(accepted, (1, 3));
        assert_eq!(
            ids(&mut *tx, LOGS, &stored).await?,
            ["fresh-id", "reused-call-2", "reused-call-3", "reused-id"]
        );
        assert_eq!(
            ids(&mut *tx, DELIVERY_REQUEST_IDS, &deliveries).await?,
            ["fresh-id", "reused-call-2", "reused-call-3", "reused-id"]
        );
        assert_eq!(
            ids(&mut *tx, RESPONSE_IDS, &["reused-call-2", "reused-call-3"]).await?,
            ["reused-id", "reused-id"]
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_call_delivered_again_is_not_logged_again(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let first = [
            request("again-delivery-1", "again-id", "again-call"),
            request("again-delivery-2", "again-id", "again-call"),
        ];
        let second = [request("again-delivery-3", "again-id", "again-call")];
        let first_writes: Vec<&SpendLogWrite> = first.iter().collect();
        let second_writes: Vec<&SpendLogWrite> = second.iter().collect();

        write_ledger(&mut OneTransaction(&mut tx), &first_writes).await?;
        write_ledger(&mut OneTransaction(&mut tx), &second_writes).await?;

        assert_eq!(
            ids(&mut *tx, LOGS, &["again-id", "again-call"]).await?,
            ["again-id"]
        );
        tx.rollback().await?;
        Ok(())
    }

    const LOGS_OF_A_CALL: &str = r#"SELECT request_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = ANY($1) ORDER BY "startTime""#;

    fn started(write: SpendLogWrite, start: &str) -> SpendLogWrite {
        SpendLogWrite {
            log: write.log.map(|log| SpendLogRecord {
                start_time: at(start),
                ..log
            }),
            ..write
        }
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn requests_sharing_a_provider_id_and_a_call_id_are_each_logged_once(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let first = [
            request("shared-delivery-1", "shared-id", "shared-call"),
            started(
                request("shared-delivery-2", "shared-id", "shared-call"),
                "2026-11-02 12:00:05",
            ),
            started(
                request("shared-delivery-3", "shared-id", "shared-call"),
                "2026-11-02 12:00:06",
            ),
        ];
        let again = [
            started(
                request("shared-delivery-4", "shared-id", "shared-call"),
                "2026-11-02 12:00:06",
            ),
            started(
                request("shared-delivery-5", "shared-id", "shared-call"),
                "2026-11-02 12:00:07",
            ),
        ];
        let first_writes: Vec<&SpendLogWrite> = first.iter().collect();
        let again_writes: Vec<&SpendLogWrite> = again.iter().collect();

        write_ledger(&mut OneTransaction(&mut tx), &first_writes).await?;
        write_ledger(&mut OneTransaction(&mut tx), &again_writes).await?;

        let logs = ids(&mut *tx, LOGS_OF_A_CALL, &["shared-call"]).await?;
        assert_eq!(logs.len(), 4);
        assert_eq!(
            logs.get(..2),
            Some(["shared-id".to_owned(), "shared-call".to_owned()].as_slice())
        );
        assert_eq!(
            ids(
                &mut *tx,
                DELIVERY_REQUEST_IDS,
                &["shared-delivery-3", "shared-delivery-5"]
            )
            .await?
            .len(),
            2
        );
        assert_eq!(
            ids(
                &mut *tx,
                r#"SELECT delivery.request_id FROM "LiteLLM_SpendLogDelivery" AS delivery JOIN "LiteLLM_SpendLogs" AS log USING (request_id) WHERE delivery.delivery_id = ANY($1) ORDER BY 1"#,
                &["shared-delivery-1", "shared-delivery-2", "shared-delivery-3", "shared-delivery-5"]
            )
            .await?
            .len(),
            4
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_call_id_shaped_like_a_cost_row_is_never_a_request_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[values(
            "_batch_cost",
            "_video_cost",
            "_video_status",
            "_background_cost",
            "_guardrail_cost"
        )]
        suffix: &str,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let job_cost_row = format!("shaped-job{suffix}");
        let writes = [
            request("shaped-delivery-1", "shaped-id", "shaped-call-1"),
            request("shaped-delivery-2", "shaped-id", &job_cost_row),
        ];
        let refs: Vec<&SpendLogWrite> = writes.iter().collect();

        write_ledger(&mut OneTransaction(&mut tx), &refs).await?;

        assert_eq!(
            ids(&mut *tx, LOGS, &["shaped-id", &job_cost_row]).await?,
            ["shaped-id"]
        );
        assert_eq!(
            ids(&mut *tx, LOGS_OF_A_CALL, &[&job_cost_row]).await?,
            ids(&mut *tx, DELIVERY_REQUEST_IDS, &["shaped-delivery-2"]).await?
        );
        assert_eq!(
            ids(&mut *tx, LOGS_OF_A_CALL, &[&job_cost_row]).await?.len(),
            1
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_settle_once_job_never_moves_to_its_call_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let failed = SpendLogRecord {
            status: Some("failure".to_owned()),
            ..row("settled-job")
        };
        queries::insert_spend_log_rows(Statements::new(&mut *tx, true), json_text(&[&failed])?)
            .await?;
        let charged = request("settled-job", "settled-job", "settled-job-call");
        let job = SpendLogWrite {
            delivery: charged.delivery.map(|delivery| SpendLogDelivery {
                is_batch: true,
                ..delivery
            }),
            ..charged
        };

        assert_eq!(
            write_ledger(&mut OneTransaction(&mut tx), &[&job]).await?,
            1
        );

        assert_eq!(
            ids(&mut *tx, LOGS, &["settled-job", "settled-job-call"]).await?,
            ["settled-job"]
        );
        assert_eq!(
            ids(&mut *tx, DELIVERY_REQUEST_IDS, &["settled-job"]).await?,
            ["settled-job"]
        );
        tx.rollback().await?;
        Ok(())
    }

    #[rstest]
    #[case::keeps_the_rest_of_its_metadata(
        "acompletion",
        Some("call-1"),
        Some(r#"{"n":18446744073709551616}"#),
        Some(("call-1", r#"{"n":18446744073709551616,"response_id":"provider-id"}"#))
    )]
    #[case::without_metadata("aresponses", Some("call-1"), None, Some(("call-1", r#"{"response_id":"provider-id"}"#)))]
    #[case::already_under_its_call_id("acompletion", Some("provider-id"), None, None)]
    #[case::without_a_call_id("acompletion", None, None, None)]
    #[case::with_an_empty_call_id("acompletion", Some(""), None, None)]
    #[case::a_row_that_settles_an_earlier_request("aretrieve_batch", Some("call-1"), None, None)]
    #[case::an_anthropic_messages_request("anthropic_messages", Some("call-1"), None, Some(("call-1", r#"{"response_id":"provider-id"}"#)))]
    #[case::a_call_id_shaped_like_a_batch_cost_row(
        "acompletion",
        Some("batch-1_batch_cost"),
        None,
        None
    )]
    fn a_log_moves_to_its_call_id_only_when_it_is_its_request_s_own_row(
        #[case] call_type: &str,
        #[case] call_id: Option<&str>,
        #[case] metadata: Option<&str>,
        #[case] expected: Option<(&str, &str)>,
    ) {
        let log = SpendLogRecord {
            call_type: call_type.to_owned(),
            litellm_call_id: call_id.map(str::to_owned),
            metadata: metadata.and_then(|metadata| JsonText::new(metadata.to_owned()).ok()),
            ..row("provider-id")
        };

        let moved = call_id_of_its_request(&log)
            .filter(|call_id| is_free_to_hold_a_log(call_id, &log))
            .and_then(|call_id| stored_under(&log, call_id));

        assert_eq!(
            moved.as_ref().map(|log| (
                log.request_id.as_str(),
                log.metadata.as_ref().map_or("", JsonText::get)
            )),
            expected
        );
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
}
