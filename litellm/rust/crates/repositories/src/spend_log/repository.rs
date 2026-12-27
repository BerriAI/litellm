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

use std::{collections::BTreeMap, time::Duration};

use chrono::{DateTime, Utc};
use litellm_db::Call;
use litellm_db::Error;
use serde::Serialize;
use serde_json::{Value, value::RawValue};
use sqlx::types::Json;

use super::queries;
use super::record::{SpendLogDelivery, SpendLogRecord, SpendLogWrite};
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

    pub async fn record_by_request_id(
        &self,
        request_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_request_id(db, request_id).await
                    })
            })
            .await
    }

    pub async fn records_by_request_id_in(
        &self,
        request_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_request_id_in(db, request_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_start_time_desc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_start_time_desc(db).await
                    })
            })
            .await
    }
    pub async fn branch_spend(
        &self,
        start_date: &str,
        end_date: &str,
        repositories: &serde_json::value::RawValue,
        casefold_repo: bool,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::branch_spend(db, start_date, end_date, repositories, casefold_repo)
                            .await
                    },
                )
            })
            .await
    }
    pub async fn interaction_billed(
        &self,
        interaction_id: &str,
        side: crate::Side,
    ) -> Result<bool, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::interaction_billed(db, interaction_id).await
                    })
            })
            .await
    }
    pub async fn key_window_seed(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::key_window_seed(db, entity_id, start_at).await,
                )
            })
            .await
    }

    pub async fn key_window_seed_before_batch(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::key_window_seed_before_batch(db, entity_id, start_at, before).await
                    },
                )
            })
            .await
    }

    pub async fn team_window_seed(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::team_window_seed(db, entity_id, start_at).await,
                )
            })
            .await
    }

    pub async fn team_window_seed_before_batch(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::team_window_seed_before_batch(db, entity_id, start_at, before)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn user_window_seed(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::user_window_seed(db, entity_id, start_at).await,
                )
            })
            .await
    }

    pub async fn user_window_seed_before_batch(
        &self,
        entity_id: &str,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::user_window_seed_before_batch(db, entity_id, start_at, before)
                            .await
                    },
                )
            })
            .await
    }
    pub async fn insert_spend_log_deliveries(
        &self,
        payloads: &serde_json::value::RawValue,
    ) -> Result<Vec<String>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::insert_spend_log_deliveries(db, payloads).await,
                )
            })
            .await
    }

    pub async fn delete_spend_log_deliveries(
        &self,
        delivery_ids: &[String],
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::delete_spend_log_deliveries(db, delivery_ids).await,
                )
            })
            .await
    }

    pub async fn insert_spend_log_rows(
        &self,
        records: &serde_json::value::RawValue,
    ) -> Result<Vec<String>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::insert_spend_log_rows(db, Json(records)).await,
                )
            })
            .await
    }

    pub async fn spend_log_jobs_charged_by_legacy(
        &self,
        request_ids: &[String],
    ) -> Result<Vec<String>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::spend_log_jobs_charged_by_legacy(db, request_ids).await,
                )
            })
            .await
    }

    pub async fn take_over_zero_cost_log(
        &self,
        request_id: &str,
        call_type: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::take_over_zero_cost_log(db, request_id, call_type, changes).await
                    },
                )
            })
            .await
    }
    pub async fn cache_activity_groups(
        &self,
        input: CacheActivityGroupsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::cache_activity_groups(db, input).await,
                )
            })
            .await
    }

    pub async fn cache_activity_errors(
        &self,
        input: CacheActivityErrorsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::cache_activity_errors(db, input).await,
                )
            })
            .await
    }

    pub async fn cache_key_alias_options(
        &self,
        input: CacheKeyAliasOptionsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::cache_key_alias_options(db, input).await,
                )
            })
            .await
    }

    pub async fn cache_model_options(
        &self,
        input: CacheModelOptionsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::cache_model_options(db, input).await,
                )
            })
            .await
    }

    pub async fn prompt_caching_requests(
        &self,
        input: PromptCachingRequestsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::prompt_caching_requests(db, input).await,
                )
            })
            .await
    }

    pub async fn team_spend_by_user(
        &self,
        input: TeamSpendByUserParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::team_spend_by_user(db, input).await,
                )
            })
            .await
    }

    pub async fn alias_history(
        &self,
        digests: &[String],
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        probe_size: i64,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::alias_history(db, digests, start, end, probe_size).await,
                )
            })
            .await
    }

    pub async fn global_activity(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::global_activity(db, start, end).await,
                )
            })
            .await
    }

    pub async fn user_activity(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::user_activity(db, start, end, user_id).await,
                )
            })
            .await
    }

    pub async fn activity_by_model(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::activity_by_model(db, start, end).await,
                )
            })
            .await
    }

    pub async fn user_model_activity(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::user_model_activity(db, start, end, user_id).await,
                )
            })
            .await
    }

    pub async fn user_provider_spend(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::user_provider_spend(db, start, end, user_id).await,
                )
            })
            .await
    }

    pub async fn global_provider_spend(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::global_provider_spend(db, start, end).await,
                )
            })
            .await
    }

    pub async fn report_for_key(
        &self,
        input: ReportForKeyParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::report_for_key(db, input).await,
                )
            })
            .await
    }

    pub async fn report_for_user(
        &self,
        input: ReportForUserParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::report_for_user(db, input).await,
                )
            })
            .await
    }

    pub async fn report_by_customer(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<&str>,
        customer_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::report_by_customer(db, start, end, team_id, customer_id).await
                    },
                )
            })
            .await
    }

    pub async fn report_by_key(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<&str>,
        customer_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::report_by_key(db, start, end, team_id, customer_id).await,
                )
            })
            .await
    }

    pub async fn key_model_breakdown(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        api_key: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::key_model_breakdown(db, start, end, api_key).await,
                )
            })
            .await
    }

    pub async fn organization_model_breakdown(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        organization_id: &str,
        team_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::organization_model_breakdown(
                            db,
                            start,
                            end,
                            organization_id,
                            team_ids,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn spend_by_team_alias(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::spend_by_team_alias(db, start, end).await,
                )
            })
            .await
    }

    pub async fn tag_totals_in_window(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::tag_totals_in_window(db, start, end).await,
                )
            })
            .await
    }

    pub async fn team_model_breakdown(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::team_model_breakdown(db, start, end, team_id).await,
                )
            })
            .await
    }

    pub async fn user_model_breakdown(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::user_model_breakdown(db, start, end, user_id).await,
                )
            })
            .await
    }

    pub async fn all_request_tags(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::all_request_tags(db).await,
                )
            })
            .await
    }

    pub async fn monthly_total(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_total(db).await,
                )
            })
            .await
    }

    pub async fn end_user_totals(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        api_key: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::end_user_totals(db, start, end, api_key).await,
                )
            })
            .await
    }

    pub async fn monthly_user_key_spend(
        &self,
        api_key: &str,
        user_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_user_key_spend(db, api_key, user_id).await,
                )
            })
            .await
    }

    pub async fn monthly_user_spend(
        &self,
        user_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_user_spend(db, user_id).await,
                )
            })
            .await
    }

    pub async fn top_user_keys(
        &self,
        user_id: Option<&str>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::top_user_keys(db, user_id, take).await,
                )
            })
            .await
    }

    pub async fn monthly_keys(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_keys(db).await,
                )
            })
            .await
    }

    pub async fn top_monthly_keys(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::top_monthly_keys(db, take).await,
                )
            })
            .await
    }

    pub async fn monthly_logs(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_logs(db).await,
                )
            })
            .await
    }

    pub async fn monthly_key_logs(
        &self,
        api_key: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_key_logs(db, api_key).await,
                )
            })
            .await
    }

    pub async fn top_monthly_models(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::top_monthly_models(db, take).await,
                )
            })
            .await
    }

    pub async fn top_user_models(
        &self,
        user_id: Option<&str>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::top_user_models(db, user_id, take).await,
                )
            })
            .await
    }

    pub async fn daily_team_totals(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::daily_team_totals(db).await,
                )
            })
            .await
    }

    pub async fn refresh_monthly_spend(&self) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::refresh_monthly_spend(db).await,
                )
            })
            .await
    }

    pub async fn monthly_spend_view_kind(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::monthly_spend_view_kind(db).await,
                )
            })
            .await
    }

    pub async fn all_end_users(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::all_end_users(db).await,
                )
            })
            .await
    }

    pub async fn daily_tag_spend(
        &self,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::daily_tag_spend(db, start, end).await,
                )
            })
            .await
    }

    pub async fn selected_tag_spend(
        &self,
        start: &str,
        end: &str,
        tags: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::selected_tag_spend(db, start, end, tags).await,
                )
            })
            .await
    }

    pub async fn team_report(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<&str>,
        customer_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::team_report(db, start, end, team_id, customer_id).await,
                )
            })
            .await
    }

    pub async fn customer_team_report(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: &str,
        customer_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::customer_team_report(db, start, end, team_id, customer_id).await
                    },
                )
            })
            .await
    }

    pub async fn disable_bitmap_scans(&self) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::disable_bitmap_scans(db).await,
                )
            })
            .await
    }
    pub async fn owners_by_request(
        &self,
        lookup_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::owners_by_request(db, lookup_id).await,
                )
            })
            .await
    }

    pub async fn payload_by_request(
        &self,
        input: PayloadByRequestParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::payload_by_request(db, input).await,
                )
            })
            .await
    }

    pub async fn owners_by_call(
        &self,
        lookup_id: &str,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::owners_by_call(db, lookup_id, start, end).await,
                )
            })
            .await
    }

    pub async fn payload_by_call(
        &self,
        input: PayloadByCallParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::payload_by_call(db, input).await,
                )
            })
            .await
    }

    pub async fn tag_breakdown(
        &self,
        input: TagBreakdownParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::tag_breakdown(db, input).await,
                )
            })
            .await
    }

    pub async fn session_logs(
        &self,
        input: SessionLogsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::session_logs(db, input).await,
                )
            })
            .await
    }

    pub async fn daily_summary(
        &self,
        input: DailySummaryParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::daily_summary(db, input).await,
                )
            })
            .await
    }

    pub async fn session_totals(
        &self,
        input: SessionTotalsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::session_totals(db, input).await,
                )
            })
            .await
    }

    pub async fn legacy_logs(
        &self,
        input: LegacyLogsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::legacy_logs(db, input).await
                    })
            })
            .await
    }

    pub async fn count_session_logs(
        &self,
        input: CountSessionLogsParams<'_>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_session_logs(db, input).await
                    })
            })
            .await
    }
    pub async fn referenced_turns(
        &self,
        ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::referenced_turns(db, ids).await,
                )
            })
            .await
    }

    pub async fn owned_session_turns(
        &self,
        ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::owned_session_turns(db, ids).await,
                )
            })
            .await
    }

    pub async fn owned_turns_on_path(
        &self,
        ids: &[String],
        path: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::owned_turns_on_path(db, ids, path).await,
                )
            })
            .await
    }

    pub async fn earlier_owned_turns(
        &self,
        ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::earlier_owned_turns(db, ids).await,
                )
            })
            .await
    }
    pub async fn tool_call_page(
        &self,
        input: ToolCallPageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::tool_call_page(db, input).await,
                )
            })
            .await
    }
    pub async fn estimated_rows(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::estimated_rows(db).await,
                )
            })
            .await
    }

    pub async fn matching_spend_logs(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_spend_logs(db, criteria).await
                    })
            })
            .await
    }

    pub async fn insert_request_if_new(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_SpendLogs"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_request_if_new(db, values).await,
                )
            })
            .await
    }
    pub async fn recent_identities(
        &self,
        input: RecentIdentitiesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::recent_identities(db, input).await,
                )
            })
            .await
    }
    pub async fn latency_per_token(
        &self,
        input: LatencyPerTokenParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::latency_per_token(db, input).await,
                )
            })
            .await
    }

    pub async fn slow_model_responses(
        &self,
        input: SlowModelResponsesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::slow_model_responses(db, input).await,
                )
            })
            .await
    }

    pub async fn request_first_token_time(
        &self,
        model_group: Option<&str>,
        start: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::request_first_token_time(db, model_group, start).await,
                )
            })
            .await
    }

    pub async fn daily_first_token_time(
        &self,
        model_group: Option<&str>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::daily_first_token_time(db, model_group, start, end).await,
                )
            })
            .await
    }
    pub async fn count_filtered_logs(
        &self,
        input: CountFilteredLogsParams<'_>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::count_filtered_logs(db, input).await,
                )
            })
            .await
    }

    pub async fn filtered_logs(
        &self,
        input: FilteredLogsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::filtered_logs(db, input).await,
                )
            })
            .await
    }

    pub async fn filtered_log_sessions(
        &self,
        input: FilteredLogsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::filtered_log_sessions(db, input).await,
                )
            })
            .await
    }

    pub async fn session_representatives(
        &self,
        input: SessionRepresentativesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::session_representatives(db, input).await,
                )
            })
            .await
    }

    pub async fn scan_log_sessions(
        &self,
        input: ScanLogSessionsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::scan_log_sessions(db, input).await,
                )
            })
            .await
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

    use super::{commit_ledger, first_write_per_delivery, json_text, queries, write_ledger};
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

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn changing_report_filters_does_not_leave_reusable_plans_on_the_connection(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let mut tx = database_pool?.begin().await?;
        let start = at("2026-11-02 00:00:00").and_utc();
        let logs = [
            ("west", "customer-a", "model-west"),
            ("east", "customer-b", "model-east"),
        ]
        .map(|(team, customer, model)| SpendLogRecord {
            team_id: Some(team.into()),
            end_user: Some(customer.into()),
            model: model.into(),
            user: Some("report-user".into()),
            ..row(model)
        });
        queries::insert_spend_log_rows(&mut *tx, json_text(&logs.each_ref())?).await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "The session catalog is outside the migrated schema"
        )]
        let retained = || {
            sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(
                "SELECT count(*) FROM pg_prepared_statements",
            ))
            .persistent(false)
        };
        let before = retained().fetch_one(&mut *tx).await?;
        for (team_id, customer_id, expected) in [
            (None, None, [true, true]),
            (Some("west"), None, [true, false]),
            (None, Some("customer-b"), [false, true]),
            (Some("west"), Some("customer-b"), [false, false]),
            (Some("east"), Some("customer-b"), [false, true]),
            (None, None, [true, true]),
            (None, Some("customer-a"), [true, false]),
            (Some("east"), None, [false, true]),
        ] {
            let key = super::ReportForKeyParams {
                start,
                end: start,
                api_key: "hashed",
                team_id,
                customer_id,
            };
            let user = super::ReportForUserParams {
                start,
                end: start,
                user_id: "report-user",
                team_id,
                customer_id,
            };
            for rows in [
                queries::team_report(&mut *tx, start, start, team_id, customer_id).await?,
                queries::report_by_customer(&mut *tx, start, start, team_id, customer_id).await?,
                queries::report_by_key(&mut *tx, start, start, team_id, customer_id).await?,
                queries::report_for_user(&mut *tx, user).await?,
                queries::report_for_key(&mut *tx, key).await?,
            ] {
                let visible = ["model-west", "model-east"]
                    .map(|model| rows.iter().any(|item| item.0.get().contains(model)));
                assert_eq!(visible, expected);
            }
        }
        assert_eq!(retained().fetch_one(&mut *tx).await?, before);
        tx.rollback().await?;
        Ok(())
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
        let database = crate::test_support::connected_database(postgres.url(), 2).await?;
        let repository = super::SpendLogRepository::new(database);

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
}

#[derive(Clone, Copy)]
pub struct CacheActivityGroupsParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub aliases: &'a serde_json::value::RawValue,
    pub models: &'a serde_json::value::RawValue,
    pub excluded: &'a serde_json::value::RawValue,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a serde_json::value::RawValue,
}

#[derive(Clone, Copy)]
pub struct CacheActivityErrorsParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub aliases: &'a serde_json::value::RawValue,
    pub models: &'a serde_json::value::RawValue,
    pub excluded: &'a serde_json::value::RawValue,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a serde_json::value::RawValue,
}

#[derive(Clone, Copy)]
pub struct CacheKeyAliasOptionsParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub excluded: &'a serde_json::value::RawValue,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a serde_json::value::RawValue,
}

#[derive(Clone, Copy)]
pub struct CacheModelOptionsParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub excluded: &'a serde_json::value::RawValue,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a serde_json::value::RawValue,
}

#[derive(Clone, Copy)]
pub struct PromptCachingRequestsParams<'a> {
    pub start: &'a str,
    pub end: &'a str,
    pub take: i32,
    pub cursor_time: Option<&'a str>,
    pub cursor_id: Option<&'a str>,
    pub selection: &'a str,
}

#[derive(Clone, Copy)]
pub struct TeamSpendByUserParams<'a> {
    pub start: &'a str,
    pub end: &'a str,
    pub teams: &'a [String],
    pub owner: Option<&'a str>,
    pub key_scope: Option<&'a [String]>,
}

#[derive(Clone, Copy)]
pub struct ReportForKeyParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub api_key: &'a str,
    pub team_id: Option<&'a str>,
    pub customer_id: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct ReportForUserParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub user_id: &'a str,
    pub team_id: Option<&'a str>,
    pub customer_id: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct PayloadByRequestParams<'a> {
    pub lookup_id: &'a str,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
}

#[derive(Clone, Copy)]
pub struct PayloadByCallParams<'a> {
    pub lookup_id: &'a str,
    pub start: Option<chrono::DateTime<chrono::Utc>>,
    pub end: Option<chrono::DateTime<chrono::Utc>>,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
}

#[derive(Clone, Copy)]
pub struct TagBreakdownParams<'a> {
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
    pub start: Option<chrono::DateTime<chrono::Utc>>,
    pub end: Option<chrono::DateTime<chrono::Utc>>,
}

#[derive(Clone, Copy)]
pub struct SessionLogsParams<'a> {
    pub session_id: &'a str,
    pub take: i64,
    pub skip: i64,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
}

#[derive(Clone, Copy)]
pub struct DailySummaryParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub api_key: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub user_id: Option<&'a str>,
    pub organizations: Option<&'a [String]>,
}

#[derive(Clone, Copy)]
pub struct SessionTotalsParams<'a> {
    pub session_ids: &'a [String],
    pub api_keys: &'a [String],
    pub name_size: i32,
    pub take: i32,
    pub organizations: Option<&'a [String]>,
}

#[derive(Clone, Copy)]
pub struct LegacyLogsParams<'a> {
    pub start: Option<chrono::DateTime<chrono::Utc>>,
    pub end: Option<chrono::DateTime<chrono::Utc>>,
    pub api_key: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub user_id: Option<&'a str>,
    pub organizations: Option<&'a [String]>,
    pub take: i64,
}

#[derive(Clone, Copy)]
pub struct CountSessionLogsParams<'a> {
    pub session_id: &'a str,
    pub unrestricted: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
}

#[derive(Clone, Copy)]
pub struct ToolCallPageParams<'a> {
    pub start: &'a str,
    pub end: &'a str,
    pub user_id: Option<&'a str>,
    pub team_id: Option<&'a str>,
    pub server: Option<&'a str>,
    pub tool: Option<&'a str>,
    pub status: Option<&'a str>,
    pub cursor: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub take: i32,
    pub server_id: Option<&'a str>,
    pub name: Option<&'a str>,
    pub server_name: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct RecentIdentitiesParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub end_user: bool,
    pub search: Option<&'a str>,
    pub all_rows: bool,
    pub owner: Option<&'a str>,
    pub teams: &'a [String],
    pub scan_limit: i64,
    pub take: i64,
    pub skip: i64,
}

#[derive(Clone, Copy)]
pub struct LatencyPerTokenParams<'a> {
    pub model_group: Option<&'a str>,
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub api_key: &'a str,
    pub customer: &'a str,
}

#[derive(Clone, Copy)]
pub struct SlowModelResponsesParams<'a> {
    pub threshold_seconds: i32,
    pub model_group: Option<&'a str>,
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub api_key: &'a str,
    pub customer: &'a str,
}

#[derive(Clone, Copy)]
pub struct SpendLogFilters<'a> {
    pub criteria: &'a serde_json::value::RawValue,
    pub start: Option<chrono::DateTime<chrono::Utc>>,
    pub end: Option<chrono::DateTime<chrono::Utc>>,
    pub organizations: Option<&'a [String]>,
    pub scope_keys: Option<&'a [String]>,
    pub teams: &'a [String],
    pub excluded_keys: &'a [String],
}

#[derive(Clone, Copy)]
pub struct CountFilteredLogsParams<'a> {
    pub filters: SpendLogFilters<'a>,
    pub by_session: bool,
    pub limit: i64,
}

#[derive(Clone, Copy)]
pub struct FilteredLogsParams<'a> {
    pub filters: SpendLogFilters<'a>,
    pub order_by: &'a str,
    pub descending: bool,
    pub take: i64,
    pub skip: i64,
}

#[derive(Clone, Copy)]
pub struct SessionRepresentativesParams<'a> {
    pub filters: SpendLogFilters<'a>,
    pub sessions: &'a [String],
    pub keys: &'a [String],
}

#[derive(Clone, Copy)]
pub struct ScanLogSessionsParams<'a> {
    pub filters: SpendLogFilters<'a>,
    pub scan_limit: Option<i64>,
    pub last_activity: Option<&'a str>,
    pub session_key: Option<&'a str>,
    pub api_key: Option<&'a str>,
    pub descending: bool,
    pub take: i64,
    pub skip: i64,
}
