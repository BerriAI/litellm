use super::queries;
use crate::{Database, Side, database::DefaultSchema};
use chrono::{NaiveDate, NaiveDateTime};
use litellm_db::{Call, Error};

pub struct RetentionRepository {
    database: Database,
}

pub enum RetentionCutoff {
    Logs(NaiveDateTime),
    ToolIndex(NaiveDateTime),
    GuardrailIndex(NaiveDateTime),
    RouterSession(NaiveDateTime),
    RouterUserSession(NaiveDateTime),
    RouterDay(String),
    Health(NaiveDateTime),
    TagDay(String),
}

impl RetentionCutoff {
    fn table(&self) -> &'static str {
        match self {
            Self::Logs(_) => "LiteLLM_SpendLogs",
            Self::ToolIndex(_) => "LiteLLM_SpendLogToolIndex",
            Self::GuardrailIndex(_) => "LiteLLM_SpendLogGuardrailIndex",
            Self::RouterSession(_) => "LiteLLM_AutoRouterSession",
            Self::RouterUserSession(_) => "LiteLLM_AutoRouterUserSession",
            Self::RouterDay(_) => "LiteLLM_AutoRouterDailySpend",
            Self::Health(_) => "LiteLLM_HealthCheckTable",
            Self::TagDay(_) => "LiteLLM_DailyTagSpend",
        }
    }
}

pub struct StorageTotals {
    pub allocated_bytes: i64,
    pub live_rows: i64,
    pub dead_rows: i64,
    pub inserted_total: i64,
    pub deleted_total: i64,
}

pub struct PartitionInfo {
    pub name: String,
    pub bound: String,
}

impl RetentionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn delete_expired(&self, cutoff: &RetentionCutoff, limit: i64) -> Result<u64, Error> {
        self.database
            .run(
                Call {
                    call_type: "cleanup_expired_rows",
                    table: Some(cutoff.table()),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::delete_expired(db, cutoff, limit).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn count_expired(&self, cutoff: &RetentionCutoff, limit: i64) -> Result<i64, Error> {
        self.database
            .run(
                Call {
                    call_type: "count_expired_rows",
                    table: Some(cutoff.table()),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::count_expired(db, cutoff, limit).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn measure_storage(&self) -> Result<StorageTotals, Error> {
        self.database
            .run(
                Call {
                    call_type: "measure_storage",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::measure_storage(db).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn analyze(&self) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "analyze",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::analyze(db).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn load_size_state(&self, param: &str) -> Result<Option<String>, Error> {
        self.database
            .run(
                Call {
                    call_type: "load_size_state",
                    table: Some("LiteLLM_Config"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::load_size_state(db, param).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn save_size_state(&self, param: &str, state: &str) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "save_size_state",
                    table: Some("LiteLLM_Config"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::save_size_state(db, param, state).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn size_step_cutoff(&self, offset: i64) -> Result<Option<NaiveDateTime>, Error> {
        self.database
            .run(
                Call {
                    call_type: "size_step_cutoff",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::size_step_cutoff(db, offset).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn is_partitioned(&self) -> Result<bool, Error> {
        self.database
            .run(
                Call {
                    call_type: "check_spend_log_partitioning",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::is_partitioned(db).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn list_partitions(&self) -> Result<Vec<PartitionInfo>, Error> {
        self.database
            .run(
                Call {
                    call_type: "list_spend_log_partitions",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::list_partitions(db).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn ensure_partition(
        &self,
        name: &str,
        lower: NaiveDate,
        upper: NaiveDate,
    ) -> Result<(), Error> {
        let args = serde_json::json!({"name":name,"lower":lower,"upper":upper}).to_string();
        self.database
            .run(
                Call {
                    call_type: "create_spend_log_partition",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |tx| {
                            tx.set_partition_args(&args).await?;
                            queries::ensure_partition(tx.executor()).await
                        })
                        .await
                },
            )
            .await
    }
    pub async fn drop_partition(&self, name: &str, bound: &str) -> Result<(), Error> {
        let args = serde_json::json!({"name":name,"bound":bound}).to_string();
        self.database
            .run(
                Call {
                    call_type: "create_spend_log_partition",
                    table: Some("LiteLLM_SpendLogs"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |tx| {
                            tx.set_partition_args(&args).await?;
                            queries::drop_partition(tx.executor()).await
                        })
                        .await
                },
            )
            .await
    }
}
