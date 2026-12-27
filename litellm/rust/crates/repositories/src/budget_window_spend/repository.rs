//! The budget window spend repository: the spend recorded against one budget window, read by its primary key for
//! the counter reseed and the shared model budget windows.

use chrono::{DateTime, Utc};
use litellm_db::Call;

use super::queries::{self, BudgetWindowSpend};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_WINDOW_SPEND: Call = Call {
    call_type: "find_unique",
    table: Some("LiteLLM_BudgetWindowSpend"),
    operation: Some("find_unique"),
};

/// Reads `LiteLLM_BudgetWindowSpend`.
pub struct BudgetWindowSpendRepository {
    database: Database,
}

impl BudgetWindowSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The window row at (`entity_type`, `entity_id`, `window_duration`) read from `side`, or `None` when no window
    /// has been recorded.
    pub async fn find(
        &self,
        entity_type: &str,
        entity_id: &str,
        window_duration: &str,
        side: Side,
    ) -> Result<Option<BudgetWindowSpend>, litellm_db::Error> {
        self.database
            .run(FIND_WINDOW_SPEND, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_window_spend(db, entity_type, entity_id, window_duration)
                            .await
                    })
            })
            .await
    }

    pub async fn open(
        &self,
        entity_type: &str,
        entity_id: &str,
        window_duration: &str,
        start: DateTime<Utc>,
        replaces: Option<DateTime<Utc>>,
    ) -> Result<(), litellm_db::Error> {
        const OPEN: Call = Call {
            call_type: "open_window_spend_row",
            table: Some("LiteLLM_BudgetWindowSpend"),
            operation: None,
        };
        self.database
            .run(OPEN, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::open_window(
                            db,
                            entity_type,
                            entity_id,
                            window_duration,
                            start.naive_utc(),
                            replaces.map(|time| time.naive_utc()),
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn records_by_entity_id_in_and_entity_type(
        &self,
        entity_id_in: &[String],
        entity_type: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BudgetWindowSpend"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_entity_id_in_and_entity_type(
                            db,
                            entity_id_in,
                            entity_type,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn roll_window(
        &self,
        entity_type: &str,
        entity_id: &str,
        duration: &str,
        window_start: chrono::DateTime<chrono::Utc>,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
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
                    async |db| {
                        queries::roll_window(
                            db,
                            entity_type,
                            entity_id,
                            duration,
                            window_start,
                            now,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn existing_windows(
        &self,
        entity_types: &[String],
        entity_ids: &[String],
        durations: &[String],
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
                        queries::existing_windows(db, entity_types, entity_ids, durations).await
                    },
                )
            })
            .await
    }

    pub async fn write_and_return_window(
        &self,
        input: WriteAndReturnWindowParams<'_>,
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
                    async |db| queries::write_and_return_window(db, input).await,
                )
            })
            .await
    }

    pub async fn write_window(
        &self,
        input: WriteWindowParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::write_window(db, input).await,
                )
            })
            .await
    }
    pub async fn roll_spend_windows(
        &self,
        entity_type: &str,
        entity_id: &str,
        durations: &[String],
        starts: &[String],
        written_at: &str,
    ) -> Result<u64, litellm_db::Error> {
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
                    async |db| {
                        queries::roll_spend_windows(
                            db,
                            entity_type,
                            entity_id,
                            durations,
                            starts,
                            written_at,
                        )
                        .await
                    },
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct WriteAndReturnWindowParams<'a> {
    pub entity_type: &'a str,
    pub entity_id: &'a str,
    pub duration: &'a str,
    pub window_start: chrono::DateTime<chrono::Utc>,
    pub opening_spend: f64,
    pub increment: f64,
    pub written_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Clone, Copy)]
pub struct WriteWindowParams<'a> {
    pub entity_type: &'a str,
    pub entity_id: &'a str,
    pub duration: &'a str,
    pub window_start: chrono::DateTime<chrono::Utc>,
    pub opening_spend: f64,
    pub increment: f64,
    pub written_at: chrono::DateTime<chrono::Utc>,
}
