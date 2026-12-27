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
}
