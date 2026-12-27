use super::queries;
use crate::Database;

pub struct AdaptiveRouterStateRepository {
    database: Database,
}

impl AdaptiveRouterStateRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_router_name(
        &self,
        router_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_AdaptiveRouterState"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_router_name(db, router_name).await
                    })
            })
            .await
    }
    pub async fn add_signals(&self, input: AddSignalsParams<'_>) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_AdaptiveRouterState"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::add_signals(db, input).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct AddSignalsParams<'a> {
    pub router: &'a str,
    pub request_type: &'a str,
    pub model: &'a str,
    pub alpha: f64,
    pub beta: f64,
    pub samples: i32,
}
