use super::queries;
use crate::Database;

pub struct ShadowEvalFunnelRepository {
    database: Database,
}

impl ShadowEvalFunnelRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn add_funnel_events(
        &self,
        input: AddFunnelEventsParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ShadowEvalFunnel"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::add_funnel_events(db, input).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct AddFunnelEventsParams<'a> {
    pub job_id: &'a str,
    pub not_sampled: i32,
    pub same_model: i32,
    pub unjudgeable: i32,
    pub shed: i32,
    pub withheld: i32,
}
