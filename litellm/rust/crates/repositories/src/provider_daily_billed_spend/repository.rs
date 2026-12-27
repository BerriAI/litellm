use super::queries;
use crate::Database;

pub struct ProviderDailyBilledSpendRepository {
    database: Database,
}

impl ProviderDailyBilledSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn store_provider_bill(
        &self,
        provider: &str,
        days: &[String],
        spend: &[f64],
        scope: &str,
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
                    async |db| queries::store_provider_bill(db, provider, days, spend, scope).await,
                )
            })
            .await
    }
}
