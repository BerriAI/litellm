use super::queries;
use crate::Database;

pub struct PolicyRepository {
    database: Database,
}

impl PolicyRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn record_by_policy_id(
        &self,
        policy_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_policy_id(db, policy_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_policy_name_and_version_status(
        &self,
        policy_name: &str,
        version_status: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_policy_name_and_version_status(
                            db,
                            policy_name,
                            version_status,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn first_record_by_policy_name_by_version_number_desc(
        &self,
        policy_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_policy_name_by_version_number_desc(db, policy_name)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_policy_name_by_version_number_desc(
        &self,
        policy_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_policy_name_by_version_number_desc(db, policy_name)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_version_status_in_by_created_at_desc(
        &self,
        version_status_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_version_status_in_by_created_at_desc(
                            db,
                            version_status_in,
                        )
                        .await
                    })
            })
            .await
    }
}
