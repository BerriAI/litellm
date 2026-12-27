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

    pub async fn update_rows_is_latest_by_policy_name(
        &self,
        policy_name: &str,
        is_latest: bool,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_is_latest_by_policy_name(db, policy_name, is_latest)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn delete_rows_by_policy_name(
        &self,
        policy_name: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_policy_name(db, policy_name).await,
                )
            })
            .await
    }

    pub async fn delete_by_policy_id(
        &self,
        policy_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_policy_id(db, policy_id).await,
                )
            })
            .await
    }

    pub async fn publish_version(
        &self,
        policy_id: &str,
        version_status: &str,
        published_at: Option<chrono::DateTime<chrono::Utc>>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::publish_version(
                            db,
                            policy_id,
                            version_status,
                            published_at,
                            updated_at,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn retire_versions(
        &self,
        policy_name: &str,
        version_status: &str,
        new_version_status: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::retire_versions(
                            db,
                            policy_name,
                            version_status,
                            new_version_status,
                            updated_at,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn promote_version(
        &self,
        policy_id: &str,
        version_status: &str,
        production_at: Option<chrono::DateTime<chrono::Utc>>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::promote_version(
                            db,
                            policy_id,
                            version_status,
                            production_at,
                            updated_at,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn insert_policy(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_policy(db, values).await,
                )
            })
            .await
    }

    pub async fn policy_versions(
        &self,
        status: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::policy_versions(db, status).await
                    })
            })
            .await
    }

    pub async fn edit_policy(
        &self,
        policy_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_PolicyTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::edit_policy(db, policy_id, changes).await,
                )
            })
            .await
    }
}
