use super::queries;
use crate::Database;

pub struct ManagedObjectRepository {
    database: Database,
}

impl ManagedObjectRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_file_purpose_and_batch_processed(
        &self,
        file_purpose: &str,
        batch_processed: bool,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_file_purpose_and_batch_processed(
                            db,
                            file_purpose,
                            batch_processed,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn first_record_by_model_object_id_and_file_purpose(
        &self,
        model_object_id: &str,
        file_purpose: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_model_object_id_and_file_purpose(
                            db,
                            model_object_id,
                            file_purpose,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn first_record_by_unified_object_id_and_file_purpose(
        &self,
        unified_object_id: &str,
        file_purpose: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_unified_object_id_and_file_purpose(
                            db,
                            unified_object_id,
                            file_purpose,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_status_in_and_file_purpose_by_created_at_asc_take(
        &self,
        status_in: &[String],
        file_purpose: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_status_in_and_file_purpose_by_created_at_asc_take(
                            db,
                            status_in,
                            file_purpose,
                            take,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
        &self,
        file_purpose: &str,
        batch_processed: bool,
        status_not_in: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database.run(READ, || self.database.query(side, crate::database::DefaultSchema::Public,
                async |db| queries::records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(db, file_purpose, batch_processed, status_not_in, take).await)).await
    }

    pub async fn first_record_by_unified_object_id(
        &self,
        unified_object_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_unified_object_id(db, unified_object_id).await
                    })
            })
            .await
    }

    pub async fn records_by_file_purpose_and_created_by_in(
        &self,
        file_purpose: &str,
        created_by_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_file_purpose_and_created_by_in(
                            db,
                            file_purpose,
                            created_by_in,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn record_by_model_object_id(
        &self,
        model_object_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_model_object_id(db, model_object_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_model_object_id(
        &self,
        model_object_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_model_object_id(db, model_object_id).await
                    })
            })
            .await
    }

    pub async fn set_batch_status_if_unprocessed(
        &self,
        id_value: &str,
        batch_processed: bool,
        new_batch_processed: bool,
        status: Option<&str>,
        file_object: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::set_batch_status_if_unprocessed(
                            db,
                            id_value,
                            batch_processed,
                            new_batch_processed,
                            status,
                            file_object,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_status_and_file_object_by_id(
        &self,
        id_value: &str,
        status: Option<&str>,
        file_object: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_status_and_file_object_by_id(
                            db,
                            id_value,
                            status,
                            file_object,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_status_by_id_and_status_in(
        &self,
        id_value: &str,
        status_in: &[String],
        status: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_status_by_id_and_status_in(
                            db, id_value, status_in, status,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_model_object_id_by_id(
        &self,
        id_value: &str,
        model_object_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_model_object_id_by_id(db, id_value, model_object_id)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_status_by_id_and_status(
        &self,
        id_value: &str,
        status: Option<&str>,
        new_status: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_status_by_id_and_status(
                            db, id_value, status, new_status,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_status_by_id_in(
        &self,
        id_in: &[String],
        status: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_rows_status_by_id_in(db, id_in, status).await,
                )
            })
            .await
    }

    pub async fn update_container_owner(
        &self,
        model_object_id: &str,
        unified_object_id: &str,
        file_object: &serde_json::value::RawValue,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_container_owner(
                            db,
                            model_object_id,
                            unified_object_id,
                            file_object,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_file_object(
        &self,
        unified_object_id: &str,
        file_object: &serde_json::value::RawValue,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_file_object(db, unified_object_id, file_object, updated_by)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn touch_object(
        &self,
        unified_object_id: &str,
        updated_by: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::touch_object(db, unified_object_id, updated_by).await,
                )
            })
            .await
    }
    pub async fn expire_stale_responses(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
        batch_size: i64,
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
                    async |db| queries::expire_stale_responses(db, cutoff, batch_size).await,
                )
            })
            .await
    }
}
