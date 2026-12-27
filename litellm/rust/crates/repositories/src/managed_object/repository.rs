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
    pub async fn batch_cursor(
        &self,
        all_owners: bool,
        creator: Option<&str>,
        team: Option<&str>,
        cursor: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::batch_cursor(db, all_owners, creator, team, cursor).await
                    })
            })
            .await
    }

    pub async fn visible_batch_page(
        &self,
        input: VisibleBatchPageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::visible_batch_page(db, input).await
                    })
            })
            .await
    }

    pub async fn first_by_either_object_id(
        &self,
        object_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_by_either_object_id(db, object_id).await
                    })
            })
            .await
    }

    pub async fn refresh_stored_object(
        &self,
        unified_object_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::refresh_stored_object(db, unified_object_id, changes).await,
                )
            })
            .await
    }

    pub async fn store_object(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::store_object(db, insert_values, changes).await,
                )
            })
            .await
    }

    pub async fn track_background_response(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::track_background_response(db, values).await,
                )
            })
            .await
    }

    pub async fn legacy_polling_batches(
        &self,
        input: LegacyPollingBatchesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::legacy_polling_batches(db, input).await
                    })
            })
            .await
    }

    pub async fn legacy_expire_unfinished_batch(
        &self,
        record_id: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
        terminal: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::legacy_expire_unfinished_batch(db, record_id, updated_at, terminal)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn legacy_finalize_unbilled_batch(
        &self,
        record_id: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
        status: &str,
        file_object: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::legacy_finalize_unbilled_batch(
                            db,
                            record_id,
                            updated_at,
                            status,
                            file_object,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn legacy_retire_batch(
        &self,
        record_id: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::legacy_retire_batch(db, record_id, updated_at).await,
                )
            })
            .await
    }

    pub async fn polling_batches(
        &self,
        input: PollingBatchesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::polling_batches(db, input).await
                    })
            })
            .await
    }

    pub async fn expire_unfinished_batch(
        &self,
        record_id: &str,
        terminal: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::expire_unfinished_batch(db, record_id, terminal).await,
                )
            })
            .await
    }

    pub async fn finalize_unbilled_batch(
        &self,
        record_id: &str,
        status: &str,
        file_object: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::finalize_unbilled_batch(db, record_id, status, file_object).await
                    },
                )
            })
            .await
    }

    pub async fn retire_batch(&self, record_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::retire_batch(db, record_id).await,
                )
            })
            .await
    }
    pub async fn advance_batch_if_unchanged(
        &self,
        input: AdvanceBatchIfUnchangedParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::advance_batch_if_unchanged(db, input).await,
                )
            })
            .await
    }
    pub async fn insert_container(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_container(db, values).await,
                )
            })
            .await
    }

    pub async fn repoint_object_owner(
        &self,
        previous_owner: &str,
        new_owner: &str,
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
                    async |db| queries::repoint_object_owner(db, previous_owner, new_owner).await,
                )
            })
            .await
    }
    pub async fn object_cursor(
        &self,
        all_owners: bool,
        creator: Option<&str>,
        team: Option<&str>,
        cursor: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::object_cursor(db, all_owners, creator, team, cursor).await
                    })
            })
            .await
    }

    pub async fn passthrough_page(
        &self,
        input: crate::PassthroughPageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::passthrough_page(db, input).await
                    })
            })
            .await
    }
    pub async fn retire_completed_batch(
        &self,
        batch_id: &str,
        status: Option<&str>,
        file_object: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::retire_completed_batch(
                            db,
                            batch_id,
                            status,
                            file_object,
                            updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn save_batch_response(
        &self,
        batch_id: &str,
        status: Option<&str>,
        file_object: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedObjectTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::save_batch_response(db, batch_id, status, file_object, updated_at)
                            .await
                    },
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct VisibleBatchPageParams<'a> {
    pub all_owners: bool,
    pub creator: Option<&'a str>,
    pub team: Option<&'a str>,
    pub cursor: Option<&'a str>,
    pub take: i64,
}

#[derive(Clone, Copy)]
pub struct LegacyPollingBatchesParams<'a> {
    pub excluded_statuses: &'a [String],
    pub prefix: Option<&'a str>,
    pub through: chrono::DateTime<chrono::Utc>,
    pub since: Option<chrono::DateTime<chrono::Utc>>,
    pub after_time: Option<chrono::DateTime<chrono::Utc>>,
    pub after_id: Option<&'a str>,
    pub take: i64,
}

#[derive(Clone, Copy)]
pub struct PollingBatchesParams<'a> {
    pub excluded_statuses: &'a [String],
    pub prefix: Option<&'a str>,
    pub through: chrono::DateTime<chrono::Utc>,
    pub since: Option<chrono::DateTime<chrono::Utc>>,
    pub after_time: Option<chrono::DateTime<chrono::Utc>>,
    pub after_id: Option<&'a str>,
    pub take: i64,
}

#[derive(Clone, Copy)]
pub struct AdvanceBatchIfUnchangedParams<'a> {
    pub batch_id: &'a str,
    pub expected_status: Option<&'a str>,
    pub before: Option<chrono::DateTime<chrono::Utc>>,
    pub file_object: &'a serde_json::value::RawValue,
    pub status: &'a str,
    pub updated_by: Option<&'a str>,
}
