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
}
