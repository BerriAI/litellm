use super::queries;
use crate::Database;

pub struct ManagedFileRepository {
    database: Database,
}

impl ManagedFileRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_unified_file_id(
        &self,
        unified_file_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_unified_file_id(db, unified_file_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_flat_model_file_ids_has(
        &self,
        flat_model_file_ids_has: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_flat_model_file_ids_has(
                            db,
                            flat_model_file_ids_has,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_flat_model_file_ids_has(
        &self,
        flat_model_file_ids_has: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_flat_model_file_ids_has(db, flat_model_file_ids_has)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_flat_model_file_ids_has_by_created_at_asc(
        &self,
        flat_model_file_ids_has: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_flat_model_file_ids_has_by_created_at_asc(
                            db,
                            flat_model_file_ids_has,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_unified_file_id_in(
        &self,
        unified_file_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_unified_file_id_in(db, unified_file_id_in).await
                    })
            })
            .await
    }
}
