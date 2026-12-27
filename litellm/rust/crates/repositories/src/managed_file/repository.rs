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

    pub async fn delete_by_unified_file_id(
        &self,
        unified_file_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_unified_file_id(db, unified_file_id).await,
                )
            })
            .await
    }

    pub async fn delete_rows_by_unified_file_id_in(
        &self,
        unified_file_id_in: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_rows_by_unified_file_id_in(db, unified_file_id_in).await
                    },
                )
            })
            .await
    }
    pub async fn file_cursor(
        &self,
        all_owners: bool,
        creator: Option<&str>,
        team: Option<&str>,
        cursor: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::file_cursor(db, all_owners, creator, team, cursor).await
                    })
            })
            .await
    }

    pub async fn visible_file_page(
        &self,
        input: VisibleFilePageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        let (call, schema) = if input.model_keys.is_some() {
            (
                litellm_db::Call {
                    call_type: "query_raw",
                    table: None,
                    operation: None,
                },
                crate::database::DefaultSchema::SearchPath,
            )
        } else {
            (CALL, crate::database::DefaultSchema::Public)
        };
        self.database
            .run(call, || {
                self.database.query(side, schema, async |db| {
                    queries::visible_file_page(db, input).await
                })
            })
            .await
    }

    pub async fn by_any_file_id(
        &self,
        spellings: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::by_any_file_id(db, spellings).await
                    })
            })
            .await
    }

    pub async fn owned_provider_files(
        &self,
        all_owners: bool,
        creator: Option<&str>,
        team: Option<&str>,
        provider_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::owned_provider_files(db, all_owners, creator, team, provider_ids)
                            .await
                    })
            })
            .await
    }

    pub async fn provider_files(
        &self,
        spellings: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::provider_files(db, spellings).await
                    })
            })
            .await
    }

    pub async fn store_file(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::store_file(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn replace_contents_if_unchanged(
        &self,
        file_id: &str,
        expected: Option<&serde_json::value::RawValue>,
        replacement: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ManagedFileTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::replace_contents_if_unchanged(db, file_id, expected, replacement)
                            .await
                    },
                )
            })
            .await
    }
    pub async fn repoint_file_owner(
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
                    async |db| queries::repoint_file_owner(db, previous_owner, new_owner).await,
                )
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
            table: Some("LiteLLM_ManagedFileTable"),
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
}

#[derive(Clone, Copy)]
pub struct VisibleFilePageParams<'a> {
    pub all_owners: bool,
    pub creator: Option<&'a str>,
    pub team: Option<&'a str>,
    pub model_keys: Option<&'a [String]>,
    pub cursor: Option<&'a str>,
    pub ascending: bool,
    pub take: i64,
}
