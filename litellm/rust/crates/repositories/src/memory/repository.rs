use super::queries;
use crate::Database;

pub struct MemoryRepository {
    database: Database,
}

impl MemoryRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn agent_key(&self, key: &str) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::agent_key(db, key).await,
                )
            })
            .await
    }

    pub async fn remove_fact(
        &self,
        input: RemoveFactParams<'_>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::remove_fact(db, input).await,
                )
            })
            .await
    }

    pub async fn visible_fact(
        &self,
        input: VisibleFactParams<'_>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::visible_fact(db, input).await,
                )
            })
            .await
    }

    pub async fn insert_fact(
        &self,
        input: InsertFactParams<'_>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::insert_fact(db, input).await,
                )
            })
            .await
    }

    pub async fn update_fact(
        &self,
        input: UpdateFactParams<'_>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::update_fact(db, input).await,
                )
            })
            .await
    }

    pub async fn search_facts(
        &self,
        input: SearchFactsParams<'_>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::search_facts(db, input).await,
                )
            })
            .await
    }

    pub async fn list_spaces(
        &self,
        viewer: Option<&str>,
        agent: Option<&str>,
        team: Option<&str>,
        grants: &str,
        configured: bool,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::list_spaces(db, viewer, agent, team, grants, configured).await
                    },
                )
            })
            .await
    }

    pub async fn legacy_by_key(
        &self,
        admin: bool,
        user_id: Option<&str>,
        team_id: Option<&str>,
        key: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::legacy_by_key(db, admin, user_id, team_id, key).await
                    })
            })
            .await
    }

    pub async fn count_legacy(
        &self,
        input: CountLegacyParams<'_>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_legacy(db, input).await
                    })
            })
            .await
    }

    pub async fn legacy_page(
        &self,
        input: LegacyPageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::legacy_page(db, input).await
                    })
            })
            .await
    }

    pub async fn create_memory(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_memory(db, values).await,
                )
            })
            .await
    }

    pub async fn edit_memory(
        &self,
        memory_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::edit_memory(db, memory_id, changes).await,
                )
            })
            .await
    }

    pub async fn delete_memory(
        &self,
        memory_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_MemoryTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_memory(db, memory_id).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct RemoveFactParams<'a> {
    pub viewer: Option<&'a str>,
    pub agent: Option<&'a str>,
    pub team: Option<&'a str>,
    pub grants: &'a str,
    pub configured: bool,
    pub key: &'a str,
}

#[derive(Clone, Copy)]
pub struct VisibleFactParams<'a> {
    pub viewer: Option<&'a str>,
    pub agent: Option<&'a str>,
    pub team: Option<&'a str>,
    pub grants: &'a str,
    pub configured: bool,
    pub key: &'a str,
}

#[derive(Clone, Copy)]
pub struct InsertFactParams<'a> {
    pub viewer: Option<&'a str>,
    pub agent: Option<&'a str>,
    pub team: Option<&'a str>,
    pub grants: &'a str,
    pub configured: bool,
    pub memory_id: &'a str,
    pub content: &'a str,
    pub scope: &'a str,
    pub scope_id: &'a str,
    pub model: Option<&'a str>,
    pub embedding: &'a str,
    pub vector_key: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct UpdateFactParams<'a> {
    pub viewer: Option<&'a str>,
    pub agent: Option<&'a str>,
    pub team: Option<&'a str>,
    pub grants: &'a str,
    pub configured: bool,
    pub memory_id: &'a str,
    pub content: &'a str,
    pub scope: &'a str,
    pub scope_id: &'a str,
    pub model: Option<&'a str>,
    pub embedding: &'a str,
    pub vector_key: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct SearchFactsParams<'a> {
    pub viewer: Option<&'a str>,
    pub agent: Option<&'a str>,
    pub team: Option<&'a str>,
    pub grants: &'a str,
    pub configured: bool,
    pub scope: Option<&'a str>,
    pub scope_id: Option<&'a str>,
    pub query: &'a str,
    pub embedding: &'a str,
    pub model: Option<&'a str>,
    pub distances: &'a str,
    pub limit: i64,
    pub offset: i64,
}

#[derive(Clone, Copy)]
pub struct CountLegacyParams<'a> {
    pub admin: bool,
    pub user_id: Option<&'a str>,
    pub team_id: Option<&'a str>,
    pub search: Option<&'a str>,
    pub prefix: Option<&'a str>,
    pub key: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct LegacyPageParams<'a> {
    pub admin: bool,
    pub user_id: Option<&'a str>,
    pub team_id: Option<&'a str>,
    pub search: Option<&'a str>,
    pub prefix: Option<&'a str>,
    pub key: Option<&'a str>,
    pub take: i64,
    pub skip: i64,
}
