use super::queries;
use crate::Database;

pub struct AgentRevisionRepository {
    database: Database,
}

impl AgentRevisionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn open_team_agent_ids(
        &self,
        agent_ids: &[String],
        team_ids: &[String],
        user_id: Option<&str>,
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
                    async |db| queries::open_team_agent_ids(db, agent_ids, team_ids, user_id).await,
                )
            })
            .await
    }
    pub async fn append_agent_version(
        &self,
        input: AppendAgentVersionParams<'_>,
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
                    async |db| queries::append_agent_version(db, input).await,
                )
            })
            .await
    }

    pub async fn version_config(
        &self,
        agent_id: &str,
        version: i32,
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
                    async |db| queries::version_config(db, agent_id, version).await,
                )
            })
            .await
    }

    pub async fn deploy_proposal(
        &self,
        proposal_id: &str,
        version: i32,
        actor: &str,
        note: Option<&str>,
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
                    async |db| {
                        queries::deploy_proposal(db, proposal_id, version, actor, note).await
                    },
                )
            })
            .await
    }

    pub async fn close_proposal(
        &self,
        proposal_id: &str,
        actor: &str,
        status: &str,
        note: Option<&str>,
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
                    async |db| queries::close_proposal(db, proposal_id, actor, status, note).await,
                )
            })
            .await
    }

    pub async fn get_own_change(
        &self,
        change_id: &str,
        actor: &str,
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
                    async |db| queries::get_own_change(db, change_id, actor).await,
                )
            })
            .await
    }

    pub async fn get_admin_change(
        &self,
        change_id: &str,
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
                    async |db| queries::get_admin_change(db, change_id).await,
                )
            })
            .await
    }

    pub async fn lock_own_change(
        &self,
        change_id: &str,
        actor: &str,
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
                    async |db| queries::lock_own_change(db, change_id, actor).await,
                )
            })
            .await
    }

    pub async fn lock_admin_change(
        &self,
        change_id: &str,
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
                    async |db| queries::lock_admin_change(db, change_id).await,
                )
            })
            .await
    }

    pub async fn change_at_version(
        &self,
        agent_id: &str,
        version: i32,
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
                    async |db| queries::change_at_version(db, agent_id, version).await,
                )
            })
            .await
    }

    pub async fn propose_change(
        &self,
        input: ProposeChangeParams<'_>,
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
                    async |db| queries::propose_change(db, input).await,
                )
            })
            .await
    }

    pub async fn change_versions(
        &self,
        agent_id: &str,
        before: Option<i32>,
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
                    async |db| queries::change_versions(db, agent_id, before).await,
                )
            })
            .await
    }

    pub async fn recent_changes(
        &self,
        kinds: &[String],
        status: Option<&str>,
        agent_id: Option<&str>,
        before: Option<chrono::DateTime<chrono::Utc>>,
        change_id: Option<&str>,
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
                        queries::recent_changes(db, kinds, status, agent_id, before, change_id)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn own_change_versions(
        &self,
        agent_id: &str,
        actor: &str,
        before: Option<i32>,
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
                    async |db| queries::own_change_versions(db, agent_id, actor, before).await,
                )
            })
            .await
    }

    pub async fn own_recent_changes(
        &self,
        input: OwnRecentChangesParams<'_>,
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
                    async |db| queries::own_recent_changes(db, input).await,
                )
            })
            .await
    }
    pub async fn readable_history_fields(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::readable_history_fields(db).await,
                )
            })
            .await
    }

    pub async fn history_page(
        &self,
        after: &str,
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
                    async |db| queries::history_page(db, after).await,
                )
            })
            .await
    }

    pub async fn replace_history_config(
        &self,
        replacement: &str,
        record_id: &str,
        original: &str,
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
                    async |db| {
                        queries::replace_history_config(db, replacement, record_id, original).await
                    },
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct AppendAgentVersionParams<'a> {
    pub revision_id: &'a str,
    pub agent_id: &'a str,
    pub kind: &'a str,
    pub made_from: Option<i32>,
    pub version: i32,
    pub actor: &'a str,
    pub saved_at: Option<&'a str>,
    pub decision_by: &'a str,
    pub config: Option<&'a str>,
    pub restored_from: Option<i32>,
}

#[derive(Clone, Copy)]
pub struct ProposeChangeParams<'a> {
    pub change_id: &'a str,
    pub agent_id: &'a str,
    pub kind: &'a str,
    pub made_from: Option<i32>,
    pub team_id: &'a str,
    pub team_created_at: &'a str,
    pub actor: &'a str,
    pub config: &'a str,
}

#[derive(Clone, Copy)]
pub struct OwnRecentChangesParams<'a> {
    pub kinds: &'a [String],
    pub actor: &'a str,
    pub status: Option<&'a str>,
    pub agent_id: Option<&'a str>,
    pub before: Option<chrono::DateTime<chrono::Utc>>,
    pub change_id: Option<&'a str>,
}
