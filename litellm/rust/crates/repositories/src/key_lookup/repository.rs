//! The key lookup repository: which keys an alias, a user, a team or a project has, for the checks management
//! endpoints and JWT auth make before they write.

use litellm_db::Call;

use super::queries::{self, KeyLimits};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_KEY: Call = Call {
    call_type: "find_first",
    table: Some("LiteLLM_VerificationToken"),
    operation: Some("find_first"),
};

const FIND_KEYS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_VerificationToken"),
    operation: Some("find_many"),
};

/// Looks virtual keys up by what they belong to. Every read prefers the replica.
pub struct KeyLookupRepository {
    database: Database,
}

impl KeyLookupRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Whether a key other than `except_token` has the alias `key_alias`.
    pub async fn alias_in_use(
        &self,
        key_alias: &str,
        except_token: Option<&str>,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(FIND_KEY, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::key_alias_in_use(db, key_alias, except_token).await
                    })
            })
            .await
    }

    /// The hash of every key `user_id` owns, in no particular order.
    pub async fn tokens_of_user(&self, user_id: &str) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(FIND_KEYS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_user_tokens(db, user_id).await
                    })
            })
            .await
    }

    /// How many keys belong to `project_id`.
    pub async fn count_of_project(&self, project_id: &str) -> Result<i64, litellm_db::Error> {
        self.database
            .run(FIND_KEYS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::count_project_keys(db, project_id).await
                    })
            })
            .await
    }

    /// The limits of every key of `team_id`, in no particular order.
    pub async fn limits_of_team(&self, team_id: &str) -> Result<Vec<KeyLimits>, litellm_db::Error> {
        self.database
            .run(FIND_KEYS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_team_key_limits(db, team_id).await
                    })
            })
            .await
    }

    /// The hash of the newest key of `user_id` in `team_id`, `None` being no team, that JWT auth may reuse: one
    /// that never expires, is not blocked, is not a UI session, and was not registered by JWT auth itself.
    pub async fn newest_reusable_token(
        &self,
        user_id: &str,
        team_id: Option<&str>,
        ui_session_team_id: &str,
    ) -> Result<Option<String>, litellm_db::Error> {
        self.database
            .run(FIND_KEYS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_newest_reusable_token(
                            db,
                            user_id,
                            team_id,
                            ui_session_team_id,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn record_by_token(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_token(db, token).await
                    })
            })
            .await
    }

    pub async fn records_by_agent_id_in(
        &self,
        agent_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_agent_id_in(db, agent_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_and_expires_lt_take(
        &self,
        team_id: &str,
        expires_lt: chrono::DateTime<chrono::Utc>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_and_expires_lt_take(
                            db, team_id, expires_lt, take,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_token_in(
        &self,
        token_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_token_in(db, token_in).await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn record_by_token_with_object_permission(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_token_with_object_permission(db, token).await
                    })
            })
            .await
    }

    pub async fn records_by_key_alias_take(
        &self,
        key_alias: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_key_alias_take(db, key_alias, take).await
                    })
            })
            .await
    }

    pub async fn record_by_key_id_with_object_permission(
        &self,
        key_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_key_id_with_object_permission(db, key_id).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_and_token_in(
        &self,
        team_id: &str,
        token_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_and_token_in(db, team_id, token_in).await
                    })
            })
            .await
    }

    pub async fn records_by_key_alias_in(
        &self,
        key_alias_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_key_alias_in(db, key_alias_in).await
                    })
            })
            .await
    }

    pub async fn record_by_key_id(
        &self,
        key_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_key_id(db, key_id).await
                    })
            })
            .await
    }

    pub async fn record_by_token_with_budget(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_token_with_budget(db, token).await
                    })
            })
            .await
    }

    pub async fn records_by_key_alias_in_with_budget(
        &self,
        key_alias_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_key_alias_in_with_budget(db, key_alias_in).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_in(
        &self,
        team_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_in(db, team_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id(db, team_id).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_in_by_created_at_desc_take(
        &self,
        team_id_in: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_in_by_created_at_desc_take(db, team_id_in, take)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc_take(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc_take(db, take).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_with_budget(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_with_budget(db, user_id).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_with_budget_take(
        &self,
        team_id: &str,
        take: Option<i64>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_with_budget_take(db, team_id, take).await
                    })
            })
            .await
    }

    pub async fn records_by_key_alias(
        &self,
        key_alias: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_key_alias(db, key_alias).await
                    })
            })
            .await
    }

    pub async fn delete_by_token(
        &self,
        token: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_token(db, token).await,
                )
            })
            .await
    }

    pub async fn record_rotation(
        &self,
        token: &str,
        rotation_count: Option<i32>,
        last_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
        key_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::record_rotation(
                            db,
                            token,
                            rotation_count,
                            last_rotation_at,
                            key_rotation_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_spend_by_token(
        &self,
        token: &str,
        spend: f64,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_spend_by_token(db, token, spend).await,
                )
            })
            .await
    }

    pub async fn update_blocked_and_metadata_by_token(
        &self,
        token: &str,
        blocked: Option<bool>,
        metadata: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_blocked_and_metadata_by_token(db, token, blocked, metadata)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_object_permission_id_by_token(
        &self,
        token: &str,
        object_permission_id: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_object_permission_id_by_token(
                            db,
                            token,
                            object_permission_id,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn app_resource_page(
        &self,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::app_resource_page(db, skip, take).await
                    })
            })
            .await
    }

    pub async fn assign_missing_key_id(
        &self,
        token: &str,
        key_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::assign_missing_key_id(db, token, key_id).await,
                )
            })
            .await
    }
    pub async fn key_default_tiers(
        &self,
        budget_ids: &[String],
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
                    async |db| queries::key_default_tiers(db, budget_ids).await,
                )
            })
            .await
    }
    pub async fn records_by_user_id_and_blocked(
        &self,
        user_id: &str,
        blocked: bool,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_blocked(db, user_id, blocked).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_and_team_id(
        &self,
        user_id: &str,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_team_id(db, user_id, team_id).await
                    })
            })
            .await
    }

    pub async fn delete_rows_by_token_in(
        &self,
        tokens: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_token_in(db, tokens).await,
                )
            })
            .await
    }

    pub async fn delete_rows_by_token(&self, token: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_token(db, token).await,
                )
            })
            .await
    }

    pub async fn unblocked_keys_by_user(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::unblocked_keys_by_user(db, user_id).await
                    })
            })
            .await
    }
    pub async fn lock_key_allowlists(
        &self,
        model_name: &str,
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
                    async |db| queries::lock_key_allowlists(db, model_name).await,
                )
            })
            .await
    }

    pub async fn revoke_agent_keys(&self, agent_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::revoke_agent_keys(db, agent_id).await,
                )
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        token: &str,
        cost: f64,
        active_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, token, cost, active_at).await,
                )
            })
            .await
    }
    pub async fn count_outside_project_team(
        &self,
        project_id: &str,
        team_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_outside_project_team(db, project_id, team_id).await
                    })
            })
            .await
    }

    pub async fn lock_organization_keys(
        &self,
        organization_id: &str,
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
                    async |db| queries::lock_organization_keys(db, organization_id).await,
                )
            })
            .await
    }

    pub async fn delete_for_organization(
        &self,
        organization_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_for_organization(db, organization_id).await,
                )
            })
            .await
    }
    pub async fn window_limits_page(
        &self,
        cursor: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::window_limits_page(db, cursor, take).await,
                )
            })
            .await
    }

    pub async fn current_window_limits(
        &self,
        row_id: &str,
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
                    async |db| queries::current_window_limits(db, row_id).await,
                )
            })
            .await
    }

    pub async fn compare_window_limits(
        &self,
        row_id: &str,
        expected_json: &str,
        updated_json: &str,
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
                        queries::compare_window_limits(db, row_id, expected_json, updated_json)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn rows_for_spend_reset(
        &self,
        budget_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::rows_for_spend_reset(db, budget_ids).await
                    })
            })
            .await
    }

    pub async fn reset_linked_spend(
        &self,
        budgets: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_linked_spend(db, budgets).await,
                )
            })
            .await
    }

    pub async fn lock_reset_rows(&self, budget_ids: &[String]) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_reset_rows(db, budget_ids).await,
                )
            })
            .await
    }

    pub async fn reset_spend_page(
        &self,
        rows: &serde_json::value::RawValue,
        guarded: bool,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        let (call, schema) = if guarded {
            (
                litellm_db::Call {
                    call_type: "execute_raw",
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
                self.database
                    .query(crate::Side::Writer, schema, async |db| {
                        queries::reset_spend_page(db, rows).await
                    })
            })
            .await
    }
    pub async fn creator_billing_details(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::creator_billing_details(db, token).await
                    })
            })
            .await
    }
    pub async fn current_digest_details(
        &self,
        digests: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::current_digest_details(db, digests).await,
                )
            })
            .await
    }

    pub async fn global_reset_keys(
        &self,
        after: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::global_reset_keys(db, after, take).await,
                )
            })
            .await
    }

    pub async fn lock_keys_for_global_reset(&self) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_keys_for_global_reset(db).await,
                )
            })
            .await
    }

    pub async fn reset_all_key_spend(&self) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_all_key_spend(db).await,
                )
            })
            .await
    }
    pub async fn collection_entities(
        &self,
        entities: &serde_json::value::RawValue,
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
                    async |db| queries::collection_entities(db, entities).await,
                )
            })
            .await
    }

    pub async fn collection_rules(
        &self,
        settings: &serde_json::value::RawValue,
        take: i64,
        skip: i64,
        kind: Option<&str>,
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
                    async |db| queries::collection_rules(db, settings, take, skip, kind).await,
                )
            })
            .await
    }

    pub async fn owner_collection_keys(
        &self,
        owner: &str,
        dashboard_team: &str,
        take: i64,
        skip: i64,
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
                        queries::owner_collection_keys(db, owner, dashboard_team, take, skip).await
                    },
                )
            })
            .await
    }

    pub async fn model_key_state(
        &self,
        token: &str,
        key_alias: &str,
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
                    async |db| queries::model_key_state(db, token, key_alias).await,
                )
            })
            .await
    }

    pub async fn lock_model_key(
        &self,
        identity: &str,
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
                    async |db| queries::lock_model_key(db, identity).await,
                )
            })
            .await
    }

    pub async fn insert_with_budget(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_with_budget(db, values).await,
                )
            })
            .await
    }
    pub async fn lock_tokens_for_delete(
        &self,
        tokens: &[String],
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
                    async |db| queries::lock_tokens_for_delete(db, tokens).await,
                )
            })
            .await
    }

    pub async fn remove_owned_keys(
        &self,
        tokens: &[String],
        owner: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_owned_keys(db, tokens, owner).await,
                )
            })
            .await
    }

    pub async fn lock_team_keys_for_delete(
        &self,
        teams: &[String],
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
                    async |db| queries::lock_team_keys_for_delete(db, teams).await,
                )
            })
            .await
    }

    pub async fn remove_team_keys(&self, teams: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_team_keys(db, teams).await,
                )
            })
            .await
    }

    pub async fn expiring_budget_keys(
        &self,
        expires: chrono::DateTime<chrono::Utc>,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::expiring_budget_keys(db, expires, reset_at, take).await
                    })
            })
            .await
    }

    pub async fn keys_by_spend(
        &self,
        tokens: Option<&[String]>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::keys_by_spend(db, tokens).await
                    })
            })
            .await
    }

    pub async fn first_matching_record(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_matching_record(db, criteria).await
                    })
            })
            .await
    }

    pub async fn first_record_by_token(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_token(db, token).await
                    })
            })
            .await
    }

    pub async fn insert_key_if_new(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_key_if_new(db, values).await,
                )
            })
            .await
    }

    pub async fn change_with_permission(
        &self,
        token: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_with_permission(db, token, changes).await,
                )
            })
            .await
    }

    pub async fn change_key(
        &self,
        token: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_key(db, token, changes).await,
                )
            })
            .await
    }
    pub async fn keys_due_for_alert(
        &self,
        now: chrono::DateTime<chrono::Utc>,
        ceiling: chrono::DateTime<chrono::Utc>,
        default_cutoff: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::keys_due_for_alert(db, now, ceiling, default_cutoff).await,
                )
            })
            .await
    }

    pub async fn keys_due_for_rotation(
        &self,
        through: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::keys_due_for_rotation(db, through).await
                    })
            })
            .await
    }

    pub async fn replace_key_groups(
        &self,
        token: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::replace_key_groups(db, token, changes).await,
                )
            })
            .await
    }

    pub async fn keys_in_group(
        &self,
        group_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::keys_in_group(db, group_id).await
                    })
            })
            .await
    }
    pub async fn matching_aliases(
        &self,
        exact: &[String],
        prefixes: &[String],
        max_rows: i32,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_aliases(db, exact, prefixes, max_rows).await
                    })
            })
            .await
    }
    pub async fn legacy_access_counts(
        &self,
        management_route: &str,
        info_route: &str,
        all_team_models: &str,
        ui_team: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::legacy_access_counts(
                            db,
                            management_route,
                            info_route,
                            all_team_models,
                            ui_team,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn model_alias_warnings(
        &self,
        aliases: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::model_alias_warnings(db, aliases, take).await
                    })
            })
            .await
    }
    pub async fn callback_metadata(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::callback_metadata(db).await
                    })
            })
            .await
    }
    pub async fn key_counts_by_user_id(
        &self,
        user_ids: &[String],
        excluded_team: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::key_counts_by_user_id(db, user_ids, excluded_team).await
                    })
            })
            .await
    }

    pub async fn key_counts_by_team_id(
        &self,
        team_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::key_counts_by_team_id(db, team_ids).await
                    })
            })
            .await
    }
    pub async fn team_user_keys(
        &self,
        team_id: &str,
        user_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::team_user_keys(db, team_id, user_ids).await
                    })
            })
            .await
    }

    pub async fn delete_team_user_keys(
        &self,
        team_id: &str,
        user_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_team_user_keys(db, team_id, user_ids).await,
                )
            })
            .await
    }

    pub async fn remove_keys_for_users(
        &self,
        user_ids: &[String],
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
                    async |db| queries::remove_keys_for_users(db, user_ids).await,
                )
            })
            .await
    }

    pub async fn remove_keys_for_team_users(
        &self,
        team_id: &str,
        user_ids: &[String],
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
                    async |db| queries::remove_keys_for_team_users(db, team_id, user_ids).await,
                )
            })
            .await
    }
    pub async fn lock_key_window_settings(
        &self,
        row_id: &str,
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
                    async |db| queries::lock_key_window_settings(db, row_id).await,
                )
            })
            .await
    }

    pub async fn release_inactive_alias(
        &self,
        key_alias: &str,
        team_id: &str,
        user_id: &str,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::release_inactive_alias(db, key_alias, team_id, user_id, now).await
                    },
                )
            })
            .await
    }

    pub async fn lock_unassigned_key(
        &self,
        token: &str,
        team_id: Option<&str>,
        models: &[String],
        max_budget: Option<f64>,
        permission_id: Option<&str>,
    ) -> Result<bool, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::lock_unassigned_key(
                            db,
                            token,
                            team_id,
                            models,
                            max_budget,
                            permission_id,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn rotate_key(
        &self,
        token: &str,
        changes: &serde_json::value::RawValue,
        new_token: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::rotate_key(db, token, changes, new_token).await,
                )
            })
            .await
    }

    pub async fn active_team_user_keys(
        &self,
        team_id: &str,
        now: chrono::DateTime<chrono::Utc>,
        user_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::active_team_user_keys(db, team_id, now, user_ids).await
                    })
            })
            .await
    }

    pub async fn active_team_keys(
        &self,
        team_id: &str,
        now: chrono::DateTime<chrono::Utc>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::active_team_keys(db, team_id, now, take).await
                    })
            })
            .await
    }

    pub async fn change_fleet_limits(
        &self,
        token: &str,
        changes: &serde_json::value::RawValue,
        key_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_fleet_limits(db, token, changes, key_id).await,
                )
            })
            .await
    }
    pub async fn fleet_key_matches(
        &self,
        key_alias: Option<&str>,
        key_id: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::fleet_key_matches(db, key_alias, key_id).await
                    })
            })
            .await
    }

    pub async fn fleet_key_page(
        &self,
        after: Option<&str>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::fleet_key_page(db, after, take).await
                    })
            })
            .await
    }

    pub async fn count_visible_aliases(
        &self,
        input: CountVisibleAliasesParams<'_>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::count_visible_aliases(db, input).await,
                )
            })
            .await
    }

    pub async fn visible_aliases(
        &self,
        input: VisibleAliasesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<String>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::visible_aliases(db, input).await,
                )
            })
            .await
    }

    pub async fn listed_keys(
        &self,
        filters: &serde_json::value::RawValue,
        ordering: &str,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::listed_keys(db, filters, ordering, take, skip).await
                    })
            })
            .await
    }

    pub async fn count_listed_keys(
        &self,
        filters: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_VerificationToken"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_listed_keys(db, filters).await
                    })
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct CountVisibleAliasesParams<'a> {
    pub session_team: &'a str,
    pub admin: bool,
    pub user_id: Option<&'a str>,
    pub teams: &'a [String],
    pub search: Option<&'a str>,
    pub team_id: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub struct VisibleAliasesParams<'a> {
    pub session_team: &'a str,
    pub admin: bool,
    pub user_id: Option<&'a str>,
    pub teams: &'a [String],
    pub search: Option<&'a str>,
    pub team_id: Option<&'a str>,
    pub take: i64,
    pub skip: i64,
}
