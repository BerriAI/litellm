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
}
