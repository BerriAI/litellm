use super::queries;
use crate::Database;

pub struct InvitationLinkRepository {
    database: Database,
}

impl InvitationLinkRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_user_id_by_created_at_desc(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_by_created_at_desc(db, user_id).await
                    })
            })
            .await
    }

    pub async fn record_by_id(
        &self,
        id_value: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }

    pub async fn delete_by_id(
        &self,
        id_value: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_id(db, id_value).await,
                )
            })
            .await
    }
    pub async fn first_record_by_user_id_by_created_at_desc(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_user_id_by_created_at_desc(db, user_id).await
                    })
            })
            .await
    }

    pub async fn insert_invitation(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_invitation(db, values).await,
                )
            })
            .await
    }
    pub async fn release_onboarding_claim(
        &self,
        invite: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::release_onboarding_claim(db, invite, updated_at, updated_by).await
                    },
                )
            })
            .await
    }

    pub async fn claim_onboarding_link(
        &self,
        invite: &str,
        expires: chrono::DateTime<chrono::Utc>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::claim_onboarding_link(db, invite, expires, updated_at, updated_by)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn complete_onboarding(
        &self,
        invite: &str,
        accepted_at: chrono::DateTime<chrono::Utc>,
        updated_by: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::complete_onboarding(db, invite, accepted_at, updated_by).await
                    },
                )
            })
            .await
    }

    pub async fn set_invitation_acceptance(
        &self,
        invite: &str,
        accepted: bool,
        accepted_at: chrono::DateTime<chrono::Utc>,
        updated_by: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::set_invitation_acceptance(
                            db,
                            invite,
                            accepted,
                            accepted_at,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn remove_user_invitations(
        &self,
        user_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_InvitationLink"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_user_invitations(db, user_ids).await,
                )
            })
            .await
    }
}
