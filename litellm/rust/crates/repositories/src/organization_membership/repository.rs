use super::queries;
use crate::Database;

pub struct OrganizationMembershipRepository {
    database: Database,
}

impl OrganizationMembershipRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationMembership"),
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

    pub async fn records_by_user_id_in(
        &self,
        user_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_in(db, user_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_and_user_role(
        &self,
        user_id: &str,
        user_role: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_user_role(db, user_id, user_role).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_and_organization_id_and_user_role(
        &self,
        user_id: &str,
        organization_id: &str,
        user_role: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_organization_id_and_user_role(
                            db,
                            user_id,
                            organization_id,
                            user_role,
                        )
                        .await
                    })
            })
            .await
    }
}
