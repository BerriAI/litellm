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

    pub async fn delete_by_user_id_and_organization_id(
        &self,
        user_id: &str,
        organization_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_by_user_id_and_organization_id(db, user_id, organization_id)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn update_user_role_by_user_id_and_organization_id(
        &self,
        user_id: &str,
        organization_id: &str,
        user_role: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_user_role_by_user_id_and_organization_id(
                            db,
                            user_id,
                            organization_id,
                            user_role,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_budget_id_by_user_id_and_organization_id(
        &self,
        user_id: &str,
        organization_id: &str,
        budget_id: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_budget_id_by_user_id_and_organization_id(
                            db,
                            user_id,
                            organization_id,
                            budget_id,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn record_by_user_id_and_organization_id(
        &self,
        user_id: &str,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_and_organization_id(db, user_id, organization_id)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id_and_user_id_in(
        &self,
        organization_id: &str,
        user_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id_and_user_id_in(
                            db,
                            organization_id,
                            user_id_in,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn record_by_user_id_and_organization_id_with_budget(
        &self,
        user_id: &str,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_and_organization_id_with_budget(
                            db,
                            user_id,
                            organization_id,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        organization_id: &str,
        user_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_OrganizationMembership"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, organization_id, user_id, cost).await,
                )
            })
            .await
    }
}
