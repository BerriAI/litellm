use super::queries;
use crate::Database;

pub struct RoleAssignmentRepository {
    database: Database,
}

impl RoleAssignmentRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn role_assignments(
        &self,
        user_id: &str,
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
                    async |db| queries::role_assignments(db, user_id).await,
                )
            })
            .await
    }

    pub async fn unassign_role(
        &self,
        user_id: &str,
        role_id: &str,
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
                    async |db| queries::unassign_role(db, user_id, role_id).await,
                )
            })
            .await
    }

    pub async fn give_role(
        &self,
        user_id: &str,
        role_id: &str,
        assigned_by: &str,
        built_in_admins: &[String],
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
                        queries::give_role(db, user_id, role_id, assigned_by, built_in_admins).await
                    },
                )
            })
            .await
    }

    pub async fn assignments_installed(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::assignments_installed(db).await,
                )
            })
            .await
    }

    pub async fn user_has_assignments(
        &self,
        user_id: &str,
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
                    async |db| queries::user_has_assignments(db, user_id).await,
                )
            })
            .await
    }
}
