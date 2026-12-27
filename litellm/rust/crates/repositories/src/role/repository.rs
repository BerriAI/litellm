use super::queries;
use crate::Database;

pub struct RoleRepository {
    database: Database,
}

impl RoleRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn role_by_id(
        &self,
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
                    async |db| queries::role_by_id(db, role_id).await,
                )
            })
            .await
    }

    pub async fn create_role(
        &self,
        role_id: &str,
        name: &str,
        description: &str,
        permissions: &[String],
        created_by: &str,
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
                        queries::create_role(
                            db,
                            role_id,
                            name,
                            description,
                            permissions,
                            created_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_role_if_unassigned(
        &self,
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
                    async |db| queries::delete_role_if_unassigned(db, role_id).await,
                )
            })
            .await
    }

    pub async fn held_roles(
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
                    async |db| queries::held_roles(db, user_ids).await,
                )
            })
            .await
    }

    pub async fn roles_by_name(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::roles_by_name(db).await,
                )
            })
            .await
    }

    pub async fn update_role(
        &self,
        role_id: &str,
        version: i32,
        name: &str,
        description: &str,
        permissions: &[String],
        updated_by: &str,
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
                        queries::update_role(
                            db,
                            role_id,
                            version,
                            name,
                            description,
                            permissions,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn user_role(&self, user_id: &str) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::user_role(db, user_id).await,
                )
            })
            .await
    }

    pub async fn lock_role_change(
        &self,
        kind: &str,
        key: &str,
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
                    async |db| queries::lock_role_change(db, kind, key).await,
                )
            })
            .await
    }
}
