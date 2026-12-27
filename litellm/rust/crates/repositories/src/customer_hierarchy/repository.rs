use litellm_db::{Call, Error};

use super::queries::{self, CustomerMemberRow, CustomerOrgRow, CustomerPolicy};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const MEMBER: Call = Call {
    call_type: "find_unique",
    table: Some("LiteLLM_CustomerMemberTable"),
    operation: Some("find_unique"),
};
const ORGANIZATIONS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_CustomerOrganizationTable"),
    operation: Some("find_many"),
};

/// Reads customer hierarchy rows and their budget relations.
pub struct CustomerHierarchyRepository {
    database: Database,
}

impl CustomerHierarchyRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn member(&self, id: &str) -> Result<Option<CustomerMemberRow>, Error> {
        self.database
            .run(MEMBER, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::member(db, id).await
                    })
            })
            .await
    }

    pub async fn organizations(&self, alias: &str) -> Result<Vec<CustomerOrgRow>, Error> {
        self.database
            .run(ORGANIZATIONS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::organizations(db, alias).await
                    })
            })
            .await
    }

    pub async fn team_policy(&self, entity_id: &str) -> Result<Option<CustomerPolicy>, Error> {
        const POLICY: Call = Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerTeamTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(POLICY, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::team_policy(db, entity_id).await
                    })
            })
            .await
    }

    pub async fn organization_policy(
        &self,
        entity_id: &str,
    ) -> Result<Option<CustomerPolicy>, Error> {
        const POLICY: Call = Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerOrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(POLICY, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::organization_policy(db, entity_id).await
                    })
            })
            .await
    }
}
