//! The service repository: what admins let agent sessions reach, by their unique name.

use litellm_db::Call;

use super::queries::{self, PersonServices, Service, ServiceDefinition};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const CREATE_SERVICE: Call = Call {
    call_type: "create_service",
    table: Some("LiteLLM_ServiceTable"),
    operation: Some("insert"),
};

const UPDATE_SERVICE: Call = Call {
    call_type: "update_service",
    table: Some("LiteLLM_ServiceTable"),
    operation: Some("update"),
};

const DELETE_SERVICE: Call = Call {
    call_type: "delete_service",
    table: Some("LiteLLM_ServiceTable"),
    operation: Some("delete"),
};

const FIND_SERVICES: Call = Call {
    call_type: "find_services",
    table: Some("LiteLLM_ServiceTable"),
    operation: Some("find_many"),
};

const FIND_PERSON_SERVICES: Call = Call {
    call_type: "find_person_services",
    table: Some("LiteLLM_TeamTable"),
    operation: Some("find_many"),
};

/// Reads and writes `LiteLLM_ServiceTable`. A session's own call reads its services with its standing instead.
pub struct ServiceRepository {
    database: Database,
}

impl ServiceRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// `false` when the name is taken.
    pub async fn insert(
        &self,
        service_id: &str,
        service: &ServiceDefinition<'_>,
        created_by: Option<&str>,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(CREATE_SERVICE, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::insert_service(db, service_id, service, created_by).await
                    })
            })
            .await
    }

    /// Replaces the service with this name and keeps its id. `false` when there is none.
    pub async fn update(
        &self,
        service: &ServiceDefinition<'_>,
        updated_by: Option<&str>,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(UPDATE_SERVICE, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::update_service(db, service, updated_by).await
                    })
            })
            .await
    }

    /// `false` when there was no service with this name.
    pub async fn delete(&self, name: &str) -> Result<bool, litellm_db::Error> {
        self.database
            .run(DELETE_SERVICE, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::delete_service(db, name).await
                    })
            })
            .await
    }

    /// The services with these names, or every one, in name order.
    pub async fn find(&self, names: Option<&[String]>) -> Result<Vec<Service>, litellm_db::Error> {
        self.database
            .run(FIND_SERVICES, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_services(db, names).await
                    })
            })
            .await
    }

    /// What the teams this person is in are given.
    pub async fn find_for_person(
        &self,
        user_id: &str,
    ) -> Result<PersonServices, litellm_db::Error> {
        self.database
            .run(FIND_PERSON_SERVICES, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_person_services(db, user_id).await
                    })
            })
            .await
    }
}
