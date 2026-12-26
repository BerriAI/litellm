//! The service connection repository: the keys people gave LiteLLM for services they use through agent sessions.

use litellm_db::Call;

use super::queries::{self, ServiceConnection};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const CONNECT: Call = Call {
    call_type: "upsert_service_connection",
    table: Some("LiteLLM_UserProviderCredentials"),
    operation: Some("upsert"),
};

const DISCONNECT: Call = Call {
    call_type: "delete_service_connections",
    table: Some("LiteLLM_UserProviderCredentials"),
    operation: Some("delete_many"),
};

const FIND_CONNECTIONS: Call = Call {
    call_type: "find_service_connections",
    table: Some("LiteLLM_UserProviderCredentials"),
    operation: Some("find_many"),
};

/// Reads and writes the `agent_service` rows of `LiteLLM_UserProviderCredentials` and leaves every other row alone.
/// Values arrive and leave encrypted.
pub struct ServiceConnectionRepository {
    database: Database,
}

impl ServiceConnectionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Stores this person's key for a service in place of the one they had.
    pub async fn upsert(
        &self,
        id: &str,
        user_id: &str,
        credential_name: &str,
        credential_b64: &str,
    ) -> Result<(), litellm_db::Error> {
        self.database
            .run(CONNECT, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::upsert_service_connection(
                            db,
                            id,
                            user_id,
                            credential_name,
                            credential_b64,
                        )
                        .await
                    })
            })
            .await
    }

    /// Removes one person's key for a service, or everyone's when `user_id` is `None`.
    pub async fn delete(
        &self,
        credential_name: &str,
        user_id: Option<&str>,
    ) -> Result<(), litellm_db::Error> {
        self.database
            .run(DISCONNECT, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::delete_service_connections(db, credential_name, user_id).await
                    })
            })
            .await
    }

    /// Read from the writer, so a connection works and a disconnect holds on the very next call.
    pub async fn find(
        &self,
        user_id: &str,
        credential_names: &[String],
    ) -> Result<Vec<ServiceConnection>, litellm_db::Error> {
        self.database
            .run(FIND_CONNECTIONS, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_service_connections(db, user_id, credential_names).await
                    })
            })
            .await
    }
}
