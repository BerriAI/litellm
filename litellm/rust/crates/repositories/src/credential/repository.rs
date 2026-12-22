//! The credential repository: the named credentials stored in `LiteLLM_CredentialsTable`.

use litellm_db::Call;
use serde_json::value::RawValue;

use super::queries::{self, Credential};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_CREDENTIALS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_CredentialsTable"),
    operation: Some("find_many"),
};

const FIND_CREDENTIAL: Call = Call {
    call_type: "find_unique",
    table: Some("LiteLLM_CredentialsTable"),
    operation: Some("find_unique"),
};

const CREATE_CREDENTIAL: Call = Call {
    call_type: "create",
    table: Some("LiteLLM_CredentialsTable"),
    operation: Some("insert"),
};

const UPDATE_CREDENTIAL: Call = Call {
    call_type: "update",
    table: Some("LiteLLM_CredentialsTable"),
    operation: Some("update"),
};

const DELETE_CREDENTIAL: Call = Call {
    call_type: "delete",
    table: Some("LiteLLM_CredentialsTable"),
    operation: Some("delete"),
};

/// What a write stores for a credential. The host encrypts `credential_values` first, but the type still has no
/// `Debug`.
#[derive(Clone)]
pub struct StoredCredential {
    pub credential_name: String,
    pub display_name: Option<String>,
    pub credential_values: Box<RawValue>,
    pub credential_info: Box<RawValue>,
    pub written_by: String,
}

/// Reads and writes `LiteLLM_CredentialsTable`.
pub struct CredentialRepository {
    database: Database,
}

impl CredentialRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Every stored credential, in no particular order, read from the writer unless it is down, like Python's
    /// `get_credentials`.
    pub async fn find_all(&self) -> Result<Vec<Credential>, litellm_db::Error> {
        self.database
            .run(FIND_CREDENTIALS, || async {
                let mut session = self.database.writer_preferred_session().await?;
                session
                    .query(DefaultSchema::Public, async |db| {
                        queries::find_credentials(db).await
                    })
                    .await
            })
            .await
    }

    /// The credential named `credential_name`, or `None` when no row has that name. `prefer_writer` reads the
    /// writer unless it is down, for a caller about to merge a change into the row.
    pub async fn find_by_name(
        &self,
        credential_name: &str,
        prefer_writer: bool,
    ) -> Result<Option<Credential>, litellm_db::Error> {
        self.database
            .run(FIND_CREDENTIAL, || async {
                let mut session = if prefer_writer {
                    self.database.writer_preferred_session().await?
                } else {
                    self.database.open_session(Side::Read).await?
                };
                session
                    .query(DefaultSchema::Public, async |db| {
                        queries::find_credential(db, credential_name).await
                    })
                    .await
            })
            .await
    }

    /// Stores `credential`, or nothing when its name is taken. Whether this call stored it.
    pub async fn insert(&self, credential: &StoredCredential) -> Result<bool, litellm_db::Error> {
        self.database
            .run(CREATE_CREDENTIAL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::insert_credential(db, credential).await
                    })
            })
            .await
    }

    /// Replaces what the credential of that name holds. Whether there was one.
    pub async fn update(&self, credential: &StoredCredential) -> Result<bool, litellm_db::Error> {
        self.database
            .run(UPDATE_CREDENTIAL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::update_credential(db, credential).await
                    })
            })
            .await
    }

    /// Deletes the credential named `credential_name`. Whether there was one.
    pub async fn delete(&self, credential_name: &str) -> Result<bool, litellm_db::Error> {
        self.database
            .run(DELETE_CREDENTIAL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::delete_credential(db, credential_name).await
                    })
            })
            .await
    }
}
