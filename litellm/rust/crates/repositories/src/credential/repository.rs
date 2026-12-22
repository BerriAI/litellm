//! The credential repository: the named credentials stored in `LiteLLM_CredentialsTable`.

use litellm_db::Call;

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

/// Reads `LiteLLM_CredentialsTable`.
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
}
