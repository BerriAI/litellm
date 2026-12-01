//! The cached access token of a user's personal provider connection (plan P10 Task 14): the key
//! space a consumer of personal connections stores it in, and the removal that comes before a
//! connection row is deleted.

use litellm_domain::ids::{CredentialId, UserId};
use litellm_ports::provider_connections::{ConnectionRepoError, PersonalTokenCache};

use crate::client::RedisClient;
use crate::keys::KeySpace;

pub struct RedisPersonalTokens {
    client: RedisClient,
    keys: KeySpace,
}

impl RedisPersonalTokens {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisPersonalTokens {
        RedisPersonalTokens { client, keys }
    }

    /// `{prefix}usertok:{user:<id>}:<credential id>`.
    pub fn key(&self, user: UserId, credential: CredentialId) -> String {
        self.keys.scoped(
            "usertok",
            "user",
            &user.to_string(),
            &[&credential.to_string()],
        )
    }
}

impl PersonalTokenCache for RedisPersonalTokens {
    fn invalidate(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> futures_util::future::BoxFuture<'_, Result<(), ConnectionRepoError>> {
        Box::pin(async move {
            self.client
                .del(&self.key(user, credential))
                .await
                .map(drop)
                .map_err(|error| ConnectionRepoError::Db(error.to_string()))
        })
    }
}
