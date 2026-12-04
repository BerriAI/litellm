//! Credential change notices between gateway instances (design §8.10.9): when the credential or the
//! variables of one (user, server) pair change, every instance drops what it caches for the pair.
//! One classic publish/subscribe channel carries `<user ulid>:<server ulid>`; nothing secret
//! travels on it.

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::ids::{McpServerId, UserId};
use litellm_ports::mcp::{CredentialInvalidation, CredentialInvalidationError};
use ulid::Ulid;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;

pub struct RedisCredentialInvalidation {
    client: RedisClient,
    keys: KeySpace,
}

impl RedisCredentialInvalidation {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisCredentialInvalidation {
        RedisCredentialInvalidation { client, keys }
    }

    fn channel(&self) -> String {
        self.keys.scoped("mcp", "credinv", "all", &[])
    }

    /// The pairs announced from now on, including this instance's own. A notice that does not
    /// parse is skipped. The stream ends when the subscription connection is lost.
    pub async fn subscribe(&self) -> Result<BoxStream<'static, (UserId, McpServerId)>, RedisError> {
        let messages = self.client.subscribe(&self.channel()).await?;
        Ok(messages
            .filter_map(|payload| async move { parse(&payload) })
            .boxed())
    }
}

fn parse(payload: &[u8]) -> Option<(UserId, McpServerId)> {
    let text = std::str::from_utf8(payload).ok()?;
    let (user, server) = text.split_once(':')?;
    Some((
        UserId::new(Ulid::from_string(user).ok()?),
        McpServerId::new(Ulid::from_string(server).ok()?),
    ))
}

impl CredentialInvalidation for RedisCredentialInvalidation {
    async fn invalidate(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<(), CredentialInvalidationError> {
        let notice = format!("{}:{}", user.ulid(), server.ulid());
        self.client
            .publish(&self.channel(), notice.as_bytes())
            .await
            .map_err(|error| {
                tracing::warn!(%error, "credential invalidation notice could not be published");
                CredentialInvalidationError::Unavailable
            })
    }
}
