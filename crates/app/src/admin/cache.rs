//! Cache administration (design §8.23.26 `cache/*`; plan P10 Task 23): reachability, a fixed
//! subset of the statistics, removal of one entry and retirement of one namespace. Reads are for
//! platform roles that read the cache resource; removal and retirement are platform-administrator
//! writes, audited, and a retirement is idempotent under the caller's key.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource, Target};
use litellm_domain::ids::{EventId, TeamId};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::cache::{CacheError, CacheKey};
use litellm_ports::cache_admin::{CacheAdmin, CacheInfo, CacheNamespace};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger, RequiredPolicy};
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};

use super::failure::{AdminFailure, FieldError};
use super::idempotent::{principal_id, request_digest, resolve};
use super::scope::permit;
use super::tenancy::audit_entry;

/// What a flush answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlushReply {
    pub namespace: TeamId,
    pub removed: u64,
}

impl FlushReply {
    fn json(&self) -> Value {
        json!({"namespace": self.namespace, "removed": self.removed})
    }
}

pub trait CacheFlows: Send + Sync + 'static {
    fn ping(&self, actor: &Actor) -> impl Future<Output = Result<u64, AdminFailure>> + Send;

    fn info(&self, actor: &Actor) -> impl Future<Output = Result<CacheInfo, AdminFailure>> + Send;

    fn delete_key(
        &self,
        actor: &Actor,
        key: CacheKey,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;

    fn flush(
        &self,
        actor: &Actor,
        namespace: TeamId,
        idem_key: Option<&str>,
    ) -> impl Future<Output = Result<(FlushReply, bool), AdminFailure>> + Send;
}

pub struct CacheAdminService<C, I, A, G> {
    cache: C,
    idempotency: I,
    audit: A,
    ids: G,
}

impl<C, I, A, G> CacheAdminService<C, I, A, G> {
    pub fn new(cache: C, idempotency: I, audit: A, ids: G) -> Self {
        CacheAdminService {
            cache,
            idempotency,
            audit,
            ids,
        }
    }
}

fn backend(error: CacheError) -> AdminFailure {
    tracing::error!(%error, "the cache backend refused an administration call");
    AdminFailure::Persistence
}

impl<C, I, A, G> CacheAdminService<C, I, A, G>
where
    C: CacheAdmin,
    I: IdempotencyLedger,
    A: AuditSink,
    G: IdGen,
{
    async fn audit(
        &self,
        actor: &Actor,
        action: &'static str,
        target_id: String,
        details: Value,
    ) -> Result<(), AdminFailure> {
        let who = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.audit
            .record(AuditEntry {
                id: who.id,
                actor_kind: who.actor_kind,
                actor_id: who.actor_id,
                action,
                target_kind: "cache",
                target_id,
                org: None,
                details,
            })
            .await
            .map_err(|error| {
                tracing::error!(%error, "a cache administration audit row was not written");
                AdminFailure::Persistence
            })
    }

    pub async fn ping(&self, actor: &Actor) -> Result<u64, AdminFailure> {
        permit(
            actor,
            &Action::Read(AdminResource::Cache),
            &Target::default(),
        )?;
        let latency = self.cache.ping().await.map_err(backend)?;
        Ok(u64::try_from(latency.as_micros()).unwrap_or(u64::MAX))
    }

    pub async fn info(&self, actor: &Actor) -> Result<CacheInfo, AdminFailure> {
        permit(
            actor,
            &Action::Read(AdminResource::Cache),
            &Target::default(),
        )?;
        self.cache.info().await.map_err(backend)
    }

    pub async fn delete_key(&self, actor: &Actor, key: CacheKey) -> Result<(), AdminFailure> {
        permit(
            actor,
            &Action::Write(AdminResource::Cache),
            &Target::default(),
        )?;
        self.cache.delete_key(&key).await.map_err(backend)?;
        self.audit(
            actor,
            "cache.key_deleted",
            format!("{}:{}", key.team, key.digest_hex()),
            json!({"team": key.team}),
        )
        .await
    }

    /// Retires the namespace of `namespace` (a team). The reply's flag says whether it is a replay
    /// of an earlier request with the same key.
    pub async fn flush(
        &self,
        actor: &Actor,
        namespace: TeamId,
        idem_key: Option<&str>,
    ) -> Result<(FlushReply, bool), AdminFailure> {
        permit(
            actor,
            &Action::Write(AdminResource::Cache),
            &Target::default(),
        )?;
        let key = resolve(RequiredPolicy::Required, idem_key)?
            .ok_or(AdminFailure::IdempotencyKeyRequired)?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key,
            request_sha256: request_digest("cache-flush", None, &json!({"namespace": namespace})),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a cache flush failed");
                return Err(AdminFailure::Persistence);
            }
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress);
            }
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => {
                let removed = body
                    .get("removed")
                    .and_then(Value::as_u64)
                    .ok_or(AdminFailure::Persistence)?;
                return Ok((FlushReply { namespace, removed }, true));
            }
            Ok(IdemOutcome::Replay { body: None, .. }) => return Err(AdminFailure::Persistence),
            Ok(IdemOutcome::Fresh) => {}
        }
        let removed = match self
            .cache
            .retire_namespace(&CacheNamespace(namespace))
            .await
        {
            Ok(removed) => removed,
            Err(error) => {
                if let Err(release) = self.idempotency.abandon(&record).await {
                    tracing::error!(%release, "an idempotency record could not be released");
                }
                return Err(backend(error));
            }
        };
        let reply = FlushReply { namespace, removed };
        self.audit(
            actor,
            "cache.namespace_flushed",
            namespace.to_string(),
            json!({"removed": removed}),
        )
        .await?;
        self.idempotency
            .complete(&record, 200, &reply.json())
            .await
            .map_err(|error| {
                tracing::error!(%error, "the idempotency record of a cache flush was not completed");
                AdminFailure::Persistence
            })?;
        Ok((reply, false))
    }
}

/// `<team id>:<64 hex digits>`, the name the console and the legacy delete use for one entry.
pub fn parse_cache_key(text: &str) -> Result<CacheKey, AdminFailure> {
    let invalid = |reason: &str| AdminFailure::Validation {
        fields: vec![FieldError {
            path: "cache_key".to_owned(),
            reason: reason.to_owned(),
        }],
    };
    let (team, digest) = text
        .split_once(':')
        .ok_or_else(|| invalid("must be `<team id>:<digest>`"))?;
    let team: TeamId = team
        .parse()
        .map_err(|_| invalid("the team id is not valid"))?;
    let bytes = hex::decode(digest).map_err(|_| invalid("the digest is not hexadecimal"))?;
    let digest = <[u8; 32]>::try_from(bytes.as_slice())
        .map_err(|_| invalid("the digest must be 32 bytes"))?;
    Ok(CacheKey { team, digest })
}

impl<C, I, A, G> CacheFlows for CacheAdminService<C, I, A, G>
where
    C: CacheAdmin + 'static,
    I: IdempotencyLedger + 'static,
    A: AuditSink + 'static,
    G: IdGen + 'static,
{
    async fn ping(&self, actor: &Actor) -> Result<u64, AdminFailure> {
        CacheAdminService::ping(self, actor).await
    }

    async fn info(&self, actor: &Actor) -> Result<CacheInfo, AdminFailure> {
        CacheAdminService::info(self, actor).await
    }

    async fn delete_key(&self, actor: &Actor, key: CacheKey) -> Result<(), AdminFailure> {
        CacheAdminService::delete_key(self, actor, key).await
    }

    async fn flush(
        &self,
        actor: &Actor,
        namespace: TeamId,
        idem_key: Option<&str>,
    ) -> Result<(FlushReply, bool), AdminFailure> {
        CacheAdminService::flush(self, actor, namespace, idem_key).await
    }
}
