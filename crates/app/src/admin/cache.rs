//! Cache administration (design §8.23.26 `cache/*`; plan P10 Task 23): reachability, a fixed
//! subset of the statistics, removal of one entry and retirement of one namespace. Reads are for
//! platform roles that read the cache resource; removal and retirement are platform-administrator
//! writes, audited, and a retirement is idempotent under the caller's key.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::authz::{Action, AdminResource, Target};
use litellm_domain::ids::{EventId, TeamId};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::cache::{CacheError, CacheKey};
use litellm_ports::cache_admin::{CacheAdmin, CacheInfo, CacheNamespace, KeyDelete, TeamFlush};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger, RequiredPolicy};
use litellm_ports::semantic_cache::{SemanticError, SemanticStore};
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

/// `CacheAdmin` over a base store (the Redis L2) and the layers behind it that hold a team's
/// entries elsewhere: an object store L2 and the semantic vectors. Retiring a namespace clears
/// every layer, so a flushed team never keeps serving an old answer from one it forgot. Every
/// layer is tried even when an earlier one failed; the first failure is the result, and the flush
/// is repeated as a whole.
pub struct LayeredCacheAdmin<A> {
    base: A,
    layers: Vec<Arc<dyn TeamFlush>>,
    l2: Option<Arc<dyn KeyDelete>>,
}

impl<A> LayeredCacheAdmin<A> {
    pub fn new(base: A, layers: Vec<Arc<dyn TeamFlush>>) -> LayeredCacheAdmin<A> {
        LayeredCacheAdmin {
            base,
            layers,
            l2: None,
        }
    }

    /// Routes `delete_key` to the L2 the gateway is configured with as well as to the base.
    pub fn with_key_delete(mut self, l2: Arc<dyn KeyDelete>) -> LayeredCacheAdmin<A> {
        self.l2 = Some(l2);
        self
    }
}

impl<A: CacheAdmin> CacheAdmin for LayeredCacheAdmin<A> {
    async fn ping(&self) -> Result<Duration, CacheError> {
        self.base.ping().await
    }

    async fn info(&self) -> Result<CacheInfo, CacheError> {
        self.base.info().await
    }

    async fn delete_key(&self, k: &CacheKey) -> Result<(), CacheError> {
        let base = self.base.delete_key(k).await;
        let l2 = match &self.l2 {
            Some(l2) => l2.delete_key(k).await,
            None => Ok(()),
        };
        base.and(l2)
    }

    async fn retire_namespace(&self, ns: &CacheNamespace) -> Result<u64, CacheError> {
        let mut removed = 0_u64;
        let mut failure = None;
        let base = self.base.retire_namespace(ns).await;
        for result in std::iter::once(base).chain(
            futures_util::future::join_all(self.layers.iter().map(|layer| layer.flush_team(ns.0)))
                .await,
        ) {
            match result {
                Ok(count) => removed = removed.saturating_add(count),
                Err(error) => {
                    tracing::error!(team = %ns.0, %error, "a cache layer could not be flushed");
                    failure.get_or_insert(error);
                }
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(removed),
        }
    }
}

/// The semantic store as a flush layer.
pub struct SemanticFlush(pub Arc<dyn SemanticStore>);

impl TeamFlush for SemanticFlush {
    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, CacheError>> {
        Box::pin(async move {
            self.0.flush_team(team).await.map_err(|error| match error {
                SemanticError::Unavailable => CacheError::Unavailable,
                SemanticError::Backend(reason) => CacheError::Backend(reason),
            })
        })
    }
}
