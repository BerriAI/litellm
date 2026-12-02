//! The Redis and Valkey semantic store (design §8.5, plan Task 36). It does not need a search
//! module: each namespace is five keys sharing one hash tag, a hash of vectors, a hash of sealed
//! payloads, a sorted set of expiry instants, a sorted set of insertion order and its counter.
//! A search reads the live vectors of the one namespace and ranks them in process; a namespace
//! holds at most `cap` entries and a put beyond it evicts the oldest.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::platform::similarity::top_k;
use litellm_infra_redis::{KeySpace, RedisClient, RedisError, Script};
use litellm_ports::semantic_cache::{
    EntryId, Hit, Namespace, SemanticEntry, SemanticError, SemanticStore,
};

const ID_LEN: usize = 16;

/// [`SemanticStore`] on Redis or Valkey.
pub struct RedisSemanticStore {
    client: RedisClient,
    keys: KeySpace,
    cap: usize,
    put: Script,
    read: Script,
    payloads: Script,
    delete: Script,
}

impl RedisSemanticStore {
    /// A store that keeps at most `cap` entries per namespace (plan default 1000).
    pub fn new(client: RedisClient, keys: KeySpace, cap: usize) -> RedisSemanticStore {
        RedisSemanticStore {
            client,
            keys,
            cap,
            put: Script::new(include_str!("lua/semantic_put.lua")),
            read: Script::new(include_str!("lua/semantic_read.lua")),
            payloads: Script::new(include_str!("lua/semantic_payloads.lua")),
            delete: Script::new(include_str!("lua/semantic_delete.lua")),
        }
    }

    /// The keys of one namespace: `{prefix}sem:{ns:<team>.<digest>}:<part>`; they share a slot.
    fn key(&self, ns: &Namespace, part: &str) -> String {
        self.keys.scoped(
            "sem",
            "ns",
            &format!("{}.{}", ns.team, ns.digest_hex()),
            &[part],
        )
    }

    fn vectors(&self, ns: &Namespace) -> String {
        self.key(ns, "v")
    }

    fn payload_hash(&self, ns: &Namespace) -> String {
        self.key(ns, "p")
    }

    fn expiry(&self, ns: &Namespace) -> String {
        self.key(ns, "x")
    }

    fn order(&self, ns: &Namespace) -> String {
        self.key(ns, "o")
    }

    fn counter(&self, ns: &Namespace) -> String {
        self.key(ns, "n")
    }

    async fn search_ranked(
        &self,
        ns: &Namespace,
        query: &[f32],
        k: usize,
        min_score: f32,
    ) -> Result<Vec<Hit>, SemanticError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let reply = self
            .client
            .eval(&self.read, &[self.vectors(ns), self.expiry(ns)], &[])
            .await
            .map_err(error)?;
        let stored = pairs(reply)?;
        let ranked: Vec<(EntryId, f32)> = top_k(query, &stored, k)
            .into_iter()
            .filter(|(_, score)| *score >= min_score)
            .collect();
        if ranked.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<Vec<u8>> = ranked.iter().map(|(id, _)| id.0.to_vec()).collect();
        let reply = self
            .client
            .eval(&self.payloads, &[self.payload_hash(ns)], &ids)
            .await
            .map_err(error)?;
        let payloads = match reply {
            ::redis::Value::Array(items) => items,
            _ => return Err(unreadable()),
        };
        if payloads.len() != ranked.len() {
            return Err(unreadable());
        }
        Ok(ranked
            .into_iter()
            .zip(payloads)
            .filter_map(|((id, score), payload)| match payload {
                ::redis::Value::BulkString(bytes) => Some(Hit {
                    id,
                    score,
                    payload: Bytes::from(bytes),
                }),
                _ => None,
            })
            .collect())
    }

    async fn store(&self, ns: &Namespace, entry: SemanticEntry) -> Result<(), SemanticError> {
        if entry.vector.is_empty() || entry.vector.iter().any(|v| !v.is_finite()) {
            return Err(SemanticError::Backend(
                "the vector is not usable".to_owned(),
            ));
        }
        let ttl_ms = u64::from(entry.ttl.get()) * 1000;
        let cap = u64::try_from(self.cap).unwrap_or(u64::MAX);
        self.client
            .eval(
                &self.put,
                &[
                    self.vectors(ns),
                    self.payload_hash(ns),
                    self.expiry(ns),
                    self.order(ns),
                    self.counter(ns),
                ],
                &[
                    entry.id.0.to_vec(),
                    encode(&entry.vector),
                    entry.payload.to_vec(),
                    ttl_ms.to_string().into_bytes(),
                    cap.to_string().into_bytes(),
                ],
            )
            .await
            .map(drop)
            .map_err(error)
    }
}

impl SemanticStore for RedisSemanticStore {
    fn search<'a>(
        &'a self,
        ns: &'a Namespace,
        query: &'a [f32],
        k: usize,
        min_score: f32,
    ) -> BoxFuture<'a, Result<Vec<Hit>, SemanticError>> {
        Box::pin(self.search_ranked(ns, query, k, min_score))
    }

    fn put<'a>(
        &'a self,
        ns: &'a Namespace,
        entry: SemanticEntry,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(self.store(ns, entry))
    }

    fn delete<'a>(
        &'a self,
        ns: &'a Namespace,
        id: EntryId,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            self.client
                .eval(
                    &self.delete,
                    &[
                        self.vectors(ns),
                        self.payload_hash(ns),
                        self.expiry(ns),
                        self.order(ns),
                    ],
                    &[id.0.to_vec()],
                )
                .await
                .map(drop)
                .map_err(error)
        })
    }
}

fn error(error: RedisError) -> SemanticError {
    match error {
        RedisError::Down | RedisError::Timeout => SemanticError::Unavailable,
        other => SemanticError::Backend(other.to_string()),
    }
}

fn unreadable() -> SemanticError {
    SemanticError::Backend("the reply is not readable".to_owned())
}

fn encode(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn decode(raw: &[u8]) -> Option<Vec<f32>> {
    if raw.is_empty() || !raw.len().is_multiple_of(4) {
        return None;
    }
    Some(
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
    )
}

/// The `(id, vector)` pairs of a read reply; an entry that does not decode is left out.
fn pairs(reply: ::redis::Value) -> Result<Vec<(EntryId, Vec<f32>)>, SemanticError> {
    let ::redis::Value::Array(items) = reply else {
        return Err(unreadable());
    };
    let mut out = Vec::with_capacity(items.len() / 2);
    let mut iter = items.into_iter();
    while let (Some(id), Some(vector)) = (iter.next(), iter.next()) {
        let (::redis::Value::BulkString(id), ::redis::Value::BulkString(vector)) = (id, vector)
        else {
            return Err(unreadable());
        };
        let Ok(id) = <[u8; ID_LEN]>::try_from(id.as_slice()) else {
            continue;
        };
        if let Some(vector) = decode(&vector) {
            out.push((EntryId(id), vector));
        }
    }
    Ok(out)
}
