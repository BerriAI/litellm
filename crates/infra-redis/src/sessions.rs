//! Login sessions on Redis (design §8.21.10, D13; plan Task 17): [`SessionStore`] over
//! `sess:{sess:<sha256 hex>}` (one hash, lifetime = the session's) and `sessidx:{user:<id>}` (the
//! set of a user's session hashes, living as long as the longest absolute lifetime added).
//!
//! Only the sha256 of a session token appears in a key. Every key is written with a lifetime.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::time::Duration;

use futures_util::future::{join_all, try_join_all};
use jiff::Timestamp;
use litellm_domain::ids::{IdentityProviderId, UserId};
use litellm_ports::sessions::{SessionHash, SessionRecord, SessionStore, SessionStoreError};
use redis::Value;
use sha2::{Digest, Sha256};

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const CREATE_LUA: &str = "\
redis.call('DEL', KEYS[1])
redis.call('HSET', KEYS[1], unpack(ARGV, 2))
redis.call('PEXPIRE', KEYS[1], ARGV[1])
return 1";
const INDEX_ADD_LUA: &str = "\
redis.call('SADD', KEYS[1], ARGV[1])
if redis.call('PTTL', KEYS[1]) < tonumber(ARGV[2]) then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 1";
const GET_LUA: &str = "return redis.call('HGETALL', KEYS[1])";
const TOUCH_LUA: &str = "\
if redis.call('EXISTS', KEYS[1]) == 0 then
  return 0
end
redis.call('HSET', KEYS[1], 'l', ARGV[1])
redis.call('PEXPIRE', KEYS[1], ARGV[2])
return 1";
const DELETE_LUA: &str = "return redis.call('DEL', KEYS[1])";
const MEMBERS_LUA: &str = "return redis.call('SMEMBERS', KEYS[1])";
const REMOVE_MEMBER_LUA: &str = "return redis.call('SREM', KEYS[1], ARGV[1])";

/// [`SessionStore`] on Redis.
pub struct RedisSessionStore {
    client: RedisClient,
    keys: KeySpace,
    create: Script,
    index_add: Script,
    get: Script,
    touch: Script,
    delete: Script,
    members: Script,
    remove_member: Script,
}

impl RedisSessionStore {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSessionStore {
        RedisSessionStore {
            client,
            keys,
            create: Script::new(CREATE_LUA),
            index_add: Script::new(INDEX_ADD_LUA),
            get: Script::new(GET_LUA),
            touch: Script::new(TOUCH_LUA),
            delete: Script::new(DELETE_LUA),
            members: Script::new(MEMBERS_LUA),
            remove_member: Script::new(REMOVE_MEMBER_LUA),
        }
    }

    fn session_key(&self, h: &SessionHash) -> Vec<String> {
        vec![self.keys.scoped("sess", "sess", &hex::encode(h.0), &[])]
    }

    fn index_key(&self, user: UserId) -> Vec<String> {
        vec![self.keys.scoped("sessidx", "user", &user.to_string(), &[])]
    }

    async fn run(
        &self,
        script: &Script,
        keys: &[String],
        args: &[Vec<u8>],
    ) -> Result<Value, SessionStoreError> {
        self.client
            .eval(script, keys, args)
            .await
            .map_err(SessionStoreError::from)
    }

    async fn members_of(&self, user: UserId) -> Result<Vec<SessionHash>, SessionStoreError> {
        let Value::Array(items) = self.run(&self.members, &self.index_key(user), &[]).await? else {
            return Err(SessionStoreError::Corrupt);
        };
        Ok(items.into_iter().filter_map(member_hash).collect())
    }

    async fn remove_from_index(
        &self,
        user: UserId,
        h: &SessionHash,
    ) -> Result<(), SessionStoreError> {
        self.run(
            &self.remove_member,
            &self.index_key(user),
            &[hex::encode(h.0).into_bytes()],
        )
        .await
        .map(drop)
    }

    async fn live_session(
        &self,
        user: UserId,
        h: SessionHash,
    ) -> Result<Option<(SessionHash, SessionRecord)>, SessionStoreError> {
        match self.get(&h).await {
            Ok(Some(rec)) => Ok(Some((h, rec))),
            Ok(None) => {
                self.remove_from_index(user, &h).await?;
                Ok(None)
            }
            Err(SessionStoreError::Corrupt) => {
                tracing::warn!("skipping a corrupt session record");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

impl SessionStore for RedisSessionStore {
    async fn create(
        &self,
        h: &SessionHash,
        rec: &SessionRecord,
        ttl: Duration,
    ) -> Result<(), SessionStoreError> {
        let ttl_ms = millis(ttl);
        self.run(&self.create, &self.session_key(h), &encode(rec, ttl_ms))
            .await?;
        let index_ms = ttl_ms.max(until_ms(rec.absolute_expires_at));
        self.run(
            &self.index_add,
            &self.index_key(rec.user_id),
            &[
                hex::encode(h.0).into_bytes(),
                index_ms.to_string().into_bytes(),
            ],
        )
        .await
        .map(drop)
    }

    async fn get(&self, h: &SessionHash) -> Result<Option<SessionRecord>, SessionStoreError> {
        match self.run(&self.get, &self.session_key(h), &[]).await? {
            Value::Array(items) if items.is_empty() => Ok(None),
            Value::Array(items) => decode(items).map(Some),
            _ => Err(SessionStoreError::Corrupt),
        }
    }

    async fn touch(
        &self,
        h: &SessionHash,
        last_seen: Timestamp,
        ttl: Duration,
    ) -> Result<bool, SessionStoreError> {
        let reply = self
            .run(
                &self.touch,
                &self.session_key(h),
                &[
                    last_seen.as_millisecond().to_string().into_bytes(),
                    millis(ttl).to_string().into_bytes(),
                ],
            )
            .await?;
        match reply {
            Value::Int(touched) => Ok(touched == 1),
            _ => Err(SessionStoreError::Corrupt),
        }
    }

    async fn delete(&self, h: &SessionHash) -> Result<(), SessionStoreError> {
        self.run(&self.delete, &self.session_key(h), &[])
            .await
            .map(drop)
    }

    async fn list_for_user(
        &self,
        user: UserId,
    ) -> Result<Vec<(SessionHash, SessionRecord)>, SessionStoreError> {
        let members = self.members_of(user).await?;
        let lookups = join_all(members.into_iter().map(|h| self.live_session(user, h))).await;
        let live = lookups.into_iter().collect::<Result<Vec<_>, _>>()?;
        Ok(live.into_iter().flatten().collect())
    }

    async fn delete_for_user(&self, user: UserId) -> Result<u64, SessionStoreError> {
        let members = self.members_of(user).await?;
        let removed = try_join_all(members.iter().map(|h| async {
            let deleted = match self.run(&self.delete, &self.session_key(h), &[]).await? {
                Value::Int(count) => u64::try_from(count).unwrap_or(0),
                _ => return Err(SessionStoreError::Corrupt),
            };
            self.remove_from_index(user, h).await?;
            Ok(deleted)
        }))
        .await?;
        Ok(removed.into_iter().sum())
    }
}

/// Hex sha256 of an untrusted or secret identifier, the only form of it that enters a key.
pub(crate) fn digest_hex(raw: &str) -> String {
    hex::encode(Sha256::digest(raw.as_bytes()))
}

/// Maps a Redis failure to the kind a caller acts on; a rejected command fails closed as
/// unavailable. No key or value is logged.
impl From<RedisError> for SessionStoreError {
    fn from(error: RedisError) -> SessionStoreError {
        match error {
            RedisError::Down => SessionStoreError::Unavailable,
            RedisError::Timeout => SessionStoreError::Timeout,
            RedisError::CrossSlot { .. } => {
                tracing::error!("session store script keys do not share a hash tag");
                SessionStoreError::Unavailable
            }
            RedisError::InvalidUrl | RedisError::Command(_) => {
                tracing::error!(%error, "session store command failed");
                SessionStoreError::Unavailable
            }
        }
    }
}

pub(crate) fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX).max(1)
}

fn until_ms(at: Timestamp) -> u64 {
    u64::try_from(
        at.as_millisecond()
            .saturating_sub(Timestamp::now().as_millisecond()),
    )
    .unwrap_or(0)
}

fn member_hash(member: Value) -> Option<SessionHash> {
    let mut bytes = [0u8; 32];
    let decoded = match member {
        Value::BulkString(text) => hex::decode_to_slice(&text, &mut bytes).is_ok(),
        _ => false,
    };
    if !decoded {
        tracing::warn!("skipping a malformed session index member");
    }
    decoded.then_some(SessionHash(bytes))
}

/// `ARGV` of the create script: the lifetime, then field/value pairs.
fn encode(rec: &SessionRecord, ttl_ms: u64) -> Vec<Vec<u8>> {
    let mut args = vec![
        ttl_ms.to_string().into_bytes(),
        b"u".to_vec(),
        rec.user_id.to_string().into_bytes(),
        b"e".to_vec(),
        rec.session_epoch.to_string().into_bytes(),
        b"c".to_vec(),
        rec.created_at.as_millisecond().to_string().into_bytes(),
        b"l".to_vec(),
        rec.last_seen_at.as_millisecond().to_string().into_bytes(),
        b"a".to_vec(),
        rec.absolute_expires_at
            .as_millisecond()
            .to_string()
            .into_bytes(),
        b"s".to_vec(),
        rec.csrf_sha256.to_vec(),
        b"i".to_vec(),
        rec.client_ip.to_string().into_bytes(),
    ];
    if let Some(provider) = rec.provider_id {
        args.push(b"p".to_vec());
        args.push(provider.to_string().into_bytes());
    }
    if let Some(email) = &rec.sso_verified_email {
        args.push(b"v".to_vec());
        args.push(email.clone().into_bytes());
    }
    args
}

fn decode(items: Vec<Value>) -> Result<SessionRecord, SessionStoreError> {
    let corrupt = || SessionStoreError::Corrupt;
    let (pairs, rest) = items.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(corrupt());
    }
    let mut fields: BTreeMap<Vec<u8>, &[u8]> = BTreeMap::new();
    for [name, value] in pairs {
        let (Value::BulkString(name), Value::BulkString(value)) = (name, value) else {
            return Err(corrupt());
        };
        fields.insert(name.clone(), value);
    }
    let text = |name: &[u8]| -> Result<&str, SessionStoreError> {
        let raw = fields.get(name).ok_or_else(corrupt)?;
        std::str::from_utf8(raw).map_err(|_| corrupt())
    };
    let instant = |name: &[u8]| -> Result<Timestamp, SessionStoreError> {
        let ms: i64 = text(name)?.parse().map_err(|_| corrupt())?;
        Timestamp::from_millisecond(ms).map_err(|_| corrupt())
    };
    let provider_id = match fields.get(b"p".as_slice()) {
        None => None,
        Some(raw) => Some(
            std::str::from_utf8(raw)
                .map_err(|_| corrupt())?
                .parse::<IdentityProviderId>()
                .map_err(|_| corrupt())?,
        ),
    };
    let sso_verified_email = match fields.get(b"v".as_slice()) {
        None => None,
        Some(raw) => Some(
            std::str::from_utf8(raw)
                .map_err(|_| corrupt())?
                .to_owned(),
        ),
    };
    Ok(SessionRecord {
        sso_verified_email,
        user_id: text(b"u")?.parse::<UserId>().map_err(|_| corrupt())?,
        provider_id,
        session_epoch: text(b"e")?.parse().map_err(|_| corrupt())?,
        created_at: instant(b"c")?,
        last_seen_at: instant(b"l")?,
        absolute_expires_at: instant(b"a")?,
        csrf_sha256: <[u8; 32]>::try_from(*fields.get(b"s".as_slice()).ok_or_else(corrupt)?)
            .map_err(|_| corrupt())?,
        client_ip: text(b"i")?.parse::<IpAddr>().map_err(|_| corrupt())?,
    })
}
