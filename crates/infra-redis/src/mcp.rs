//! MCP gateway sessions and event streams on Redis (design §8.10.5, plan P7 Task 9).
//!
//! Slots: everything of one session lives under the hash tag `{s:<sid>}` (record `rec`, event
//! stream `ev`, `lease`, `pending`, `bind`, `tomb`), the owner index under `{o:<owner_fp>}`, the
//! organization index under `{g:<org>}` and an instance channel under `{i:<instance>}`. Lua runs
//! only inside one `{s:<sid>}` slot (or on one index key) and never publishes. Everything that
//! spans slots is a separate step after the script: the index writes (best effort, the record is
//! the fact) and the instance messages.
//!
//! The record, its owner metadata and its events share the session's lifetime: the idle TTL or
//! `terminate` removes the record and the events, and `terminate` also removes both index
//! entries. The indexes hold session ids only (no identity data), are advisory and are pruned
//! when a read finds the record gone.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::net::IpAddr;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::ids::{InstanceId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::{self, EventId, SessionTag};
use litellm_domain::mcp::server::ProtocolVersion;
use litellm_domain::mcp::session::{
    DownstreamTransport, EvictPlan, McpSessionRecord, OwnedSession, OwnerFp, RouteScope,
    SessionCaps, SessionId, SessionMeta, UpstreamRef, evict_plan,
};
use litellm_domain::state::mcp_session::McpSessionState;
use litellm_ports::mcp::{
    CapOutcome, IdentifiedSession, InstanceMsg, InstanceStream, Lease, LegacySender, McpEventBus,
    McpSessionStore, McpStoreError, McpSubscriptions, Page, ReplayError, ReplayStream,
    SessionSummary, StreamClaim,
};
use redis::Value;
use serde_json::{Value as Json, json};

use crate::client::{BlockingReader, RedisClient, StreamEntry, text};
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const MAX_INDEX_READ: usize = 4096;
const MAX_PAGE: usize = 500;
const REPLAY_BATCH: usize = 100;
const SID_LOG_CHARS: usize = 8;
const LOGGER_NAME: &str = "litellm-mcp-gateway";
const REPLAY_WINDOW_WARNING: &str = "Events before the replay window were dropped, the stream resumes from the oldest retained event.";

/// Lifetimes and bounds; every value comes from configuration at the wiring site.
#[derive(Debug, Clone, Copy)]
pub struct McpRedisConfig {
    /// Idle lifetime of a session record, renewed by `touch`.
    pub idle_ttl: Duration,
    /// How long events stay replayable, also the lifetime of the tombstone of a terminated
    /// session.
    pub replay_window: Duration,
    /// Approximate upper bound of retained events per session (`XADD MAXLEN ~`).
    pub max_stream_len: u64,
    /// How long a live replay waits for new events before it checks that the session lives.
    pub tail_block: Duration,
}

fn short(sid: &SessionId) -> String {
    sid.as_str().chars().take(SID_LOG_CHARS).collect()
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn now_ms() -> i64 {
    Timestamp::now().as_millisecond()
}

impl From<RedisError> for McpStoreError {
    fn from(error: RedisError) -> McpStoreError {
        match error {
            RedisError::Down => McpStoreError::Unavailable,
            RedisError::Timeout => McpStoreError::Timeout,
            RedisError::CrossSlot { .. } => {
                tracing::error!("mcp script keys do not share a hash tag");
                McpStoreError::Unavailable
            }
            RedisError::InvalidUrl | RedisError::Command(_) => {
                tracing::error!(%error, "mcp store command failed");
                McpStoreError::Unavailable
            }
        }
    }
}

#[derive(Clone)]
struct McpKeys(KeySpace);

struct SlotKeys {
    rec: String,
    ev: String,
    lease: String,
    pending: String,
    bind: String,
    tomb: String,
    subs: String,
}

impl McpKeys {
    fn slot(&self, sid: &SessionId) -> SlotKeys {
        let key = |part: &str| self.0.scoped("mcp", "s", sid.as_str(), &[part]);
        SlotKeys {
            rec: key("rec"),
            ev: key("ev"),
            lease: key("lease"),
            pending: key("pending"),
            bind: key("bind"),
            tomb: key("tomb"),
            subs: key("subs"),
        }
    }

    fn owner_index(&self, fp: &str) -> String {
        self.0.scoped("mcp", "o", fp, &["idx"])
    }

    fn org_index(&self, org: &str) -> String {
        self.0.scoped("mcp", "g", org, &["idx"])
    }

    fn instance_channel(&self, instance: &InstanceId) -> String {
        self.0.scoped("mcp", "i", &instance.to_string(), &["ch"])
    }
}

fn bytes(value: &Value) -> Option<Vec<u8>> {
    match value {
        Value::BulkString(bytes) => Some(bytes.clone()),
        _ => None,
    }
}

fn invalid_reply() -> McpStoreError {
    McpStoreError::Corrupt
}

fn sid_of(raw: &str) -> Result<SessionId, McpStoreError> {
    SessionId::new(raw).ok_or(McpStoreError::Corrupt)
}

fn instance_of(raw: &str) -> Option<InstanceId> {
    (!raw.is_empty())
        .then(|| InstanceId::from_str(raw).ok())
        .flatten()
}

fn scope_json(scope: &RouteScope) -> Json {
    match scope {
        RouteScope::Aggregate => json!({"k": "aggregate"}),
        RouteScope::Server(name) => json!({"k": "server", "n": name}),
        RouteScope::Toolset(name) => json!({"k": "toolset", "n": name}),
        RouteScope::Proxy => json!({"k": "proxy"}),
    }
}

fn scope_of(value: &Json) -> Option<RouteScope> {
    let name = || value.get("n")?.as_str().map(str::to_owned);
    match value.get("k")?.as_str()? {
        "aggregate" => Some(RouteScope::Aggregate),
        "server" => Some(RouteScope::Server(name()?)),
        "toolset" => Some(RouteScope::Toolset(name()?)),
        "proxy" => Some(RouteScope::Proxy),
        _ => None,
    }
}

fn upstream_json(upstream: &UpstreamRef) -> Vec<u8> {
    json!({
        "s": upstream.upstream_session_id,
        "fp": hex::encode(upstream.credential_fp),
        "v": upstream.config_version,
    })
    .to_string()
    .into_bytes()
}

fn upstream_of(raw: &[u8]) -> Option<UpstreamRef> {
    let value: Json = serde_json::from_slice(raw).ok()?;
    let mut credential_fp = [0u8; 32];
    hex::decode_to_slice(value.get("fp")?.as_str()?, &mut credential_fp).ok()?;
    Some(UpstreamRef {
        upstream_session_id: value.get("s")?.as_str()?.to_owned(),
        credential_fp,
        config_version: value.get("v")?.as_u64()?,
    })
}

fn opt_id<T: ToString>(id: Option<T>) -> Json {
    id.map_or(Json::Null, |id| Json::String(id.to_string()))
}

fn parse_opt<T: FromStr>(value: Option<&Json>) -> Result<Option<T>, McpStoreError> {
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(raw)) => raw.parse().map(Some).map_err(|_| McpStoreError::Corrupt),
        Some(_) => Err(McpStoreError::Corrupt),
    }
}

fn encode_record(rec: &McpSessionRecord, init: &[u8]) -> Vec<(String, Vec<u8>)> {
    let meta = &rec.meta;
    let detail = json!({
        "principal_ref": rec.principal_ref,
        "config_generation": rec.config_generation,
        "scope": scope_json(&rec.scope),
        "protocol_version": rec.protocol_version.name(),
        "client_caps": rec.client_caps,
        "client_info": rec.client_info,
        "created_at": rec.created_at.as_millisecond(),
        "state": rec.state.name(),
        "transport": rec.transport.name(),
        "meta": {
            "org": opt_id(meta.org),
            "user": opt_id(meta.user),
            "team": opt_id(meta.team),
            "key_alias": meta.key_alias,
            "client_ip": meta.client_ip.to_string(),
        },
    });
    let mut fields = vec![
        ("d".to_owned(), detail.to_string().into_bytes()),
        ("se".to_owned(), rec.stream_epoch.to_string().into_bytes()),
        (
            "so".to_owned(),
            rec.stream_owner
                .map_or_else(Vec::new, |owner| owner.to_string().into_bytes()),
        ),
        (
            "ls".to_owned(),
            rec.last_seen.as_millisecond().to_string().into_bytes(),
        ),
        ("ofp".to_owned(), rec.owner_fp.as_str().as_bytes().to_vec()),
        (
            "org".to_owned(),
            meta.org
                .map_or_else(Vec::new, |org| org.to_string().into_bytes()),
        ),
        ("init".to_owned(), init.to_vec()),
    ];
    fields.extend(
        rec.upstream
            .iter()
            .map(|(server, upstream)| (format!("u:{server}"), upstream_json(upstream))),
    );
    fields
}

fn field_map(flat: &[Value]) -> Result<BTreeMap<String, Vec<u8>>, McpStoreError> {
    flat.chunks(2)
        .map(|pair| match pair {
            [name, value] => text(name).zip(bytes(value)).ok_or_else(invalid_reply),
            _ => Err(invalid_reply()),
        })
        .collect()
}

fn decode_record(fields: &BTreeMap<String, Vec<u8>>) -> Result<McpSessionRecord, McpStoreError> {
    let raw = |name: &str| fields.get(name).ok_or(McpStoreError::Corrupt);
    let string =
        |name: &str| String::from_utf8(raw(name)?.clone()).map_err(|_| McpStoreError::Corrupt);
    let number = |name: &str| {
        string(name)?
            .parse::<i64>()
            .map_err(|_| McpStoreError::Corrupt)
    };
    let detail: Json = serde_json::from_slice(raw("d")?).map_err(|_| McpStoreError::Corrupt)?;
    let get = |name: &str| detail.get(name).ok_or(McpStoreError::Corrupt);
    let text_of = |name: &str| get(name)?.as_str().ok_or(McpStoreError::Corrupt);
    let meta = get("meta")?;
    let upstream = fields
        .iter()
        .filter_map(|(name, value)| Some((name.strip_prefix("u:")?, value)))
        .map(|(server, value)| {
            let id = server
                .parse::<McpServerId>()
                .map_err(|_| McpStoreError::Corrupt)?;
            upstream_of(value)
                .map(|upstream| (id, upstream))
                .ok_or(McpStoreError::Corrupt)
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let owner_fp = OwnerFp::parse(&string("ofp")?).ok_or(McpStoreError::Corrupt)?;
    Ok(McpSessionRecord {
        owner_fp,
        principal_ref: text_of("principal_ref")?.to_owned(),
        config_generation: get("config_generation")?
            .as_u64()
            .ok_or(McpStoreError::Corrupt)?,
        scope: scope_of(get("scope")?).ok_or(McpStoreError::Corrupt)?,
        protocol_version: text_of("protocol_version")?
            .parse::<ProtocolVersion>()
            .map_err(|_| McpStoreError::Corrupt)?,
        client_caps: get("client_caps")?.clone(),
        client_info: get("client_info")?.clone(),
        upstream,
        stream_owner: instance_of(&string("so")?),
        stream_epoch: u64::try_from(number("se")?).map_err(|_| McpStoreError::Corrupt)?,
        created_at: Timestamp::from_millisecond(
            get("created_at")?.as_i64().ok_or(McpStoreError::Corrupt)?,
        )
        .map_err(|_| McpStoreError::Corrupt)?,
        last_seen: Timestamp::from_millisecond(number("ls")?)
            .map_err(|_| McpStoreError::Corrupt)?,
        state: match text_of("state")? {
            "active" => McpSessionState::Active,
            "terminated" => McpSessionState::Terminated,
            _ => return Err(McpStoreError::Corrupt),
        },
        transport: text_of("transport")?
            .parse::<DownstreamTransport>()
            .map_err(|_| McpStoreError::Corrupt)?,
        meta: SessionMeta {
            org: parse_opt::<OrgId>(meta.get("org"))?,
            user: parse_opt::<UserId>(meta.get("user"))?,
            team: parse_opt::<TeamId>(meta.get("team"))?,
            key_alias: meta
                .get("key_alias")
                .and_then(Json::as_str)
                .map(str::to_owned),
            client_ip: meta
                .get("client_ip")
                .and_then(Json::as_str)
                .and_then(|raw| raw.parse::<IpAddr>().ok())
                .ok_or(McpStoreError::Corrupt)?,
        },
    })
}

struct Loaded {
    rec: McpSessionRecord,
    in_flight: u32,
    lease_instances: BTreeSet<InstanceId>,
}

fn decode_loaded(reply: Value) -> Result<Option<Loaded>, McpStoreError> {
    let Value::Array(parts) = reply else {
        return Err(invalid_reply());
    };
    if parts.is_empty() {
        return Ok(None);
    }
    let [Value::Array(flat), Value::Array(leases)] = parts.as_slice() else {
        return Err(invalid_reply());
    };
    let rec = decode_record(&field_map(flat)?)?;
    let lease_instances = leases
        .iter()
        .filter_map(text)
        .filter_map(|member| instance_of(member.split_once('|')?.0))
        .collect();
    Ok(Some(Loaded {
        rec,
        in_flight: u32::try_from(leases.len()).unwrap_or(u32::MAX),
        lease_instances,
    }))
}

fn summary_of(sid: &SessionId, loaded: &Loaded) -> SessionSummary {
    let rec = &loaded.rec;
    let info = |name: &str| {
        rec.client_info
            .get(name)
            .and_then(Json::as_str)
            .map(str::to_owned)
    };
    let instances = loaded
        .lease_instances
        .iter()
        .copied()
        .chain(rec.stream_owner)
        .collect::<BTreeSet<_>>();
    SessionSummary {
        sid_prefix: short(sid),
        client_name: info("name"),
        client_version: info("version"),
        user: rec.meta.user,
        key_alias: rec.meta.key_alias.clone(),
        team: rec.meta.team,
        client_ip: rec.meta.client_ip,
        last_seen: rec.last_seen,
        in_flight: loaded.in_flight,
        instance_ids: instances.into_iter().collect(),
    }
}

fn int(value: &Value) -> Result<i64, McpStoreError> {
    match value {
        Value::Int(number) => Ok(*number),
        _ => Err(invalid_reply()),
    }
}

fn unsigned(value: &Value) -> Result<u64, McpStoreError> {
    u64::try_from(int(value)?).map_err(|_| invalid_reply())
}

fn pair(reply: Value) -> Result<Option<[Value; 2]>, McpStoreError> {
    match reply {
        Value::Nil => Ok(None),
        Value::Array(items) => <[Value; 2]>::try_from(items)
            .map(Some)
            .map_err(|_| invalid_reply()),
        _ => Err(invalid_reply()),
    }
}

struct SessionScripts {
    create: Script,
    load: Script,
    init: Script,
    touch: Script,
    lease: Script,
    claim: Script,
    epoch: Script,
    terminate: Script,
    pending: Script,
    record_upstream: Script,
    index_add: Script,
    index_remove: Script,
    index_page: Script,
    sub_add: Script,
    sub_remove: Script,
    sub_list: Script,
}

impl SessionScripts {
    fn new() -> SessionScripts {
        SessionScripts {
            create: Script::new(include_str!("lua/mcp_create.lua")),
            load: Script::new(include_str!("lua/mcp_load.lua")),
            init: Script::new(include_str!("lua/mcp_init.lua")),
            touch: Script::new(include_str!("lua/mcp_touch.lua")),
            lease: Script::new(include_str!("lua/mcp_lease.lua")),
            claim: Script::new(include_str!("lua/mcp_claim_stream.lua")),
            epoch: Script::new(include_str!("lua/mcp_epoch.lua")),
            terminate: Script::new(include_str!("lua/mcp_terminate.lua")),
            pending: Script::new(include_str!("lua/mcp_pending.lua")),
            record_upstream: Script::new(include_str!("lua/mcp_record_upstream.lua")),
            index_add: Script::new(include_str!("lua/mcp_index_add.lua")),
            index_remove: Script::new(include_str!("lua/mcp_index_remove.lua")),
            index_page: Script::new(include_str!("lua/mcp_index_page.lua")),
            sub_add: Script::new(include_str!("lua/mcp_sub_add.lua")),
            sub_remove: Script::new(include_str!("lua/mcp_sub_remove.lua")),
            sub_list: Script::new(include_str!("lua/mcp_sub_list.lua")),
        }
    }
}

type Unindexed = Arc<Mutex<BTreeMap<OwnerFp, BTreeSet<SessionId>>>>;

/// [`McpSessionStore`] on Redis.
#[derive(Clone)]
pub struct RedisMcpSessions {
    client: RedisClient,
    keys: McpKeys,
    config: McpRedisConfig,
    scripts: Arc<SessionScripts>,
    unindexed: Unindexed,
    index_repairs: Arc<AtomicU64>,
}

impl fmt::Debug for RedisMcpSessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisMcpSessions")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IndexCursor {
    score: i64,
    member: String,
}

impl IndexCursor {
    fn encode(&self) -> String {
        format!("{}:{}", self.score, self.member)
    }

    fn decode(raw: &str) -> Result<IndexCursor, McpStoreError> {
        let (score, member) = raw.split_once(':').ok_or(McpStoreError::Corrupt)?;
        Ok(IndexCursor {
            score: score.parse().map_err(|_| McpStoreError::Corrupt)?,
            member: sid_of(member)?.as_str().to_owned(),
        })
    }
}

impl RedisMcpSessions {
    pub fn new(client: RedisClient, keys: KeySpace, config: McpRedisConfig) -> RedisMcpSessions {
        RedisMcpSessions {
            client,
            keys: McpKeys(keys),
            config,
            scripts: Arc::new(SessionScripts::new()),
            unindexed: Unindexed::default(),
            index_repairs: Arc::new(AtomicU64::new(0)),
        }
    }

    /// How many missing owner-index entries `enforce_cap` has backfilled
    /// (`litellm_mcp_owner_index_repairs_total`).
    pub fn owner_index_repairs(&self) -> u64 {
        self.index_repairs.load(Ordering::Relaxed)
    }

    async fn run(
        &self,
        script: &Script,
        keys: &[String],
        args: &[Vec<u8>],
    ) -> Result<Value, McpStoreError> {
        Ok(self.client.eval(script, keys, args).await?)
    }

    async fn load_full(&self, sid: &SessionId) -> Result<Option<Loaded>, McpStoreError> {
        let slot = self.keys.slot(sid);
        decode_loaded(
            self.run(&self.scripts.load, &[slot.rec, slot.lease], &[])
                .await?,
        )
    }

    async fn index_add(
        &self,
        key: String,
        score: i64,
        sid: &SessionId,
        only_if_absent: bool,
    ) -> Result<(), McpStoreError> {
        self.run(
            &self.scripts.index_add,
            &[key],
            &[
                score.to_string().into_bytes(),
                sid.as_str().as_bytes().to_vec(),
                millis(self.config.idle_ttl).to_string().into_bytes(),
                if only_if_absent {
                    b"1".to_vec()
                } else {
                    b"0".to_vec()
                },
            ],
        )
        .await
        .map(drop)
    }

    async fn index_remove(&self, key: String, sid: &SessionId) {
        let removed = self
            .run(
                &self.scripts.index_remove,
                &[key],
                &[sid.as_str().as_bytes().to_vec()],
            )
            .await;
        if removed.is_err() {
            tracing::warn!(sid = %short(sid), "mcp index entry could not be removed");
        }
    }

    async fn index_page(
        &self,
        key: String,
        after: Option<&IndexCursor>,
        count: usize,
    ) -> Result<Vec<IndexCursor>, McpStoreError> {
        let (score, member) = after.map_or_else(
            || ("-inf".to_owned(), String::new()),
            |cursor| (cursor.score.to_string(), cursor.member.clone()),
        );
        let reply = self
            .run(
                &self.scripts.index_page,
                &[key],
                &[
                    score.into_bytes(),
                    member.into_bytes(),
                    count.to_string().into_bytes(),
                ],
            )
            .await?;
        let Value::Array(flat) = reply else {
            return Err(invalid_reply());
        };
        flat.chunks(2)
            .map(|entry| match entry {
                [member, score] => Ok(IndexCursor {
                    member: text(member).ok_or_else(invalid_reply)?,
                    score: text(score)
                        .and_then(|raw| raw.parse::<i64>().ok())
                        .ok_or_else(invalid_reply)?,
                }),
                _ => Err(invalid_reply()),
            })
            .collect()
    }

    async fn add_to_indexes(&self, sid: &SessionId, rec: &McpSessionRecord, only_if_absent: bool) {
        let score = rec.created_at.as_millisecond();
        let owner = self.index_add(
            self.keys.owner_index(rec.owner_fp.as_str()),
            score,
            sid,
            only_if_absent,
        );
        let org = async {
            match rec.meta.org {
                Some(org) => {
                    self.index_add(
                        self.keys.org_index(&org.to_string()),
                        score,
                        sid,
                        only_if_absent,
                    )
                    .await
                }
                None => Ok(()),
            }
        };
        let (owner, org) = tokio::join!(owner, org);
        if owner.is_err() {
            tracing::warn!(sid = %short(sid), "mcp owner index entry could not be written, queued for repair");
            self.unindexed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(rec.owner_fp.clone())
                .or_default()
                .insert(sid.clone());
        }
        if org.is_err() {
            tracing::warn!(sid = %short(sid), "mcp organization index entry could not be written");
        }
    }

    async fn repair_owner_index(&self, owner: &OwnerFp) {
        let queued = self
            .unindexed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(owner)
            .unwrap_or_default();
        for sid in queued {
            let alive = match self.load_full(&sid).await {
                Ok(Some(loaded)) if loaded.rec.owner_fp == *owner => Some(loaded.rec),
                Ok(_) => None,
                Err(_) => {
                    self.requeue(owner, sid);
                    continue;
                }
            };
            let Some(rec) = alive else { continue };
            let key = self.keys.owner_index(owner.as_str());
            match self
                .index_add(key, rec.created_at.as_millisecond(), &sid, true)
                .await
            {
                Ok(()) => {
                    self.index_repairs.fetch_add(1, Ordering::Relaxed);
                }
                Err(_) => {
                    tracing::warn!(sid = %short(&sid), "mcp owner index repair keeps failing, the session is not counted against the cap");
                    self.requeue(owner, sid);
                }
            }
        }
    }

    fn requeue(&self, owner: &OwnerFp, sid: SessionId) {
        self.unindexed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(owner.clone())
            .or_default()
            .insert(sid);
    }

    async fn owned_sessions(
        &self,
        owner: &OwnerFp,
        limit: usize,
    ) -> Result<Vec<OwnedSession>, McpStoreError> {
        let key = self.keys.owner_index(owner.as_str());
        let members = self
            .index_page(key.clone(), None, limit.min(MAX_INDEX_READ))
            .await?;
        let loads = join_all(members.iter().map(|entry| async {
            let sid = sid_of(&entry.member)?;
            Ok::<_, McpStoreError>((sid.clone(), self.load_full(&sid).await?))
        }))
        .await;
        let mut owned = Vec::new();
        for load in loads {
            let (sid, loaded) = load?;
            match loaded {
                Some(loaded) if loaded.rec.owner_fp == *owner => owned.push(OwnedSession {
                    id: sid,
                    last_seen: loaded.rec.last_seen,
                    in_flight: loaded.in_flight,
                }),
                _ => self.index_remove(key.clone(), &sid).await,
            }
        }
        Ok(owned)
    }
}

impl McpSessionStore for RedisMcpSessions {
    async fn create(
        &self,
        sid: &SessionId,
        rec: &McpSessionRecord,
        init: &[u8],
    ) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let mut args = vec![millis(self.config.idle_ttl).to_string().into_bytes()];
        for (name, value) in encode_record(rec, init) {
            args.push(name.into_bytes());
            args.push(value);
        }
        match self
            .run(&self.scripts.create, &[slot.rec, slot.tomb], &args)
            .await?
        {
            Value::Int(1) => {}
            Value::Int(0) => return Err(McpStoreError::Fenced),
            _ => return Err(invalid_reply()),
        }
        self.add_to_indexes(sid, rec, false).await;
        Ok(())
    }

    async fn load(&self, sid: &SessionId) -> Result<Option<McpSessionRecord>, McpStoreError> {
        Ok(self.load_full(sid).await?.map(|loaded| loaded.rec))
    }

    async fn load_init(&self, sid: &SessionId) -> Result<Option<Vec<u8>>, McpStoreError> {
        let slot = self.keys.slot(sid);
        match self
            .run(&self.scripts.init, &[slot.rec], &[b"get".to_vec()])
            .await?
        {
            Value::Nil => Ok(None),
            value => bytes(&value).map(Some).ok_or_else(invalid_reply),
        }
    }

    async fn replace_init(&self, sid: &SessionId, init: &[u8]) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        match self
            .run(
                &self.scripts.init,
                &[slot.rec],
                &[b"set".to_vec(), init.to_vec()],
            )
            .await?
        {
            Value::Int(1) => Ok(()),
            Value::Nil => Err(McpStoreError::Fenced),
            _ => Err(invalid_reply()),
        }
    }

    async fn touch(&self, sid: &SessionId, ttl: Duration) -> Result<bool, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.touch,
                &[slot.rec],
                &[millis(ttl).to_string().into_bytes()],
            )
            .await?;
        let Some([ofp, org]) = pair(reply)? else {
            return Ok(false);
        };
        let ofp = text(&ofp).ok_or_else(invalid_reply)?;
        let org = text(&org).ok_or_else(invalid_reply)?;
        let score = now_ms();
        let owner = self.index_add(self.keys.owner_index(&ofp), score, sid, true);
        let org = async {
            if org.is_empty() {
                Ok(())
            } else {
                self.index_add(self.keys.org_index(&org), score, sid, true)
                    .await
            }
        };
        let (owner, org) = tokio::join!(owner, org);
        if owner.is_err() || org.is_err() {
            tracing::warn!(sid = %short(sid), "mcp index refresh on touch failed");
        }
        Ok(true)
    }

    async fn lease_in_flight(
        &self,
        sid: &SessionId,
        instance: &InstanceId,
        ttl: Duration,
    ) -> Result<Lease, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.lease,
                &[slot.rec, slot.lease],
                &[
                    b"acquire".to_vec(),
                    instance.to_string().into_bytes(),
                    millis(ttl).to_string().into_bytes(),
                ],
            )
            .await?;
        let Some([token, expires]) = pair(reply)? else {
            return Err(McpStoreError::Fenced);
        };
        Ok(Lease {
            sid: sid.clone(),
            instance: *instance,
            token: unsigned(&token)?,
            expires_at: Timestamp::from_millisecond(int(&expires)?).map_err(|_| invalid_reply())?,
        })
    }

    async fn release_in_flight(&self, lease: &Lease) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(&lease.sid);
        self.run(
            &self.scripts.lease,
            &[slot.rec, slot.lease],
            &[
                b"release".to_vec(),
                format!("{}|{}", lease.instance, lease.token).into_bytes(),
                b"0".to_vec(),
            ],
        )
        .await
        .map(drop)
    }

    async fn terminate(&self, sid: &SessionId) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.terminate,
                &[
                    slot.rec,
                    slot.ev,
                    slot.lease,
                    slot.pending,
                    slot.bind,
                    slot.tomb,
                ],
                &[millis(self.config.replay_window).to_string().into_bytes()],
            )
            .await?;
        let Some([ofp, org]) = pair(reply)? else {
            return Ok(());
        };
        let ofp = text(&ofp).ok_or_else(invalid_reply)?;
        let org = text(&org).ok_or_else(invalid_reply)?;
        self.index_remove(self.keys.owner_index(&ofp), sid).await;
        if !org.is_empty() {
            self.index_remove(self.keys.org_index(&org), sid).await;
        }
        Ok(())
    }

    async fn owner_sessions(
        &self,
        owner: &OwnerFp,
        limit: usize,
    ) -> Result<Vec<OwnedSession>, McpStoreError> {
        self.owned_sessions(owner, limit).await
    }

    async fn enforce_cap(
        &self,
        owner: &OwnerFp,
        caps: SessionCaps,
    ) -> Result<CapOutcome, McpStoreError> {
        self.repair_owner_index(owner).await;
        let mut owned = self.owned_sessions(owner, MAX_INDEX_READ).await?;
        let mut evicted = Vec::new();
        loop {
            match evict_plan(&owned, caps) {
                EvictPlan::Admit if evicted.is_empty() => return Ok(CapOutcome::WithinCap),
                EvictPlan::Admit => return Ok(CapOutcome::Evicted(evicted)),
                EvictPlan::RejectTooMany => return Ok(CapOutcome::RejectTooMany),
                EvictPlan::Evict(sid) => {
                    self.terminate(&sid).await?;
                    owned.retain(|session| session.id != sid);
                    evicted.push(sid);
                }
            }
        }
    }

    async fn list_by_org(
        &self,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<Page<SessionSummary>, McpStoreError> {
        let page = self.list_identified_by_org(org, cursor, limit).await?;
        Ok(Page {
            items: page.items.into_iter().map(|found| found.summary).collect(),
            next: page.next,
        })
    }

    async fn list_identified_by_org(
        &self,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<Page<IdentifiedSession>, McpStoreError> {
        let limit = limit.min(MAX_PAGE);
        let key = self.keys.org_index(&org.to_string());
        let mut after = cursor.map(IndexCursor::decode).transpose()?;
        let mut items = Vec::new();
        while items.len() < limit {
            let want = limit - items.len();
            let batch = self
                .index_page(key.clone(), after.as_ref(), want + 1)
                .await?;
            let more = batch.len() > want;
            for entry in batch.into_iter().take(want) {
                let sid = sid_of(&entry.member)?;
                match self.load_full(&sid).await? {
                    Some(loaded) if loaded.rec.meta.org == Some(org) => {
                        items.push(IdentifiedSession {
                            summary: summary_of(&sid, &loaded),
                            sid,
                        });
                    }
                    _ => self.index_remove(key.clone(), &sid).await,
                }
                after = Some(entry);
            }
            if !more {
                return Ok(Page { items, next: None });
            }
        }
        Ok(Page {
            items,
            next: after.map(|cursor| cursor.encode()),
        })
    }

    async fn claim_stream(
        &self,
        sid: &SessionId,
        instance: &InstanceId,
    ) -> Result<StreamClaim, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.claim,
                &[slot.rec],
                &[instance.to_string().into_bytes()],
            )
            .await?;
        let Some([epoch, previous]) = pair(reply)? else {
            return Err(McpStoreError::Fenced);
        };
        Ok(StreamClaim {
            epoch: unsigned(&epoch)?,
            previous_owner: instance_of(&text(&previous).ok_or_else(invalid_reply)?),
        })
    }

    async fn stream_epoch(&self, sid: &SessionId) -> Result<Option<u64>, McpStoreError> {
        let slot = self.keys.slot(sid);
        match self.run(&self.scripts.epoch, &[slot.rec], &[]).await? {
            Value::Nil => Ok(None),
            value => text(&value)
                .and_then(|raw| raw.parse().ok())
                .map(Some)
                .ok_or_else(invalid_reply),
        }
    }

    async fn record_upstream(
        &self,
        sid: &SessionId,
        server: McpServerId,
        upstream: &UpstreamRef,
    ) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.record_upstream,
                &[slot.rec],
                &[format!("u:{server}").into_bytes(), upstream_json(upstream)],
            )
            .await?;
        match reply {
            Value::Int(1) => Ok(()),
            Value::Int(0) => Err(McpStoreError::Fenced),
            _ => Err(invalid_reply()),
        }
    }

    async fn register_pending(
        &self,
        sid: &SessionId,
        rpc_id: &str,
        instance: &InstanceId,
        ttl: Duration,
    ) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.pending,
                &[slot.rec, slot.pending],
                &[
                    b"register".to_vec(),
                    rpc_id.as_bytes().to_vec(),
                    instance.to_string().into_bytes(),
                    millis(ttl).to_string().into_bytes(),
                ],
            )
            .await?;
        match reply {
            Value::Int(1) => Ok(()),
            Value::Nil => Err(McpStoreError::Fenced),
            _ => Err(invalid_reply()),
        }
    }

    async fn pending_owner(
        &self,
        sid: &SessionId,
        rpc_id: &str,
    ) -> Result<Option<InstanceId>, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.pending,
                &[slot.rec, slot.pending],
                &[b"get".to_vec(), rpc_id.as_bytes().to_vec()],
            )
            .await?;
        match reply {
            Value::Nil => Ok(None),
            value => text(&value)
                .and_then(|raw| instance_of(&raw))
                .map(Some)
                .ok_or_else(invalid_reply),
        }
    }
}

struct EventScripts {
    append: Script,
    bind: Script,
    epoch: Script,
}

/// [`McpEventBus`] on Redis: events in one stream per session, instance messages over classic
/// publish and subscribe.
#[derive(Clone)]
pub struct RedisMcpEvents {
    client: RedisClient,
    keys: McpKeys,
    config: McpRedisConfig,
    tag_key: [u8; 32],
    scripts: Arc<EventScripts>,
    metrics: Arc<dyn litellm_ports::telemetry::McpMetrics>,
}

impl fmt::Debug for RedisMcpEvents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisMcpEvents")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

fn encode_msg(msg: &InstanceMsg) -> Vec<u8> {
    match msg {
        InstanceMsg::NewEvents(sid) => json!({"t": "new_events", "sid": sid.as_str()}),
        InstanceMsg::Revoke { sid, epoch } => {
            json!({"t": "revoke", "sid": sid.as_str(), "epoch": epoch})
        }
        InstanceMsg::ClientResponse { sid, rpc_id, body } => {
            json!({"t": "client_response", "sid": sid.as_str(), "rpc_id": rpc_id, "body": body})
        }
        InstanceMsg::LegacyMessage { sid, sender, body } => {
            json!({
                "t": "legacy_message",
                "sid": sid.as_str(),
                "owner": sender.owner.as_str(),
                "principal": sender.principal_ref,
                "generation": sender.generation,
                "body": body,
            })
        }
    }
    .to_string()
    .into_bytes()
}

fn decode_msg(raw: &[u8]) -> Option<InstanceMsg> {
    let value: Json = serde_json::from_slice(raw).ok()?;
    let sid = SessionId::new(value.get("sid")?.as_str()?)?;
    match value.get("t")?.as_str()? {
        "new_events" => Some(InstanceMsg::NewEvents(sid)),
        "revoke" => Some(InstanceMsg::Revoke {
            sid,
            epoch: value.get("epoch")?.as_u64()?,
        }),
        "client_response" => Some(InstanceMsg::ClientResponse {
            sid,
            rpc_id: value.get("rpc_id")?.as_str()?.to_owned(),
            body: value.get("body")?.clone(),
        }),
        "legacy_message" => Some(InstanceMsg::LegacyMessage {
            sid,
            sender: LegacySender {
                owner: OwnerFp::parse(value.get("owner")?.as_str()?)?,
                principal_ref: value.get("principal")?.as_str()?.to_owned(),
                generation: value.get("generation")?.as_u64()?,
            },
            body: value.get("body")?.clone(),
        }),
        _ => None,
    }
}

struct ReplayCursor {
    events: RedisMcpEvents,
    sid: SessionId,
    tag: SessionTag,
    ev_key: String,
    stream_filter: Option<String>,
    after: Option<String>,
    warning: Option<(EventId, ServerEvent)>,
    buffer: VecDeque<StreamEntry>,
    tailing: bool,
    reader: Option<BlockingReader>,
}

impl ReplayCursor {
    fn convert(&self, entry: &StreamEntry) -> Option<(EventId, ServerEvent)> {
        let field = |name: &str| {
            entry
                .fields
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value)
        };
        let stream = String::from_utf8(field("st")?.clone()).ok()?;
        if self
            .stream_filter
            .as_ref()
            .is_some_and(|wanted| *wanted != stream)
        {
            return None;
        }
        let epoch = String::from_utf8(field("e")?.clone()).ok()?.parse().ok()?;
        let method = String::from_utf8(field("m")?.clone()).ok()?;
        let params = serde_json::from_slice(field("p")?).ok()?;
        Some((
            EventId {
                epoch,
                stream_seq: entry.id.clone(),
                session_tag: self.tag,
            },
            ServerEvent { method, params },
        ))
    }

    async fn refill(&mut self) -> Result<bool, ReplayError> {
        let unavailable = |_: RedisError| ReplayError::Unavailable;
        if !self.tailing {
            let batch = match &self.after {
                Some(after) => {
                    self.events
                        .client
                        .xrange_after(&self.ev_key, after, REPLAY_BATCH)
                        .await
                }
                None => {
                    self.events
                        .client
                        .xrange_from_start(&self.ev_key, REPLAY_BATCH)
                        .await
                }
            }
            .map_err(unavailable)?;
            if batch.is_empty() {
                self.tailing = true;
            } else {
                self.after = batch.last().map(|entry| entry.id.clone());
                self.buffer.extend(batch);
                return Ok(true);
            }
        }
        if self.reader.is_none() {
            self.reader = Some(
                self.events
                    .client
                    .blocking_reader()
                    .await
                    .map_err(unavailable)?,
            );
        }
        let after = self.after.clone().unwrap_or_else(|| "0-0".to_owned());
        let Some(reader) = self.reader.as_mut() else {
            return Err(ReplayError::Unavailable);
        };
        let batch = reader
            .xread_block(
                &self.ev_key,
                &after,
                self.events.config.tail_block,
                REPLAY_BATCH,
            )
            .await
            .map_err(unavailable)?;
        if batch.is_empty() {
            let epoch = self
                .events
                .session_epoch(&self.sid)
                .await
                .map_err(|_| ReplayError::Unavailable)?;
            return Ok(epoch.is_some());
        }
        self.after = batch.last().map(|entry| entry.id.clone());
        self.buffer.extend(batch);
        Ok(true)
    }

    async fn next_event(&mut self) -> Option<Result<(EventId, ServerEvent), ReplayError>> {
        if let Some(warning) = self.warning.take() {
            return Some(Ok(warning));
        }
        loop {
            while let Some(entry) = self.buffer.pop_front() {
                if let Some(event) = self.convert(&entry) {
                    return Some(Ok(event));
                }
            }
            match self.refill().await {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

impl RedisMcpEvents {
    pub fn new(
        client: RedisClient,
        keys: KeySpace,
        config: McpRedisConfig,
        tag_key: [u8; 32],
    ) -> RedisMcpEvents {
        RedisMcpEvents {
            client,
            keys: McpKeys(keys),
            config,
            tag_key,
            scripts: Arc::new(EventScripts {
                append: Script::new(include_str!("lua/mcp_append.lua")),
                bind: Script::new(include_str!("lua/mcp_bind.lua")),
                epoch: Script::new(include_str!("lua/mcp_epoch.lua")),
            }),
            metrics: Arc::new(litellm_ports::telemetry::NoopMcpMetrics),
        }
    }

    /// Counts the replays that could not return what a client missed.
    pub fn with_metrics(
        mut self,
        metrics: Arc<dyn litellm_ports::telemetry::McpMetrics>,
    ) -> RedisMcpEvents {
        self.metrics = metrics;
        self
    }

    async fn session_epoch(&self, sid: &SessionId) -> Result<Option<u64>, McpStoreError> {
        let slot = self.keys.slot(sid);
        match self
            .client
            .eval(&self.scripts.epoch, &[slot.rec], &[])
            .await?
        {
            Value::Nil => Ok(None),
            value => text(&value)
                .and_then(|raw| raw.parse().ok())
                .map(Some)
                .ok_or_else(invalid_reply),
        }
    }

    async fn is_bound(&self, sid: &SessionId, stream_id: &str) -> Result<bool, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .client
            .eval(
                &self.scripts.bind,
                &[slot.rec, slot.bind],
                &[b"has".to_vec(), stream_id.as_bytes().to_vec()],
            )
            .await?;
        Ok(matches!(reply, Value::Int(1)))
    }

    async fn open_replay(
        &self,
        sid: &SessionId,
        last_event_id: &str,
    ) -> Result<ReplayCursor, ReplayError> {
        let tag = SessionTag::of(sid.as_str(), &self.tag_key);
        let id = event_id::decode(last_event_id).map_err(|_| ReplayError::ForeignOrUnbound)?;
        if !event_id::belongs_to(&id, tag) {
            return Err(ReplayError::ForeignOrUnbound);
        }
        let unavailable = |_| ReplayError::Unavailable;
        if self
            .session_epoch(sid)
            .await
            .map_err(unavailable)?
            .is_none()
        {
            return Err(ReplayError::ForeignOrUnbound);
        }
        let ev_key = self.keys.slot(sid).ev;
        let entry = self
            .client
            .xrange_one(&ev_key, &id.stream_seq)
            .await
            .map_err(|_| ReplayError::Unavailable)?;
        let (stream_filter, after, warning) = match entry {
            Some(entry) => {
                let stream = entry
                    .fields
                    .iter()
                    .find(|(name, _)| name == "st")
                    .and_then(|(_, value)| String::from_utf8(value.clone()).ok())
                    .ok_or(ReplayError::ForeignOrUnbound)?;
                if !self.is_bound(sid, &stream).await.map_err(unavailable)? {
                    return Err(ReplayError::ForeignOrUnbound);
                }
                (Some(stream), Some(id.stream_seq.clone()), None)
            }
            None => {
                self.metrics.replay_gap();
                (
                    None,
                    None,
                    Some((
                        id.clone(),
                        ServerEvent {
                            method: "notifications/message".to_owned(),
                            params: json!({
                                "level": "warning",
                                "logger": LOGGER_NAME,
                                "data": REPLAY_WINDOW_WARNING,
                            }),
                        },
                    )),
                )
            }
        };
        Ok(ReplayCursor {
            events: self.clone(),
            sid: sid.clone(),
            tag,
            ev_key,
            stream_filter,
            after,
            warning,
            buffer: VecDeque::new(),
            tailing: false,
            reader: None,
        })
    }
}

impl McpEventBus for RedisMcpEvents {
    async fn append(
        &self,
        sid: &SessionId,
        stream_id: &str,
        event: &ServerEvent,
    ) -> Result<EventId, McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .client
            .eval(
                &self.scripts.append,
                &[slot.rec, slot.ev],
                &[
                    self.config.max_stream_len.to_string().into_bytes(),
                    millis(self.config.replay_window).to_string().into_bytes(),
                    stream_id.as_bytes().to_vec(),
                    event.method.as_bytes().to_vec(),
                    event.params.to_string().into_bytes(),
                ],
            )
            .await?;
        let Value::Array(parts) = reply else {
            return Err(McpStoreError::Fenced);
        };
        let [epoch, id, owner] = parts.as_slice() else {
            return Err(invalid_reply());
        };
        let epoch = text(epoch)
            .and_then(|raw| raw.parse::<u64>().ok())
            .ok_or_else(invalid_reply)?;
        let stream_seq = text(id).ok_or_else(invalid_reply)?;
        if let Some(owner) = text(owner).and_then(|raw| instance_of(&raw))
            && self
                .publish_instance(&owner, &InstanceMsg::NewEvents(sid.clone()))
                .await
                .is_err()
        {
            tracing::warn!(sid = %short(sid), "new-events notice could not be published");
        }
        Ok(EventId {
            epoch,
            stream_seq,
            session_tag: SessionTag::of(sid.as_str(), &self.tag_key),
        })
    }

    async fn replay_after(
        &self,
        sid: &SessionId,
        last_event_id: &str,
    ) -> Result<ReplayStream, ReplayError> {
        let cursor = self.open_replay(sid, last_event_id).await?;
        let stream = futures_util::stream::unfold(Some(cursor), |state| async move {
            let mut cursor = state?;
            match cursor.next_event().await {
                Some(Ok(event)) => Some((Ok(event), Some(cursor))),
                Some(Err(error)) => Some((Err(error), None)),
                None => None,
            }
        });
        Ok(Box::pin(stream))
    }

    async fn bind_stream(&self, stream_id: &str, sid: &SessionId) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .client
            .eval(
                &self.scripts.bind,
                &[slot.rec, slot.bind],
                &[
                    b"add".to_vec(),
                    stream_id.as_bytes().to_vec(),
                    millis(self.config.replay_window).to_string().into_bytes(),
                ],
            )
            .await?;
        match reply {
            Value::Int(1) => Ok(()),
            Value::Nil => Err(McpStoreError::Fenced),
            _ => Err(invalid_reply()),
        }
    }

    async fn publish_instance(
        &self,
        instance: &InstanceId,
        msg: &InstanceMsg,
    ) -> Result<(), McpStoreError> {
        Ok(self
            .client
            .publish(&self.keys.instance_channel(instance), &encode_msg(msg))
            .await?)
    }

    async fn subscribe_instance(
        &self,
        instance: &InstanceId,
    ) -> Result<InstanceStream, McpStoreError> {
        let messages = self
            .client
            .subscribe(&self.keys.instance_channel(instance))
            .await?;
        Ok(Box::pin(messages.filter_map(|raw| async move {
            let decoded = decode_msg(&raw);
            if decoded.is_none() {
                tracing::warn!("undecodable instance message dropped");
            }
            decoded
        })))
    }
}

/// The most a session's subscription set keeps after the last change to it; the set is also gone
/// with the session, because it is only ever read while the session record exists.
const SUBSCRIPTION_TTL: Duration = Duration::from_secs(24 * 60 * 60);

fn subscription_member(server: McpServerId, uri: &str) -> Vec<u8> {
    format!("{server}|{uri}").into_bytes()
}

fn subscription_of(raw: &Value) -> Option<(McpServerId, String)> {
    let text = String::from_utf8(bytes(raw)?).ok()?;
    let (server, uri) = text.split_once('|')?;
    Some((McpServerId::from_str(server).ok()?, uri.to_owned()))
}

impl McpSubscriptions for RedisMcpSessions {
    async fn add(
        &self,
        sid: &SessionId,
        server: McpServerId,
        uri: &str,
    ) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        let reply = self
            .run(
                &self.scripts.sub_add,
                &[slot.rec, slot.subs],
                &[
                    subscription_member(server, uri),
                    millis(SUBSCRIPTION_TTL).to_string().into_bytes(),
                ],
            )
            .await?;
        match reply {
            Value::Int(1) => Ok(()),
            Value::Int(0) => Err(McpStoreError::Fenced),
            _ => Err(invalid_reply()),
        }
    }

    async fn remove(
        &self,
        sid: &SessionId,
        server: McpServerId,
        uri: &str,
    ) -> Result<(), McpStoreError> {
        let slot = self.keys.slot(sid);
        self.run(
            &self.scripts.sub_remove,
            &[slot.rec, slot.subs],
            &[subscription_member(server, uri)],
        )
        .await
        .map(drop)
    }

    async fn list(&self, sid: &SessionId) -> Result<Vec<(McpServerId, String)>, McpStoreError> {
        let slot = self.keys.slot(sid);
        match self
            .run(&self.scripts.sub_list, &[slot.rec, slot.subs], &[])
            .await?
        {
            Value::Array(members) => members
                .iter()
                .map(|member| subscription_of(member).ok_or_else(invalid_reply))
                .collect(),
            _ => Err(invalid_reply()),
        }
    }
}
