# ADR 008: MCP session resumption uses rmcp 3.8.0's session and event stores, behind a gateway-owned `SessionManager` wrapper

Status: Accepted (P7 closeout update below; two verification items remain open and are named there; the 2026-12-05 update at the end closes one of them)

## Context

Design §14 ADR-019 (MCP session metadata in Redis, SSE streams sent by the owning instance and handed over across instances), design §8.10.5 (session record `lgw:mcp:sess:{sid}`, event stream `lgw:mcp:ev:{sid}`, `stream_owner`/`stream_epoch` CAS, `Last-Event-ID` replay window, pending-response forwarding), and design §15 (risk row "`rmcp` 对 Redis 会话恢复的接口支持不足", mitigation: a custom `SessionManager` in `infra-mcp`, validated by a prototype in the first phase). Phase P0-R task R4. The decision is consumed by `infra-mcp` and the downstream MCP routes in phase P7. No code in the workspace implements it yet

The design assumed that `rmcp` offers a "session restore interface" (§8.10.5, request handling) without naming it. This ADR names the extension points, records what a two-instance prototype showed, and decides what `infra-mcp` must build on top of them

All facts were retrieved on 2026-11-01. `cargo search rmcp` returned `rmcp = "3.8.0"` as the newest stable release; the source read is the published crate in `~/.cargo/registry/src/index.crates.io-*/rmcp-3.8.0/`. Line numbers below refer to that crate. Statements about behavior are either read from that source or observed in the prototype, and say which

### Extension points in rmcp 3.8.0

Features needed: `server`, `transport-streamable-http-server` (which enables `transport-streamable-http-server-session`)

`rmcp::transport::streamable_http_server::session::SessionManager` (`src/transport/streamable_http_server/session.rs:90-174`):

```rust
pub trait SessionManager: Send + Sync + 'static {
    type Error: std::error::Error + Send + 'static;
    type Transport: crate::transport::Transport<RoleServer>;
    fn create_session(&self) -> impl Future<Output = Result<(SessionId, Self::Transport), Self::Error>> + Send;
    fn initialize_session(&self, id: &SessionId, message: ClientJsonRpcMessage)
        -> impl Future<Output = Result<ServerJsonRpcMessage, Self::Error>> + Send;
    fn has_session(&self, id: &SessionId) -> impl Future<Output = Result<bool, Self::Error>> + Send;
    fn close_session(&self, id: &SessionId) -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn create_stream(&self, id: &SessionId, message: ClientJsonRpcMessage)
        -> impl Future<Output = Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, Self::Error>> + Send;
    fn accept_message(&self, id: &SessionId, message: ClientJsonRpcMessage)
        -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn create_standalone_stream(&self, id: &SessionId)
        -> impl Future<Output = Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, Self::Error>> + Send;
    fn resume(&self, id: &SessionId, last_event_id: String)
        -> impl Future<Output = Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, Self::Error>> + Send;
    // default: Ok(RestoreOutcome::NotSupported)
    fn restore_session(&self, _id: SessionId)
        -> impl Future<Output = Result<RestoreOutcome<Self::Transport>, Self::Error>> + Send;
    // default: None
    fn event_store(&self) -> Option<Arc<dyn EventStore>>;
}
pub enum RestoreOutcome<T> { Restored(T), AlreadyPresent, NotSupported } // #[non_exhaustive]
pub struct SessionRestoreMarker { pub id: SessionId }                   // #[non_exhaustive]
```

`session::SessionStore` and `session::SessionState` (`session/store.rs:60-126`):

```rust
#[async_trait::async_trait]
pub trait SessionStore: Send + Sync + 'static {
    async fn load(&self, session_id: &str) -> Result<Option<SessionState>, SessionStoreError>;
    async fn store(&self, session_id: &str, state: &SessionState) -> Result<(), SessionStoreError>;
    async fn delete(&self, session_id: &str) -> Result<(), SessionStoreError>;
}
#[non_exhaustive] #[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SessionState { pub initialize_params: InitializeRequestParams } // SessionState::new(params)
pub type SessionStoreError = Box<dyn std::error::Error + Send + Sync + 'static>;
```

`session::EventStore` (`session/store.rs:21-52`):

```rust
#[async_trait::async_trait]
pub trait EventStore: Send + Sync + 'static {
    async fn store_event(&self, stream_id: &str, event: &ServerSseMessage) -> Result<EventId, EventStoreError>;
    async fn replay_events_after(&self, last_event_id: &str) -> Result<EventStream, EventStoreError>;
}
pub type EventId = String;
pub type EventStream = Pin<Box<dyn Stream<Item = ServerSseMessage> + Send + Sync + 'static>>;
```

Wiring: `StreamableHttpServerConfig::session_store: Option<Arc<dyn SessionStore>>` (`tower.rs:154`; the struct is `#[non_exhaustive]`, so the field is set on a `Default::default()` value), `LocalSessionManager::with_event_store(Arc<dyn EventStore>)` (`session/local.rs:41`), and `StreamableHttpService::new(service_factory, Arc<M: SessionManager>, config)` (`tower.rs:1413`)

How the service uses them, read from source:

- After a successful `initialize`, `handle_post` calls `SessionStore::store` with the client's `initialize` params. A store error is only logged at `warn` and the client still receives the session id (`tower.rs:2183-2196`)
- A POST or GET with an `Mcp-Session-Id` that `has_session` does not know calls `try_restore_from_store` (`tower.rs:1655-1804`): `SessionStore::load`; `None` gives 404; otherwise `SessionManager::restore_session`, then a replayed `initialize` (JSON-RPC id 0) and `notifications/initialized` are pushed into the new worker, each carrying the current request's `http::request::Parts` and a `SessionRestoreMarker`. Concurrent restores of one id on one instance are serialized through a `watch` channel
- A GET with `Last-Event-ID` calls `SessionManager::resume` and returns only the stream it yields; if `resume` fails, the response is 200 with an empty, closed stream (`tower.rs:1925-1958`)
- `LocalSessionManager::resume`, when an event store is set, returns `EventStore::replay_events_after(last_event_id)` and ignores the session id argument (`session/local.rs:132-145`)
- Standalone (GET) events are stored under stream id `{session_id}:common`; each POST response stream uses a random UUID stream id with no session id in it (`session/local.rs:269`, `local.rs:497-509`)
- When a session worker ends, for example on the `SessionConfig::keep_alive` idle timeout (default 5 minutes), the service calls `close_session` but not `SessionStore::delete`; only an HTTP DELETE deletes the store entry (`tower.rs:1637-1642`, `tower.rs:2381-2386`)
- For a request negotiated at `2026-07-28` (sessions removed by SEP-2567), a GET with `Last-Event-ID` and no session goes straight to `EventStore::replay_events_after` (`tower.rs:1866-1891`)

## Decision

### Prototype and results

Neither Redis nor Docker is installed on the machine, and the plan forbids installing them, so Redis was replaced by in-process implementations of `SessionStore` (a `HashMap<String, SessionState>`) and `EventStore` (an append-only `Vec` with global ids `ev-N`, replay filtered to the stream of the given id, modeled on the crate's own `tests/test_streamable_http_event_store.rs`). Instances A, B and C are three `StreamableHttpService<_, LocalSessionManager>` values, each with its own `LocalSessionManager`, served by axum on three ephemeral ports in one tokio process and sharing only the two stores. A client sends raw HTTP with `MCP-Protocol-Version: 2025-06-18`. "Stopping" A cancels its cancellation token and joins its server task; the port then refuses connections. This is a graceful stop, not a process kill

The prototype lived outside the repository (`rmcp = "=3.8.0"`, axum 0.8, `[profile.release-fast]` with `codegen-units = 16`, `lto = false`) and was deleted after this ADR was written. Commands: `cargo check --profile release-fast`, one `cargo build --profile release-fast`, `cargo tree -p rmcp --depth 0` (printed `rmcp v3.8.0`), and one run of the binary. Results, quoted from that run:

| # | Step | Observed |
|---|---|---|
| S1 | A: `initialize`, GET standalone stream, `tools/call emit` (spawns 3 `notifications/tools/list_changed`) | `initialize` → 200 with `Mcp-Session-Id`; `[store] store(<sid>) protocol=2025-06-18`. The GET stream delivered the 3 notifications as `id: ev-2`, `ev-3`, `ev-4`, stored under stream `<sid>:common` |
| S2 | Stop A | Request to A → connect error |
| S3 | B: POST `tools/call whoami` with A's `Mcp-Session-Id` | `[store] load(<sid>) -> Some`; handler `initialize` ran on B with `restore_marker=true http_parts=true`; response 200, `served-by=B peer_protocol=2025-06-18`. Session lookup, transparent restore, and request handling work, and the negotiated protocol version survives |
| S4 | B: GET with `Last-Event-ID: ev-2` | 200; replayed `ev-3`, `ev-4` exactly, then `<<stream closed by server>>`. Replay works across instances; the resumed stream does not continue with live events |
| S5 | B: GET without `Last-Event-ID`, then `emit` on B | 200; live `ev-9`, `ev-10`, `ev-11` on B's new standalone stream, stored under the same `<sid>:common` |
| S6 | B: POST with an unknown session id | `load(does-not-exist) -> None`, 404 `Not Found: Session not found` |
| S7 | B: new session S2, GET with S2's `Mcp-Session-Id` and `Last-Event-ID: ev-2` (an event of S1) | 200; S2 received S1's `ev-3`, `ev-4`, `ev-9`, `ev-10`, `ev-11`. **Events of one session are served to another session** |
| S8 | Start C while B still holds S1; POST `whoami` with S1's id to C, then to B | Both 200: `served-by=C` and `served-by=B`; `total restores = 2`. **Two live workers serve one session at once**; rmcp has no ownership check across instances. POSTs on two instances are allowed by design §8.10.5; the defect is that nothing would stop two instances from holding the session's GET/resume stream, so the P7 assertion for S8 is made on GET/resume streams |

What works with rmcp's own extension points: session lookup through `SessionStore` (S3, S6), rebuilding the session from the stored `initialize` params with the current request's HTTP parts visible to the handler (S3), and replay after `Last-Event-ID` from a shared `EventStore` on another instance (S4)

What rmcp does not provide or prevents:

1. **Session isolation on resume** (S7). `LocalSessionManager::resume` ignores the session id, and `EventStore::replay_events_after` receives no session id. POST response streams have UUID stream ids that the event store cannot tie to a session
2. **Live continuation after resume** (S4). `handle_get` returns only the `resume` stream. If the event store returns a finite replay, the client's next reconnect replays nothing and live events are never delivered through the resumed GET. Live delivery after a resume therefore requires a replay stream that keeps tailing the log
3. **Single stream owner across instances** (S8). Every instance that receives a request for a stored session restores its own worker. The `stream_owner`/`stream_epoch` CAS and `revoke` of §8.10.5 do not exist in rmcp
4. **Fail-closed persistence**. A failed `SessionStore::store` after `initialize` is only logged, so a client can hold a session that no other instance can restore
5. **Gateway session fields**. `SessionState` holds only `initialize_params` and is `#[non_exhaustive]`, so `owner_fp`, `principal_ref`, `scope`, `upstream`, `stream_owner`, `in_flight`, `state` (tombstone) cannot travel through it; restore performs no owner check
6. **Cross-instance client responses**. A JSON-RPC response from the client (for example an elicitation result) that lands on an instance whose worker did not send the request has nothing to match; rmcp's crate docs (`session.rs:81-89`) also say that a manager that serializes messages between processes loses the SEP-2260 `OriginatingRequestId` association
7. **Replay-window and replay-error semantics**. If `replay_events_after` fails, the client receives an empty 200 (`tower.rs:1925-1958`): neither the §8.10.5 "full window plus a `warning` message" nor an error. A silent empty stream hides a store outage or a rejected event id from the client
8. **Stateless replay authorization**. For `2026-07-28` requests rmcp replays by event id alone, with no session to check

### Decision: (b) `infra-mcp` implements a custom `SessionManager`, built on rmcp's stores

rmcp's extension points are necessary but not sufficient: with a Redis-backed `SessionStore` and `EventStore` alone, items 1–3 above are a cross-session data leak and a split-brain on the stream, which design §8.10.5 forbids. The P0-R evidence was partial (no real Redis, no process kill); the P7 results are in the closeout update at the end of this file. `infra-mcp` builds:

1. **`RedisSessionStore: rmcp::…::session::SessionStore`**. Stores the serialized `SessionState` as one field (`init`) of the existing hash `lgw:mcp:sess:{sid}`; `load` returns `None` for a missing or `terminated` record, so a tombstone gives 404; `delete` writes the tombstone instead of deleting. Other record fields are written by the gateway, not through this trait
2. **`RedisEventStore: rmcp::…::session::EventStore`**. `XADD` to `lgw:mcp:ev:{sid}` with `MAXLEN ~ N` and key TTL equal to the replay window. Event id = `{stream_epoch}-{redis_stream_id}` plus a session-bound tag, so the session can be recovered from the id. Request streams (UUID stream ids) need a `stream_id → sid` mapping recorded by item 3. `replay_events_after` returns a stream that replays and then keeps tailing (`XREAD BLOCK`) until the stream is revoked or the client disconnects; an id outside the window returns the whole window prefixed by a synthesized `notifications/message` (level `warning`). A failure inside the replay or tail after the response has started yields one explicit error event (`notifications/message`, level `error`) and then closes the stream
3. **`GatewaySessionManager: rmcp::…::session::SessionManager`**, delegating the in-memory worker to `LocalSessionManager` (configured `with_event_store`, `SessionConfig::keep_alive` aligned with the idle timeout) and adding:
   - `initialize_session`: persist the record before returning, and return an error on failure, so persistence fails closed (item 4)
   - `create_stream`, `create_standalone_stream`: record the stream's session in Redis from the first event id (item 1); for the standalone stream, take ownership by the §8.10.5 Lua CAS on `stream_epoch`, and close the stream when a `revoke` arrives on `lgw:mcp:inst:{instance_id}` (item 3)
   - `resume(id, last_event_id)`: reject an event id whose session is not `id` (item 1), take stream ownership by CAS, then return the tailing replay (item 2). Because rmcp turns a `resume` error into an empty 200 (item 7), the checks that can fail (event-id ownership, event store reachable) also run in the axum layer of item 4 before rmcp is called
   - `restore_session`: delegate to `LocalSessionManager` and register the instance on the record
   - `accept_message`: route a client JSON-RPC response through `lgw:mcp:pending:{sid}:{rpc_id}` and the instance channel when the waiting worker is elsewhere; drop it with 404 semantics when the waiter is gone (item 6)
   - `close_session`: release ownership and in-flight leases; the record's idle TTL, not the in-memory close, ends the session
4. **An axum layer in front of `StreamableHttpService`**: owner fingerprint check (`foreign_session` 404), tombstone check, TTL refresh on each request, the per-owner session cap, and authorization of `Last-Event-ID` on the stateless `2026-07-28` path (items 5, 8). For every GET with `Last-Event-ID` it validates the event id's session and principal and opens the replay before delegating: a foreign or unbound id returns 404 `foreign_session`, an event-store error returns 503; it never lets rmcp answer with an empty 200 (item 7, design §8.10.5)
5. **Handler restore rule**: the gateway `ServerHandler::initialize` treats a request carrying `SessionRestoreMarker` as a restore. It re-reads the principal and `upstream` map from the record and must not create new upstream sessions or send client-visible side effects

The pinned version is `rmcp = "=3.8.0"`. Design §8.10.3 ("`rmcp` 版本固定（官方为 `=3.4.1`）") is stale and is to be corrected by the P0-R integration task. An upgrade still requires the §11 MCP interop matrix and a rerun of the P7 tests below, because `SessionManager` and `SessionState` are the surfaces this decision depends on

### P7 follow-up tests

1. Real Redis (single node and cluster with hash-tagged keys): S1–S8 against `RedisSessionStore`, `RedisEventStore` and `GatewaySessionManager`. S7 is expected to be rejected with an error response (404 `foreign_session`, no events), not a silent empty 200. S8 is asserted on streams: with the session's GET stream held on one instance, a GET or a `Last-Event-ID` resume for the same session on another instance leaves exactly one stream owner. POSTs to two instances both succeeding is expected and is not a failure
2. Instance killed with SIGKILL while its GET stream and an in-flight POST stream are open: the client reconnects to another instance with `Last-Event-ID`, receives every event after it, then live events, without duplicates; `in_flight` leases expire
3. SIGTERM drain: the owner writes `retry` and closes; the reconnect lands elsewhere and replays
4. Concurrent restore of one session on two instances (the cross-instance form of S8): exactly one stream owner after the CAS; the loser's stream is closed by `revoke`
5. `Last-Event-ID` outside the replay window: whole window plus one `warning`
6. Elicitation started on instance A, client response POSTed to instance B: forwarded to A; A gone → 404 and dropped
7. Redis unavailable at `initialize`: the request fails, no session id is returned
8. `2026-07-28` stateless GET with another principal's event id: rejected
9. Idle worker closed by `keep_alive` on one instance, next request on the same instance: restored from Redis, `initialize` side effects not repeated
10. Event store failure during replay (Redis error injected before and after the response starts): the client receives 503 before the stream opens, or one explicit error event before the stream closes; never an empty 200 stream

## Alternatives Considered

**(a) rmcp's extension points with Redis-backed `SessionStore` and `EventStore` only, using `LocalSessionManager` unchanged**. Rejected: the prototype showed a cross-session event leak (S7) and two concurrent workers per session (S8), and a finite replay never resumes live delivery (S4). None of this can be fixed inside the two store traits, because they see neither the session of a request stream nor the request

**A full `SessionManager` that replaces `LocalSessionManager`, including its own worker**. Rejected for now: the local worker (request routing, SEP-2260 association, priming events, shadow streams) is a large part of rmcp that would have to be rewritten and kept in step with the protocol. Delegation keeps it and adds only the cross-instance rules. Revisit if a later rmcp release changes `LocalSessionManager` in a way the wrapper cannot follow

**Sticky routing at the load balancer, with no cross-instance restore**. Rejected by design §8.10.1 decision 3: any instance must serve any session

## Consequences

Benefits:

- Session lookup, transparent `initialize` replay, and `Last-Event-ID` replay come from rmcp and were observed working across instances
- The gateway owns only the rules rmcp lacks (isolation, stream ownership, fail-closed persistence, response forwarding, authorization), all in `infra-mcp` and one axum layer

Costs:

- `GatewaySessionManager` depends on `LocalSessionManager` behavior that is read from source, not documented as stable (`resume` ignoring the session id, `{sid}:common` stream ids, `close_session` not deleting the store entry); an rmcp upgrade must re-check each of these
- Each request stream adds one Redis write for the `stream_id → sid` mapping, and each standalone or resumed GET holds one blocking Redis read
- Real-Redis behavior and an instance kill during a stream were not validated in P0-R; they were P7 tests 1 and 2, and their P7 status is in the closeout update below

## P7 closeout update (2026-12-02, plan Task 43)

The decision stands as written. The **[设计方决定]** marker is removed from the decision because the rules above are implemented and exercised against a real Redis (tests below). Two verification items are still open and the decision is reopened if either fails: the multi-process kill and drain tests (2 and 3) and the Redis Cluster half of test 1. Both are written on the unmerged branch `feature/mcp-interop-tests` (commit `22fde9a734`, plan Tasks 41 and 42) and count only after it merges and passes.

### Names as built (plan decision D15)

The ADR text above uses `RedisSessionStore` and `RedisEventStore`. `infra_redis::RedisSessionStore` already exists (P6, UI sessions), and a type name may exist once, so the built names are:

| In this ADR | Built |
|---|---|
| `RedisSessionStore` (rmcp `SessionStore`) | `infra_mcp::GatewaySessionStore<B>` over `ports::mcp::McpSessionStore`, implemented by `infra_redis::RedisMcpSessions` |
| `RedisEventStore` (rmcp `EventStore`) | `infra_mcp::GatewayEventStore<B>` over `ports::mcp::McpEventBus`, implemented by `infra_redis::RedisMcpEvents` |
| `GatewaySessionManager` | unchanged name, `infra_mcp::manager` |
| axum layer (item 4) | `infra_mcp::ownership`, wrapped around `api_http::mcp::router` by the server assembly (D13); `api-http` does not depend on `ports` or infra |

Other deviations from the text above, all recorded as rulings in the P7 plan: `GatewayEventStore` serves one session (`SessionScope`) because rmcp's `EventStore` methods carry no session id, so `GatewaySessionManager` keeps one `LocalSessionManager` and one scoped store per session and the "first event registers `stream_id -> sid`" mapping is not needed (E-T15-1); `McpSessionStore` gained `load_init` and `replace_init` (E-T15-1); the ownership layer itself serves every GET with `Last-Event-ID`, `event_store()` returns `None`, and `Last-Event-ID: 0` (rmcp's priming id) is treated as no event (E-P7T16-1, E-P7T16-2); responses to server requests are routed by the ownership layer, not by `accept_message` (E-P7T16-3); Redis keys carry hash tags per slot class, `lgw:mcp:{s:<sid>}:rec` for everything of one session, with Lua only inside one tag (D3, design §8.10.5); instance messages use classic `PUBLISH` and `subscribe` on `mcp:{i:<instance>}:ch` because redis-rs 1.8.1 has no `ssubscribe` (E-T9-2); the per-owner limit is "eventually at most 100 plus the concurrency window" because owner index and global index are advisory and the session record is the fact (D3, `[设计方决定]`, design §8.10.5); a security fix covers escaped and batched `initialize` and the cap inside `initialize_session` (commit `e67687532c`).

### Follow-up test results

Tests live in `tests/test_suite/suite/infra_mcp/sessions.rs`, run on a real Redis with several `GatewaySessionManager` instances in one process, each on its own port (plan decision D4, the P0-R prototype topology).

| # | Test | Status |
|---|---|---|
| 1 (single node) | `s1_to_s6_cross_instance_restore_and_replay`, `foreign_event_id_is_rejected_not_empty_200` (S7), `get_resume_stream_has_exactly_one_owner_across_instances` (S8) | covered (`6b8bc1278d`, `e67687532c`) |
| 1 (cluster) | `s1_to_s8_on_redis_cluster`, plus `infra_redis::mcp::cluster_*` for the Lua scripts | skipped without `LITELLM_TEST_REDIS_CLUSTER_URLS` (live register G7, section 47). **Open** |
| 2 | `infra_mcp::fault_injection::sigkill_owner_then_resume_elsewhere` (plan Task 42, real processes) | written on `feature/mcp-interop-tests` commit `22fde9a734`, which is in the merged tree (`989c3bd317`; the case is at `tests/test_suite/suite/infra_mcp/fault_injection.rs:319`, real `litellm-server` processes). **Not yet run on the merged tree** (2026-12-02: nothing has been built or tested there): counts as covered only after the case passes |
| 3 | `infra_mcp::fault_injection::sigterm_drain_writes_retry_and_replays` (Task 42) | written in the same commit `22fde9a734` (UNMERGED). The SIGTERM drain code itself is merged (E-ASM-40b). Same condition as test 2 |
| 4 | `concurrent_restore_leaves_one_stream_owner` | covered in process |
| 5 | `resume_outside_window_replays_whole_window_with_warning` | covered |
| 6 | `elicitation_response_on_other_instance_is_forwarded` | covered |
| 7 | `initialize_fails_closed_when_redis_is_down` | covered |
| 8 | `stateless_get_with_foreign_event_id_is_rejected` | covered |
| 9 | `keep_alive_close_then_restore_without_repeating_initialize_side_effects` | covered |
| 10 | `replay_store_failure_is_503_or_error_event_never_empty_200` | covered |

The in-process form of tests 2 and 3 cannot show real process death or a real SIGTERM, which is why they are tracked separately (plan decision D4). The protocol-version by transport interoperability matrix (plan Task 41, design §11) that an rmcp upgrade must pass is `mcp_interop` in the same commit `22fde9a734` (UNMERGED); a production fix for the invalid protocol cells is in progress on that branch, so the matrix is not a passing result yet.

### rmcp pin

`rmcp = "=3.8.0"` as recorded here. Features in use (decision D8): `server`, `client`, `transport-streamable-http-server`, `transport-streamable-http-client`, `elicitation`. `auth`, `reqwest`, `transport-streamable-http-client-reqwest` and `transport-child-process` are off. The upstream HTTP side goes through our own `StreamableHttpClient` implementation on `infra-http`. The three source behaviors this ADR depends on (`resume` ignoring the session id, `{sid}:common` stream ids, `close_session` not deleting the store entry) were re-read against rmcp 3.8.0 at the P7 entry check (plan "P7 入口核对总结"), by ADR text only, not line by line; every rmcp upgrade re-checks them.

## Update (2026-12-05, docs closeout)

The multi-process kill and drain tests (2 and 3) are merged and run on main: `infra_mcp::fault_injection::sigkill_owner_then_resume_elsewhere`, `infra_mcp::fault_injection::sigterm_drain_writes_retry_and_replays` and `infra_mcp::fault_injection::sigkill_with_a_priced_call_in_flight_settles_once`. The "unmerged branch" wording above is superseded. The one open item is the Redis Cluster half of test 1: `infra_mcp::fault_injection::adr008_s1_to_s8_on_redis_cluster` returns early when no cluster is configured, so it is recorded as live debt and the decision is reopened if it fails there.
