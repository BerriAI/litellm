//! The WebSocket passthrough over the real ledger, PostgreSQL, Redis and the pooled egress (plan
//! P4 Task 26; design §8.18.1 Session form, §8.18.3 B table, §8.18.9).
//!
//! D2 exception (plan Global Constraints): the upstream is a local WebSocket server that records
//! the handshake and the frames it received and sends what the test says. The provider event
//! shapes are "doc example from memory, not verified against source, not recorded" (OpenAI
//! Realtime `response.created` and `response.done`, Deepgram `Results` and `Metadata`; live
//! register, section 11). The price of a window is compared with what the domain's `apply` makes
//! of the same usage under the same catalog entry, so no vendor price is written into a test.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use litellm_app::error::AppError;
use litellm_app::passthrough::{
    OpenSocket, PassthroughSockets, PassthroughTarget, SocketCaller, SocketClient, SocketConfig,
    SocketEnd, SocketMessage, SocketParts, SocketSummary, SocketUpgrade, UsageSpec,
};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CredentialId, RequestId};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::passthrough::route::HttpMethod::Get;
use litellm_domain::passthrough::usage::Handler;
use litellm_domain::session::limits::LimitHit;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::passthrough_socket::HttpPassthroughSocket;
use litellm_infra_http::{SystemResolver, UrlPolicy};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::ids::to_uuid;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{
    Callback, ErrorResponse, Request, Response,
};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::{CLIENT_KEY, SECRET, World, draft, world, world_with};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::Rig;
use crate::app::session::{response_created, response_done, text_usage};
use crate::support::bounded;

pub(crate) struct Handshake {
    pub(crate) target: String,
    pub(crate) headers: Vec<(String, String)>,
}

impl Handshake {
    pub(crate) fn header(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

enum Command {
    Send(Message),
}

#[derive(Default)]
struct WsState {
    handshakes: Mutex<Vec<Handshake>>,
    received: Mutex<Vec<Message>>,
    connections: AtomicUsize,
    ready: AtomicUsize,
    closed: AtomicBool,
    live: Mutex<Option<mpsc::UnboundedSender<Command>>>,
    /// The senders of the earlier connections: a later connection takes `live` without closing
    /// them, so each stays open until its peer closes it.
    earlier: Mutex<Vec<mpsc::UnboundedSender<Command>>>,
    redirect: Mutex<Option<String>>,
}

/// A local WebSocket server that records every handshake and frame and sends on command.
pub(crate) struct WsUpstream {
    pub(crate) addr: SocketAddr,
    state: Arc<WsState>,
    task: JoinHandle<()>,
}

struct Capture(Arc<WsState>);

impl Callback for Capture {
    fn on_request(self, request: &Request, response: Response) -> Result<Response, ErrorResponse> {
        let capture = self.0;
        {
            capture
                .handshakes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Handshake {
                    target: request
                        .uri()
                        .path_and_query()
                        .map(ToString::to_string)
                        .unwrap_or_default(),
                    headers: request
                        .headers()
                        .iter()
                        .map(|(n, v)| (n.to_string(), v.to_str().unwrap_or_default().to_owned()))
                        .collect(),
                });
            let redirect = capture
                .redirect
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            match redirect {
                Some(location) => {
                    let mut refusal = ErrorResponse::new(None);
                    *refusal.status_mut() = tokio_tungstenite::tungstenite::http::StatusCode::FOUND;
                    refusal
                        .headers_mut()
                        .insert("location", location.parse().unwrap());
                    Err(refusal)
                }
                None => Ok(response),
            }
        }
    }
}

async fn serve_one(state: Arc<WsState>, stream: TcpStream) {
    state.connections.fetch_add(1, Ordering::SeqCst);
    state.closed.store(false, Ordering::SeqCst);
    let callback = Capture(Arc::clone(&state));
    let Ok(mut socket) = tokio_tungstenite::accept_hdr_async(stream, callback).await else {
        return;
    };
    let (commands, mut inbox) = mpsc::unbounded_channel();
    let replaced = state
        .live
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .replace(commands);
    if let Some(replaced) = replaced {
        state
            .earlier
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(replaced);
    }
    state.ready.fetch_add(1, Ordering::SeqCst);
    loop {
        tokio::select! {
            message = socket.next() => match message {
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                    state.closed.store(true, Ordering::SeqCst);
                    break;
                }
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(message)) => state
                    .received
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(message),
            },
            command = inbox.recv() => match command {
                Some(Command::Send(message)) => {
                    if socket.send(message).await.is_err() {
                        break;
                    }
                }
                None => break,
            },
        }
    }
}

impl WsUpstream {
    pub(crate) async fn start() -> WsUpstream {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(WsState::default());
        let accepting = Arc::clone(&state);
        let task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(serve_one(Arc::clone(&accepting), stream));
            }
        });
        WsUpstream { addr, state, task }
    }

    pub(crate) fn http_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub(crate) fn handshakes(&self) -> Vec<Handshake> {
        self.state
            .handshakes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|h| Handshake {
                target: h.target.clone(),
                headers: h.headers.clone(),
            })
            .collect()
    }

    pub(crate) fn connections(&self) -> usize {
        self.state.connections.load(Ordering::SeqCst)
    }

    pub(crate) async fn wait_closed(&self) -> bool {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !self.state.closed.load(Ordering::SeqCst) {
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        true
    }

    pub(crate) fn received(&self) -> Vec<Message> {
        self.state
            .received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) async fn received_at_least(&self, count: usize) -> Vec<Message> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let got = self.received();
            if got.len() >= count {
                return got;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the upstream received {got:?}, not {count} messages"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    pub(crate) fn redirect_to(&self, location: &str) {
        *self
            .state
            .redirect
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(location.to_owned());
    }

    async fn send(&self, message: Message) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while self.state.ready.load(Ordering::SeqCst)
            != self.state.connections.load(Ordering::SeqCst)
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the upstream never became ready"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let live = self
            .state
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        live.as_ref()
            .expect("the upstream has a connection")
            .send(Command::Send(message))
            .unwrap();
    }

    pub(crate) async fn send_text(&self, text: &str) {
        self.send(Message::Text(text.to_owned().into())).await;
    }

    pub(crate) async fn send_json(&self, value: &Value) {
        self.send_text(&value.to_string()).await;
    }
}

impl Drop for WsUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(crate) fn sockets_for(
    rig: &Rig,
    service: &Arc<litellm_app::passthrough::PassthroughService>,
    cfg: SocketConfig,
) -> Arc<PassthroughSockets> {
    let connector = HttpPassthroughSocket::new(
        Arc::new(SystemResolver),
        UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]),
        Duration::from_secs(5),
        false,
    )
    .unwrap();
    Arc::new(PassthroughSockets::new(SocketParts {
        service: Arc::clone(service),
        upstream: Arc::new(connector),
        audit: Arc::new(PgAuditSink::new(rig.pools())),
        cfg,
    }))
}

struct Client {
    to: Option<mpsc::Sender<SocketMessage>>,
    from: mpsc::Receiver<SocketMessage>,
}

impl Client {
    async fn send(&self, message: SocketMessage) {
        self.to
            .as_ref()
            .expect("the client is connected")
            .send(message)
            .await
            .unwrap();
    }

    async fn send_text(&self, text: &str) {
        self.send(SocketMessage::Text(text.to_owned())).await;
    }

    fn disconnect(&mut self) {
        self.to.take();
    }

    async fn next(&mut self) -> SocketMessage {
        tokio::time::timeout(Duration::from_secs(20), self.from.recv())
            .await
            .expect("a frame arrived in time")
            .expect("the gateway kept the socket open")
    }

    async fn next_json(&mut self) -> Value {
        match self.next().await {
            SocketMessage::Text(text) => serde_json::from_str(&text).unwrap(),
            other => panic!("a text frame was expected: {other:?}"),
        }
    }
}

struct Running {
    task: JoinHandle<SocketSummary>,
    request: RequestId,
    client: Client,
}

impl Running {
    async fn finished(&mut self) -> SocketSummary {
        tokio::time::timeout(Duration::from_secs(20), &mut self.task)
            .await
            .expect("the session ended in time")
            .expect("the session task did not panic")
    }
}

#[derive(Debug, Clone)]
struct Row {
    part: i64,
    state: String,
    basis: Option<String>,
    amount: Option<Decimal>,
    evidence: Option<Value>,
}

impl Row {
    fn settled_as(&self, basis: &str) -> bool {
        self.state == "settled" && self.basis.as_deref() == Some(basis)
    }
}

async fn rows(w: &World, request: RequestId) -> Vec<Row> {
    sqlx::query!(
        r#"SELECT id, part_index, state, settlement_basis, settled_amount, evidence,
                      xmin::text::bigint AS "writer!"
                 FROM billing_operations WHERE request_id = $1 ORDER BY part_index"#,
        to_uuid(request.ulid())
    )
    .fetch_all(w.rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| Row {
        part: row.part_index,
        state: row.state,
        basis: row.settlement_basis,
        amount: row.settled_amount,
        evidence: row.evidence,
    })
    .collect()
}

async fn until(
    w: &World,
    request: RequestId,
    what: &str,
    done: impl Fn(&[Row]) -> bool,
) -> Vec<Row> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let found = rows(w, request).await;
        if done(&found) {
            return found;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}: {found:?}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

async fn ledger_rows(w: &World) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(w.rig.pg())
        .await
        .unwrap()
}

async fn audit_rows(w: &World, request: RequestId) -> Vec<(String, String, Value)> {
    sqlx::query!(
        r#"SELECT action, target_kind, details FROM audit_log WHERE target_id = $1"#,
        request.to_string()
    )
    .fetch_all(w.rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.action, row.target_kind, row.details))
    .collect()
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

struct Harness {
    w: World,
    ws: WsUpstream,
}

async fn harness(case: &str) -> Harness {
    Harness {
        w: world(case).await,
        ws: WsUpstream::start().await,
    }
}

impl Harness {
    fn sockets(&self, edit: impl FnOnce(&mut SocketConfig)) -> Arc<PassthroughSockets> {
        let mut cfg = SocketConfig::default();
        edit(&mut cfg);
        sockets_for(&self.w.rig, &self.w.service, cfg)
    }

    /// An endpoint of the registry whose target is the local WebSocket server, with `edit`
    /// applied: the way a built-in provider route is shaped until the server wires them.
    async fn endpoint(
        &self,
        path: &str,
        max: Option<&str>,
        edit: impl FnOnce(&mut PassthroughTarget),
    ) -> Arc<PassthroughTarget> {
        let mut d = draft(path, &self.ws.http_url());
        d.max_cost_per_request = max.map(dec);
        self.w.register(&d).await;
        let mut target = (*self.w.target(Get, &format!("{path}/x"))).clone();
        edit(&mut target);
        Arc::new(target)
    }

    async fn close(self) {
        self.w.close().await;
    }
}

fn client_headers() -> Vec<(String, String)> {
    [
        ("authorization", format!("Bearer {CLIENT_KEY}")),
        ("x-api-key", CLIENT_KEY.to_owned()),
        ("cookie", "sid=client".to_owned()),
        ("upgrade", "websocket".to_owned()),
        ("connection", "Upgrade".to_owned()),
        ("sec-websocket-key", "client-chosen-key".to_owned()),
        ("sec-websocket-version", "13".to_owned()),
    ]
    .into_iter()
    .map(|(n, v)| (n.to_owned(), v))
    .collect()
}

async fn try_start(
    h: &Harness,
    sockets: &Arc<PassthroughSockets>,
    target: &Arc<PassthroughTarget>,
    path: &str,
    query: Option<&str>,
    extra: &[(&str, &str)],
) -> Result<Running, AppError> {
    let request = RequestId::from_ulid(Ulid::new());
    let mut headers = client_headers();
    headers.extend(
        extra
            .iter()
            .map(|(n, v)| ((*n).to_owned(), (*v).to_owned())),
    );
    let open: OpenSocket = sockets
        .open(
            SocketCaller::Keyed(Arc::clone(&h.w.principal)),
            Arc::clone(target),
            SocketUpgrade {
                path: path.to_owned(),
                query: query.map(str::to_owned),
                headers,
                request_id: request,
                cancel: CancellationToken::new(),
            },
        )
        .await?;
    let (to, incoming) = mpsc::channel(64);
    let (outgoing, from) = mpsc::channel(64);
    let task = tokio::spawn(open.run(SocketClient { incoming, outgoing }));
    Ok(Running {
        task,
        request,
        client: Client { to: Some(to), from },
    })
}

async fn start(
    h: &Harness,
    sockets: &Arc<PassthroughSockets>,
    target: &Arc<PassthroughTarget>,
    path: &str,
    query: Option<&str>,
) -> Running {
    try_start(h, sockets, target, path, query, &[])
        .await
        .expect("the session opens")
}

fn price_version(w: &World) -> PriceVersion {
    let snapshot = w.rig.svc.snapshot.load();
    PriceVersion {
        catalog: snapshot
            .global
            .active_catalog
            .as_ref()
            .expect("a catalog")
            .id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    }
}

fn catalog_cost(w: &World, provider: &str, model: &str, usage: &Usage) -> Decimal {
    let snapshot = w.rig.svc.snapshot.load();
    let catalog = snapshot.catalog.as_deref().expect("a catalog");
    let entry = litellm_app::catalog::lookup(catalog, provider, model).expect("a catalog entry");
    let ctx = PricingContext {
        at: jiff::Timestamp::now(),
        explicit_cache: false,
        price_version: price_version(w),
    };
    let breakdown = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        usage,
        &ctx,
    )
    .unwrap();
    assert!(breakdown.is_complete());
    breakdown.total.amount()
}

fn seconds_usage(seconds: &str) -> Usage {
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    usage.service.insert(
        ServiceUnit::AudioInSeconds,
        Quantity::new(dec(seconds)).unwrap(),
    );
    usage
}

fn text_turn_usage(input: u64, output: u64) -> Usage {
    Usage {
        input_uncached: input,
        output_text: output,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

fn openai(target: &mut PassthroughTarget) {
    target.usage = UsageSpec::Provider(Handler::Openai);
}

fn deepgram(target: &mut PassthroughTarget) {
    target.usage = UsageSpec::Provider(Handler::DeepgramListen);
}

fn results(start: f64, duration: f64) -> Value {
    json!({
        "type": "Results", "start": start, "duration": duration,
        "channel_index": [0, 1], "is_final": true,
        "channel": {"alternatives": [{"transcript": "hello", "confidence": 0.9}]},
    })
}

async fn credential(w: &World) -> CredentialId {
    let credential = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, NULL, 'pt-cred', 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
        to_uuid(credential.ulid())
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
    credential
}

#[tokio::test]
async fn ws_passthrough_credentials_are_injected_and_client_credentials_stripped() {
    bounded(async {
        let h = harness("pt_ws_cred").await;
        let credential = credential(&h.w).await;
        let mut d = draft("/pt/inject", &h.ws.http_url());
        d.credential = Some(credential);
        d.allowed_headers = vec![
            "x-custom".to_owned(),
            "authorization".to_owned(),
            "sec-websocket-key".to_owned(),
        ];
        h.w.register(&d).await;
        let target = h.w.target(Get, "/pt/inject/v1/listen");
        let sockets = h.sockets(|_| {});
        let mut run = try_start(
            &h,
            &sockets,
            &target,
            "/pt/inject/v1/listen",
            Some("language=en"),
            &[("x-custom", "kept")],
        )
        .await
        .expect("the session opens");

        let handshakes = h.ws.handshakes();
        assert_eq!(handshakes.len(), 1);
        let seen = &handshakes[0];
        assert_eq!(seen.target, "/v1/listen?language=en");
        assert_eq!(seen.header("x-api-key"), vec![SECRET]);
        assert!(
            seen.header("authorization").is_empty(),
            "an allow list cannot lift the floor"
        );
        assert!(seen.header("cookie").is_empty());
        assert_eq!(seen.header("x-custom"), vec!["kept"]);
        let key = seen.header("sec-websocket-key");
        assert_eq!(key.len(), 1);
        assert_ne!(
            key[0], "client-chosen-key",
            "the handshake belongs to the gateway"
        );
        assert!(
            !seen.headers.iter().any(|(_, v)| v.contains(CLIENT_KEY)),
            "the client's own key stays at the gateway"
        );
        assert_eq!(
            h.w.creds.origins.lock().unwrap().clone(),
            vec![format!("http://127.0.0.1:{}", h.ws.addr.port())],
            "the credential is resolved for the endpoint's own origin"
        );
        let printed = format!("{target:?}");
        assert!(!printed.contains(SECRET), "{printed}");

        run.client.send_text(r#"{"type":"KeepAlive"}"#).await;
        run.client
            .send(SocketMessage::Binary(vec![0u8; 16].into()))
            .await;
        h.ws.send_text(r#"{"type":"Results"}"#).await;
        assert_eq!(run.client.next_json().await["type"], "Results");
        let received = h.ws.received_at_least(2).await;
        assert_eq!(received.len(), 2, "{received:?}");
        assert!(matches!(&received[0], Message::Text(_)));
        assert!(
            matches!(&received[1], Message::Binary(bytes) if bytes.len() == 16),
            "binary stays binary even when it is valid UTF-8"
        );

        run.client.disconnect();
        assert_eq!(run.finished().await.end, SocketEnd::ClientClosed);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn openai_ws_passthrough_parses_turn_usage_as_authoritative() {
    bounded(async {
        let h = harness("pt_ws_openai").await;
        let target = h.endpoint("/pt/oa", Some("5"), openai).await;
        let sockets = h.sockets(|_| {});
        let mut run = start(
            &h,
            &sockets,
            &target,
            "/pt/oa/v1/realtime",
            Some("model=gpt-realtime"),
        )
        .await;
        until(&h.w, run.request, "window 0 armed", |r| r.len() == 1).await;

        h.ws.send_json(&response_created()).await;
        h.ws.send_json(&response_done(text_usage(1000, 200))).await;
        assert_eq!(run.client.next_json().await["type"], "response.created");
        assert_eq!(run.client.next_json().await["type"], "response.done");

        let found = until(&h.w, run.request, "window 0 settled", |r| {
            r.len() == 2 && r[0].state == "settled"
        })
        .await;
        assert!(found[0].settled_as("authoritative"), "{found:?}");
        let expected = catalog_cost(&h.w, "openai", "gpt-realtime", &text_turn_usage(1000, 200));
        assert!(expected > Decimal::ZERO);
        assert_eq!(found[0].amount, Some(expected));
        assert_eq!(found[0].evidence.clone().unwrap()["usage_parse"], "parsed");
        assert_eq!(found[1].part, 1);
        assert_eq!(found[1].state, "dispatched", "the next window is armed");

        run.client.disconnect();
        assert_eq!(run.finished().await.end, SocketEnd::ClientClosed);
        let found = rows(&h.w, run.request).await;
        assert!(found[1].settled_as("proven_zero"), "{found:?}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn deepgram_session_meters_audio_seconds_per_window() {
    bounded(async {
        let h = harness("pt_ws_deepgram").await;
        let target = h.endpoint("/pt/dg", Some("5"), deepgram).await;
        let sockets = h.sockets(|cfg| cfg.limits.max_turn_window = Duration::from_millis(400));
        let mut run = start(
            &h,
            &sockets,
            &target,
            "/pt/dg/v1/listen",
            Some("model=nova-2"),
        )
        .await;

        h.ws.send_json(&results(0.0, 2.0)).await;
        assert_eq!(run.client.next_json().await["type"], "Results");
        let found = until(&h.w, run.request, "window 0 settled", |r| {
            r.first().is_some_and(|row| row.state == "settled")
        })
        .await;
        assert!(found[0].settled_as("authoritative"), "{found:?}");
        assert_eq!(
            found[0].amount,
            Some(catalog_cost(
                &h.w,
                "deepgram",
                "nova-2",
                &seconds_usage("2")
            ))
        );

        h.ws.send_json(&results(2.0, 1.5)).await;
        assert_eq!(run.client.next_json().await["type"], "Results");
        let found = until(&h.w, run.request, "window 1 settled", |r| {
            r.get(1).is_some_and(|row| row.state == "settled")
        })
        .await;
        assert!(found[1].settled_as("authoritative"), "{found:?}");
        assert_eq!(
            found[1].amount,
            Some(catalog_cost(
                &h.w,
                "deepgram",
                "nova-2",
                &seconds_usage("1.5")
            )),
            "a window is charged for its own seconds, not the total so far"
        );

        h.ws.send_json(&json!({"type": "Metadata", "duration": 3.5, "channels": 1}))
            .await;
        assert_eq!(run.client.next_json().await["type"], "Metadata");
        let found = until(&h.w, run.request, "window 2 settled", |r| {
            r.get(2).is_some_and(|row| row.state == "settled")
        })
        .await;
        assert!(found[2].settled_as("authoritative"), "{found:?}");
        assert_eq!(
            found[2].amount,
            Some(Decimal::ZERO),
            "the final duration confirms there is nothing more to charge"
        );

        run.client.disconnect();
        assert_eq!(run.finished().await.end, SocketEnd::ClientClosed);
        let found = rows(&h.w, run.request).await;
        assert!(found.last().unwrap().settled_as("proven_zero"), "{found:?}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn unparseable_ws_passthrough_settles_estimated_at_declared_bound() {
    bounded(async {
        let h = harness("pt_ws_unparsed").await;
        let sockets = h.sockets(|cfg| cfg.limits.max_turn_window = Duration::from_millis(300));

        let mut d = draft("/pt/opaque", &h.ws.http_url());
        d.usage_parser = Some(json!({"cost": "$.cost"}));
        d.cost_per_request = dec("0.5");
        d.max_cost_per_request = Some(dec("2"));
        h.w.register(&d).await;
        let opaque = h.w.target(Get, "/pt/opaque/x");
        let mut run = start(&h, &sockets, &opaque, "/pt/opaque/stream", None).await;
        run.client.send_text(r#"{"hello":1}"#).await;
        let found = until(&h.w, run.request, "window 0 settled", |r| {
            r.first().is_some_and(|row| row.state == "settled")
        })
        .await;
        assert!(found[0].settled_as("contract_estimated"), "{found:?}");
        assert_eq!(
            found[0].amount,
            Some(dec("2")),
            "the declared bound, never zero"
        );
        assert_eq!(
            found[0].evidence.clone().unwrap()["usage_parse"],
            "unparsed"
        );
        run.client.disconnect();
        run.finished().await;

        let target = h.endpoint("/pt/oa2", Some("3"), openai).await;
        let cases: [(&str, Option<&str>, String, &str); 2] = [
            (
                "a turn that ends without usage",
                Some("model=gpt-realtime"),
                json!({"type": "response.done", "response": {"id": "r", "status": "completed"}})
                    .to_string(),
                "usage_absent",
            ),
            (
                "a model named twice",
                Some("model=gpt-realtime&model=gpt-realtime-mini"),
                response_done(text_usage(10, 5)).to_string(),
                "ambiguous_query",
            ),
        ];
        for (what, query, done, reason) in cases {
            let mut run = start(&h, &sockets, &target, "/pt/oa2/v1/realtime", query).await;
            h.ws.send_json(&response_created()).await;
            h.ws.send_text(&done).await;
            assert_eq!(
                run.client.next_json().await["type"],
                "response.created",
                "{what}"
            );
            assert_eq!(
                run.client.next_json().await["type"],
                "response.done",
                "{what}"
            );
            let found = until(&h.w, run.request, what, |r| {
                r.first().is_some_and(|row| row.state == "settled")
            })
            .await;
            assert!(
                found[0].settled_as("contract_estimated"),
                "{what}: {found:?}"
            );
            assert_eq!(found[0].amount, Some(dec("3")), "{what}");
            let note = found[0].evidence.clone().unwrap();
            assert_eq!(note["usage_parse"], "unparsed", "{what}");
            assert_eq!(note["reason"], reason, "{what}");
            run.client.disconnect();
            run.finished().await;
        }
        h.close().await;
    })
    .await;
}

fn limit_config(
    edit: impl FnOnce(&mut litellm_domain::session::limits::SessionLimits),
) -> impl FnOnce(&mut SocketConfig) {
    move |cfg| edit(&mut cfg.limits)
}

#[tokio::test]
async fn ws_passthrough_limits_match_realtime() {
    bounded(async {
        let h = harness("pt_ws_limits").await;
        let target = h.endpoint("/pt/lim", Some("5"), openai).await;
        let cases: [(&str, LimitHit, Arc<PassthroughSockets>); 3] = [
            (
                "max_duration",
                LimitHit::MaxDuration,
                h.sockets(limit_config(|l| l.max_total = Duration::from_millis(400))),
            ),
            (
                "idle",
                LimitHit::Idle,
                h.sockets(limit_config(|l| l.idle = Duration::from_millis(400))),
            ),
            (
                "max_turns",
                LimitHit::MaxTurns,
                h.sockets(limit_config(|l| l.max_turns = Some(1))),
            ),
        ];
        for (code, hit, sockets) in cases {
            let mut run = start(
                &h,
                &sockets,
                &target,
                "/pt/lim/v1/realtime",
                Some("model=gpt-realtime"),
            )
            .await;
            until(&h.w, run.request, "window 0 armed", |r| r.len() == 1).await;
            if hit == LimitHit::MaxTurns {
                h.ws.send_json(&response_created()).await;
                h.ws.send_json(&response_done(text_usage(10, 5))).await;
                assert_eq!(run.client.next_json().await["type"], "response.created");
                assert_eq!(run.client.next_json().await["type"], "response.done");
            }
            let error = run.client.next_json().await;
            assert_eq!(error["type"], "error", "{code}");
            assert_eq!(error["error"]["code"], "session_limit_reached", "{code}");
            assert_eq!(error["error"]["message"], hit.message(), "{code}");
            let summary = run.finished().await;
            assert_eq!(summary.end, SocketEnd::Limit(hit), "{code}");
            assert!(h.ws.wait_closed().await, "{code}: the upstream was closed");
            let found = rows(&h.w, run.request).await;
            assert!(
                found.last().unwrap().settled_as("proven_zero"),
                "{code}: {found:?}"
            );
            if hit == LimitHit::MaxTurns {
                assert!(found[0].settled_as("authoritative"), "{found:?}");
            }
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn ws_passthrough_client_disconnect_settles_partial_and_closes_upstream_first() {
    bounded(async {
        let h = harness("pt_ws_disconnect").await;
        let target = h.endpoint("/pt/dis", Some("5"), openai).await;
        let sockets = h.sockets(|_| {});
        let mut run = start(
            &h,
            &sockets,
            &target,
            "/pt/dis/v1/realtime",
            Some("model=gpt-realtime"),
        )
        .await;
        h.ws.send_json(&response_created()).await;
        assert_eq!(run.client.next_json().await["type"], "response.created");
        run.client.disconnect();
        assert_eq!(run.finished().await.end, SocketEnd::ClientClosed);
        assert!(
            h.ws.wait_closed().await,
            "the upstream was closed by the gateway"
        );
        let found = rows(&h.w, run.request).await;
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].settled_as("partial_evidence"), "{found:?}");
        assert!(
            found[0].amount.unwrap() > Decimal::ZERO,
            "a cut turn is never charged zero"
        );
        let note = found[0].evidence.clone().unwrap();
        assert!(note["forwarded_bytes"].is_u64(), "{note}");
        assert_eq!(note["usage"]["usage_parse"], "cut");
        h.close().await;
    })
    .await;
}

fn hard(amount: Money) -> Budget {
    Budget {
        hard_limit: Some(amount),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

#[tokio::test]
async fn ws_passthrough_budget_exhaustion_closes_upstream_before_client_error() {
    bounded(async {
        let setup = Setup {
            team_policy: Some(policy(Some(hard(Money::new(dec("5.05")))), None)),
            ..Setup::default()
        };
        let w = world_with("pt_ws_budget", setup, 1000).await;
        let h = Harness {
            w,
            ws: WsUpstream::start().await,
        };
        let target = h.endpoint("/pt/bud", Some("5"), openai).await;
        let sockets = h.sockets(|_| {});
        let mut run = start(
            &h,
            &sockets,
            &target,
            "/pt/bud/v1/realtime",
            Some("model=gpt-realtime"),
        )
        .await;
        h.ws.send_json(&response_created()).await;
        h.ws.send_json(&response_done(text_usage(1_000_000, 10)))
            .await;
        assert_eq!(run.client.next_json().await["type"], "response.created");
        assert_eq!(run.client.next_json().await["type"], "response.done");
        let error = run.client.next_json().await;
        assert!(
            h.ws.wait_closed().await,
            "the upstream was closed before the client was told"
        );
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["code"], "insufficient_quota");
        assert_eq!(run.finished().await.end, SocketEnd::NextWindowRefused);
        let found = rows(&h.w, run.request).await;
        assert_eq!(
            found.len(),
            1,
            "no window was armed after the refusal: {found:?}"
        );
        assert!(found[0].settled_as("authoritative"), "{found:?}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn ws_passthrough_frames_with_repeated_keys_or_managed_ids_are_rejected() {
    bounded(async {
        let h = harness("pt_ws_frames").await;
        let target = h.endpoint("/pt/frm", Some("1"), |_| {}).await;
        let sockets = h.sockets(|_| {});
        let managed = format!(r#"{{"file_id":"file-lgw_{}"}}"#, Ulid::new());
        let cases = [
            (r#"{"a":1,"a":2}"#, "invalid_frame"),
            (r#"{"a":{"b":1,"b":1}}"#, "invalid_frame"),
            ("not json", "invalid_frame"),
            (managed.as_str(), "managed_resource_id"),
        ];
        for (frame, reason) in cases {
            let mut run = start(&h, &sockets, &target, "/pt/frm/s", None).await;
            run.client.send_text(r#"{"ok":true}"#).await;
            run.client.send_text(frame).await;
            let error = run.client.next_json().await;
            assert_eq!(error["type"], "error", "{frame}");
            assert_eq!(error["error"]["code"], reason, "{frame}");
            assert_eq!(
                run.finished().await.end,
                SocketEnd::FrameRejected,
                "{frame}"
            );
            assert!(h.ws.wait_closed().await, "{frame}: the upstream was closed");
            let audits = audit_rows(&h.w, run.request).await;
            assert_eq!(audits.len(), 1, "{frame}: {audits:?}");
            assert_eq!(audits[0].0, "ws_frame_rejected");
            assert_eq!(audits[0].1, "passthrough_session");
            assert_eq!(audits[0].2["reason"], reason);
            assert_eq!(audits[0].2["amount"], "0");
        }
        let seen: Vec<String> =
            h.ws.received()
                .into_iter()
                .filter_map(|m| match m {
                    Message::Text(text) => Some(text.as_str().to_owned()),
                    _ => None,
                })
                .collect();
        assert!(
            seen.iter().all(|text| text == r#"{"ok":true}"#),
            "no refused frame reached the upstream: {seen:?}"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn ws_passthrough_refusals_leave_nothing_reserved_and_nothing_connected() {
    bounded(async {
        let h = harness("pt_ws_refused").await;
        let sockets = h.sockets(|_| {});
        let streaming = h.endpoint("/pt/ok", Some("1"), |_| {}).await;
        let mut closed = (*streaming).clone();
        closed.allow_streaming = false;
        let closed = Arc::new(closed);
        let error = try_start(&h, &sockets, &closed, "/pt/ok/s", None, &[])
            .await
            .err()
            .expect("an endpoint without streaming serves no websocket");
        assert!(
            matches!(error, AppError::InvalidRequest { .. }),
            "{error:?}"
        );

        let managed_path = format!("/pt/ok/file-lgw_{}", Ulid::new());
        let ids = try_start(&h, &sockets, &streaming, &managed_path, None, &[])
            .await
            .err()
            .expect("a managed id in the path is refused");
        assert!(matches!(ids, AppError::InvalidRequest { .. }), "{ids:?}");

        let other_org = h.w.rig.other_org().await;
        let mut theirs = draft("/pt/theirs", &h.ws.http_url());
        theirs.org = Some(other_org);
        h.w.register(&theirs).await;
        let foreign = match h.w.table.lookup(
            Get,
            "/pt/theirs/x",
            litellm_app::passthrough::Audience::Org(other_org),
        ) {
            litellm_app::passthrough::Hit::Endpoint(target) => target,
            litellm_app::passthrough::Hit::Pass => panic!("the other organization's route exists"),
        };
        let denied = try_start(&h, &sockets, &foreign, "/pt/theirs/x", None, &[])
            .await
            .err()
            .expect("another organization's endpoint is not served");
        assert!(matches!(denied, AppError::NotFound), "{denied:?}");

        assert_eq!(h.ws.connections(), 0, "nothing was connected");
        assert_eq!(ledger_rows(&h.w).await, 0, "nothing was reserved");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn ws_passthrough_redirect_and_private_targets_are_never_followed() {
    bounded(async {
        let h = harness("pt_ws_egress").await;
        let hidden = WsUpstream::start().await;
        let target = h.endpoint("/pt/redir", Some("1"), |_| {}).await;
        h.ws.redirect_to(&format!("ws://{}/elsewhere", hidden.addr));
        let sockets = h.sockets(|_| {});
        let error = try_start(&h, &sockets, &target, "/pt/redir/s", None, &[])
            .await
            .err()
            .expect("a redirect is not an upgrade");
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert_eq!(h.ws.connections(), 1);
        assert_eq!(
            hidden.connections(),
            0,
            "the redirect target was never contacted"
        );
        assert_eq!(
            ledger_rows(&h.w).await,
            1,
            "the armed window of the failed connect exists"
        );
        let items =
            h.w.rig
                .settled
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
        assert_eq!(items.len(), 1);
        assert_eq!(
            items[0].event,
            litellm_domain::billing::BillingEvent::SettleNotInvoked,
            "it settled as not invoked, never charged"
        );

        let private = h
            .endpoint("/pt/private", Some("1"), |t| {
                t.base = "http://10.0.0.9:9".parse().unwrap();
            })
            .await;
        let strict = {
            let connector = HttpPassthroughSocket::new(
                Arc::new(SystemResolver),
                UrlPolicy::public_only(),
                Duration::from_secs(2),
                false,
            )
            .unwrap();
            Arc::new(PassthroughSockets::new(SocketParts {
                service: Arc::clone(&h.w.service),
                upstream: Arc::new(connector),
                audit: Arc::new(PgAuditSink::new(h.w.rig.pools())),
                cfg: SocketConfig::default(),
            }))
        };
        let refused = try_start(&h, &strict, &private, "/pt/private/s", None, &[])
            .await
            .err()
            .expect("a private address is not reachable");
        assert!(matches!(refused, AppError::Upstream(_)), "{refused:?}");

        let own = h
            .endpoint("/pt/org-loopback", Some("1"), |t| {
                t.org = Some(h.w.rig.org());
            })
            .await;
        let before = h.ws.connections();
        let refused = try_start(&h, &sockets, &own, "/pt/org-loopback/s", None, &[])
            .await
            .err()
            .expect("an organization endpoint never reaches an allowed network");
        assert!(matches!(refused, AppError::Upstream(_)), "{refused:?}");
        assert_eq!(h.ws.connections(), before);
        h.close().await;
    })
    .await;
}
