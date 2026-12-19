use std::{
    collections::VecDeque,
    convert::Infallible,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use litellm_inference::Error;
use litellm_ws_relay::{
    ClientSocket, Close, Connect, ErrorKind, FrameGate, Gated, Observed, OpenFailure, Protocol,
    Provider, ProviderSocket, Received, Relayed, Ungated, relay,
};
use parking_lot::Mutex;
use rstest::rstest;
use tokio::sync::{Notify, mpsc};

const CLOSE_DEADLINE: Duration = Duration::from_millis(300);

/// A protocol whose provider ends the session with `end`, whose client ends it with `bye`, and that reports every
/// provider frame it saw
struct TestProtocol {
    start: Option<&'static str>,
    close_frame: Option<&'static str>,
    connect_fails: bool,
}

impl TestProtocol {
    fn starting() -> Self {
        Self {
            start: Some("start"),
            close_frame: Some("bye"),
            connect_fails: false,
        }
    }
}

type Outcome = Result<(Vec<String>, Relayed), OpenFailure>;

impl Protocol for TestProtocol {
    type Target = &'static str;
    type Meter = Vec<String>;
    type Outcome = Outcome;

    fn connect(&self) -> Result<Connect<&'static str>, Error> {
        if self.connect_fails {
            return Err(Error::InvalidProvider("no target".to_owned()));
        }
        Ok(Connect {
            target: "target",
            start: self.start.map(str::to_owned),
        })
    }

    fn observe(&self, meter: &mut Vec<String>, frame: &str) -> Observed {
        meter.push(frame.to_owned());
        if frame == "end" {
            Observed::Ended
        } else {
            Observed::Ongoing
        }
    }

    fn closes(&self, client_frame: &str) -> bool {
        client_frame == "bye"
    }

    fn close_frame(&self) -> Option<String> {
        self.close_frame.map(str::to_owned)
    }

    fn error_event(&self, message: &str, kind: ErrorKind) -> String {
        format!("{kind:?}: {message}")
    }

    fn not_connected(self, cause: OpenFailure) -> Outcome {
        Err(cause)
    }

    fn connected(self, meter: Vec<String>, relayed: Relayed) -> Outcome {
        Ok((meter, relayed))
    }
}

/// The test's end of the provider socket: what the relay sent, and what the provider says next
struct Upstream {
    sent: mpsc::UnboundedReceiver<String>,
    script: mpsc::UnboundedSender<Result<Received, Error>>,
    closed: Arc<AtomicBool>,
    contacted: Arc<AtomicBool>,
}

impl Upstream {
    fn says(&self, received: Received) {
        self.script.send(Ok(received)).unwrap();
    }

    fn frame(&self, frame: &str) {
        self.says(Received::Frame(frame.to_owned()));
    }

    fn closes(&self, code: u16) {
        self.says(Received::Closed(Close {
            code,
            reason: "bye".to_owned(),
        }));
    }

    async fn next(&mut self) -> String {
        self.sent.recv().await.expect("the relay sent a frame")
    }

    fn drained(&mut self) -> Vec<String> {
        std::iter::from_fn(|| self.sent.try_recv().ok()).collect()
    }
}

struct FakeSocket {
    sent: mpsc::UnboundedSender<String>,
    script: tokio::sync::Mutex<mpsc::UnboundedReceiver<Result<Received, Error>>>,
    closed: Arc<AtomicBool>,
}

impl ProviderSocket for FakeSocket {
    async fn send(&self, frame: String) -> Result<(), Error> {
        self.sent
            .send(frame)
            .map_err(|_| litellm_http::Error::websocket_closed())?;
        Ok(())
    }

    async fn recv(&self) -> Result<Received, Error> {
        match self.script.lock().await.recv().await {
            Some(received) => received,
            None => std::future::pending().await,
        }
    }

    async fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

struct FakeProvider {
    connect_error: Option<Error>,
    socket: Mutex<Option<FakeSocket>>,
    contacted: Arc<AtomicBool>,
}

impl Provider for FakeProvider {
    type Target = &'static str;
    type Socket = FakeSocket;

    async fn connect(&self, target: &&'static str) -> Result<FakeSocket, Error> {
        assert_eq!(*target, "target");
        self.contacted.store(true, Ordering::Relaxed);
        if let Some(error) = &self.connect_error {
            return Err(error.clone());
        }
        Ok(self.socket.lock().take().expect("one connection"))
    }
}

fn provider(connect_error: Option<Error>) -> (FakeProvider, Upstream) {
    let (sent_tx, sent) = mpsc::unbounded_channel();
    let (script, script_rx) = mpsc::unbounded_channel();
    let closed = Arc::new(AtomicBool::new(false));
    let contacted = Arc::new(AtomicBool::new(false));
    let socket = FakeSocket {
        sent: sent_tx,
        script: tokio::sync::Mutex::new(script_rx),
        closed: closed.clone(),
    };
    let provider = FakeProvider {
        connect_error,
        socket: Mutex::new(Some(socket)),
        contacted: contacted.clone(),
    };
    (
        provider,
        Upstream {
            sent,
            script,
            closed,
            contacted,
        },
    )
}

#[derive(Debug)]
struct Unreachable;

impl fmt::Display for Unreachable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the client is unreachable")
    }
}

impl std::error::Error for Unreachable {}

enum Step {
    Frame(&'static str),
    /// Waits until the client has received this many frames, so a step lands after the provider's reply
    AfterReceiving(usize),
    Disconnect,
    Fail,
}

/// A client that sends `steps` in order, then waits for the relay to end it
#[derive(Default)]
struct Client {
    steps: Mutex<VecDeque<Step>>,
    received: Mutex<Vec<String>>,
    closed: Mutex<Option<Close>>,
    delivered: Notify,
}

impl Client {
    fn with(steps: Vec<Step>) -> Self {
        Self {
            steps: Mutex::new(steps.into()),
            ..Self::default()
        }
    }

    fn received(&self) -> Vec<String> {
        self.received.lock().clone()
    }

    fn closed(&self) -> Option<Close> {
        self.closed.lock().clone()
    }
}

impl ClientSocket for Client {
    type Error = Unreachable;

    async fn recv(&self) -> Result<Option<String>, Unreachable> {
        loop {
            let step = self.steps.lock().pop_front();
            match step {
                Some(Step::Frame(frame)) => return Ok(Some(frame.to_owned())),
                Some(Step::AfterReceiving(count)) => {
                    while self.received.lock().len() < count {
                        self.delivered.notified().await;
                    }
                }
                Some(Step::Disconnect) => return Ok(None),
                Some(Step::Fail) => return Err(Unreachable),
                None => std::future::pending::<()>().await,
            }
        }
    }

    async fn send(&self, frame: String) -> Result<(), Unreachable> {
        self.received.lock().push(frame);
        self.delivered.notify_waiters();
        Ok(())
    }

    async fn close(&self, close: Close) -> Result<(), Unreachable> {
        *self.closed.lock() = Some(close);
        Ok(())
    }
}

/// Denies `blocked`, and marks every frame it relays
struct Gate;

impl FrameGate for Gate {
    type Error = Infallible;

    async fn gate(&self, frame: String) -> Result<Gated, Infallible> {
        Ok(match frame.as_str() {
            "blocked" => Gated::Deny("not allowed here".to_owned()),
            _ => Gated::Relay(format!("gated {frame}")),
        })
    }
}

struct DenyAll;

impl FrameGate for DenyAll {
    type Error = Infallible;

    async fn gate(&self, _: String) -> Result<Gated, Infallible> {
        Ok(Gated::Deny("no".to_owned()))
    }
}

async fn run<G: FrameGate>(
    protocol: TestProtocol,
    provider: &FakeProvider,
    client: &Client,
    gate: &G,
) -> Outcome {
    relay(protocol, provider, client, gate, CLOSE_DEADLINE).await
}

fn connected(outcome: Outcome) -> (Vec<String>, Relayed) {
    outcome.expect("the session should have connected")
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn frames_cross_unchanged_both_ways_and_the_protocol_sees_each_provider_frame() {
    let (provider, mut upstream) = provider(None);
    let client = Client::with(vec![
        Step::AfterReceiving(1),
        Step::Frame("{\"type\" : \"append\"}"),
    ]);
    let script = tokio::spawn(async move {
        assert_eq!(upstream.next().await, "start");
        upstream.frame("{ \"type\":\"started\" }");
        assert_eq!(upstream.next().await, "{\"type\" : \"append\"}");
        upstream.frame("end");
        upstream.closes(1000);
        upstream
    });

    let (observed, relayed) =
        connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    let upstream = script.await.unwrap();
    assert_eq!(client.received(), vec!["{ \"type\":\"started\" }", "end"]);
    assert_eq!(observed, vec!["{ \"type\":\"started\" }", "end"]);
    assert_eq!(
        client.closed(),
        Some(Close {
            code: 1000,
            reason: "bye".to_owned()
        })
    );
    assert!(!relayed.abnormal);
    assert!(upstream.closed.load(Ordering::Relaxed));
}

#[rstest]
#[case::closes_for_the_client(Some("bye"), vec!["start", "bye"], vec!["started", "end", "report"])]
#[case::leaves_the_session_running(None, vec!["start"], vec!["started"])]
#[tokio::test(start_paused = true)]
async fn a_client_that_leaves_gets_the_protocols_close_sent_and_the_provider_still_finishes(
    #[case] close_frame: Option<&'static str>,
    #[case] sent: Vec<&str>,
    #[case] observed: Vec<&str>,
) {
    let (provider, mut upstream) = provider(None);
    upstream.frame("started");
    let client = Client::with(vec![Step::AfterReceiving(1), Step::Disconnect]);
    let protocol = TestProtocol {
        close_frame,
        ..TestProtocol::starting()
    };
    let script = tokio::spawn(async move {
        if close_frame.is_some() {
            assert_eq!(upstream.next().await, "start");
            assert_eq!(upstream.next().await, "bye");
            upstream.frame("end");
            upstream.frame("report");
            return (vec!["start".to_owned(), "bye".to_owned()], upstream);
        }
        (Vec::new(), upstream)
    });

    let (seen, _) = connected(run(protocol, &provider, &client, &Ungated).await);

    let (read, mut upstream) = script.await.unwrap();
    let all_sent: Vec<String> = read.into_iter().chain(upstream.drained()).collect();
    assert_eq!(all_sent, sent);
    assert_eq!(seen, observed);
    assert_eq!(
        client.received(),
        vec!["started"],
        "nothing reaches a client that is gone"
    );
    assert!(
        upstream.closed.load(Ordering::Relaxed),
        "the relay closes the provider's socket"
    );
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_client_that_ended_the_session_itself_is_not_closed_for_again() {
    let (provider, mut upstream) = provider(None);
    let client = Client::with(vec![Step::Frame("bye"), Step::Disconnect]);

    connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    assert_eq!(upstream.drained(), vec!["start", "bye"]);
}

#[rstest]
#[case::unauthorized(401, 1008)]
#[case::forbidden(403, 1008)]
#[case::rate_limited(429, 1013)]
#[case::server_error(500, 1011)]
#[tokio::test(start_paused = true)]
async fn a_refused_handshake_tells_the_client_the_status(#[case] status: u16, #[case] code: u16) {
    let refusal = litellm_http::Error::upstream(status, "refused".to_owned());
    let (provider, _upstream) = provider(Some(refusal.into()));
    let client = Client::with(vec![]);

    let outcome = run(TestProtocol::starting(), &provider, &client, &Ungated).await;

    assert_eq!(outcome, Err(OpenFailure::Refused { status }));
    let message = format!("Upstream realtime handshake rejected with HTTP {status}");
    assert_eq!(client.received(), vec![format!("Server: {message}")]);
    assert_eq!(
        client.closed(),
        Some(Close {
            code,
            reason: message
        })
    );
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_session_the_protocol_cannot_open_fails_before_the_provider_is_contacted() {
    let (provider, upstream) = provider(None);
    let client = Client::with(vec![]);
    let protocol = TestProtocol {
        connect_fails: true,
        ..TestProtocol::starting()
    };

    let outcome = run(protocol, &provider, &client, &Ungated).await;

    assert_eq!(outcome, Err(OpenFailure::Preparation));
    assert!(!upstream.contacted.load(Ordering::Relaxed));
    assert_eq!(
        client.received(),
        vec!["Server: invalid provider: no target"]
    );
    assert_eq!(
        client.closed(),
        Some(Close {
            code: 1011,
            reason: "invalid provider: no target".to_owned()
        })
    );
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_start_the_gate_denies_never_reaches_the_provider() {
    let (provider, upstream) = provider(None);
    let client = Client::with(vec![]);

    let outcome = run(TestProtocol::starting(), &provider, &client, &DenyAll).await;

    assert_eq!(outcome, Err(OpenFailure::GateDenied));
    assert!(!upstream.contacted.load(Ordering::Relaxed));
    assert_eq!(client.received(), Vec::<String>::new());
    assert_eq!(
        client.closed(),
        Some(Close {
            code: 1008,
            reason: "Session not allowed".to_owned()
        })
    );
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_gate_error_is_a_server_failure_before_connecting() {
    struct BrokenGate;

    impl FrameGate for BrokenGate {
        type Error = std::io::Error;

        async fn gate(&self, _: String) -> Result<Gated, Self::Error> {
            Err(std::io::Error::other("gate unavailable"))
        }
    }

    let (provider, upstream) = provider(None);
    let client = Client::default();

    let outcome = run(TestProtocol::starting(), &provider, &client, &BrokenGate).await;

    assert_eq!(outcome, Err(OpenFailure::GateError));
    assert!(!upstream.contacted.load(Ordering::Relaxed));
    assert_eq!(client.received(), vec!["Server: gate unavailable"]);
    assert_eq!(client.closed().map(|close| close.code), Some(1011));
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_timeout_while_opening_is_distinct_from_an_http_refusal() {
    let elapsed = tokio::time::timeout(Duration::from_secs(1), std::future::pending::<()>())
        .await
        .unwrap_err();
    let (provider, _upstream) = provider(Some(litellm_http::Error::read_timeout(elapsed).into()));
    let client = Client::default();

    let outcome = run(TestProtocol::starting(), &provider, &client, &Ungated).await;

    assert_eq!(outcome, Err(OpenFailure::ConnectTimeout));
    assert_eq!(client.closed().map(|close| close.code), Some(1011));
}

#[rstest]
#[case::before_start(true, OpenFailure::Connect)]
#[case::during_start(false, OpenFailure::StartWrite)]
#[tokio::test(start_paused = true)]
async fn a_broken_socket_reports_whether_the_relay_attempted_the_start(
    #[case] broken_on_connect: bool,
    #[case] expected: OpenFailure,
) {
    let connect_error = broken_on_connect.then(|| litellm_http::Error::websocket_closed().into());
    let (provider, mut upstream) = provider(connect_error);
    upstream.sent.close();
    let client = Client::default();

    let outcome = run(TestProtocol::starting(), &provider, &client, &Ungated).await;

    assert_eq!(outcome, Err(expected));
    assert_eq!(client.received().len(), 1);
    assert_eq!(client.closed().map(|close| close.code), Some(1011));
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_join_sends_no_start_frame() {
    let (provider, mut upstream) = provider(None);
    upstream.closes(1000);
    let client = Client::with(vec![]);
    let protocol = TestProtocol {
        start: None,
        ..TestProtocol::starting()
    };

    connected(run(protocol, &provider, &client, &Gate).await);

    assert_eq!(upstream.drained(), Vec::<String>::new());
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn the_gate_rewrites_relayed_frames_and_answers_denied_ones() {
    let (provider, mut upstream) = provider(None);
    let client = Client::with(vec![
        Step::Frame("blocked"),
        Step::Frame("update"),
        Step::AfterReceiving(2),
    ]);
    let script = tokio::spawn(async move {
        assert_eq!(upstream.next().await, "gated start");
        assert_eq!(upstream.next().await, "gated update");
        upstream.frame("end");
        upstream.closes(1000);
    });

    connected(run(TestProtocol::starting(), &provider, &client, &Gate).await);

    script.await.unwrap();
    assert_eq!(
        client.received(),
        vec!["InvalidRequest: not allowed here", "end"]
    );
}

#[rstest]
#[case::normal(Received::Closed(Close { code: 1000, reason: "bye".to_owned() }), 1000, "bye", false)]
#[case::application(Received::Closed(Close { code: 4001, reason: "bye".to_owned() }), 4001, "bye", true)]
#[case::no_status(Received::Closed(Close { code: 1005, reason: String::new() }), 1011, "", true)]
#[case::dropped(Received::Dropped("reset".to_owned()), 1011, "reset", true)]
#[tokio::test(start_paused = true)]
async fn a_provider_close_before_the_session_ends_reaches_the_client(
    #[case] received: Received,
    #[case] code: u16,
    #[case] reason: &str,
    #[case] abnormal: bool,
) {
    let (provider, upstream) = provider(None);
    upstream.says(received);
    let client = Client::with(vec![]);

    let (_, relayed) = connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    assert_eq!(
        client.closed(),
        Some(Close {
            code,
            reason: reason.to_owned()
        })
    );
    assert_eq!(relayed.abnormal, abnormal);
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_provider_that_lingers_after_ending_is_relayed_until_the_deadline_then_the_client_is_closed_normally()
 {
    let (provider, upstream) = provider(None);
    upstream.frame("end");
    upstream.frame("late");
    let client = Client::with(vec![]);

    let (observed, relayed) =
        connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    assert_eq!(observed, vec!["end", "late"]);
    assert_eq!(client.received(), vec!["end", "late"]);
    assert_eq!(client.closed().map(|close| close.code), Some(1000));
    assert_eq!(relayed.elapsed, CLOSE_DEADLINE);
    assert!(!relayed.abnormal);
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_session_outlives_the_close_deadline_until_the_provider_ends_it_and_reports_its_time() {
    let (provider, upstream) = provider(None);
    upstream.frame("started");
    let client = Client::with(vec![]);
    let script = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(3)).await;
        upstream.frame("update");
        upstream.closes(1000);
        upstream
    });

    let (_, relayed) = connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    script.await.unwrap();
    assert_eq!(client.received(), vec!["started", "update"]);
    assert_eq!(
        client.closed(),
        Some(Close {
            code: 1000,
            reason: "bye".to_owned()
        })
    );
    assert_eq!(relayed.elapsed, Duration::from_secs(3));
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn an_unreadable_provider_frame_fails_the_session() {
    let (provider, upstream) = provider(None);
    upstream
        .script
        .send(Err(Error::InvalidProvider("garbled".to_owned())))
        .unwrap();
    let client = Client::with(vec![]);

    let (_, relayed) = connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    assert!(relayed.abnormal);
    assert_eq!(client.received(), vec!["Server: invalid provider: garbled"]);
    assert_eq!(client.closed().map(|close| close.code), Some(1011));
}

#[rstest]
#[tokio::test(start_paused = true)]
async fn a_client_that_fails_ends_the_session_for_it_and_fails_the_session() {
    let (provider, mut upstream) = provider(None);
    let client = Client::with(vec![Step::Fail]);

    let (_, relayed) = connected(run(TestProtocol::starting(), &provider, &client, &Ungated).await);

    assert_eq!(upstream.drained(), vec!["start", "bye"]);
    assert!(relayed.abnormal);
    assert_eq!(client.received(), vec!["Server: the client is unreachable"]);
    assert_eq!(client.closed().map(|close| close.code), Some(1011));
}
