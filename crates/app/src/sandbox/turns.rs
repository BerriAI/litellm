//! The turns of a harness session (design §8.23.6, OD-13). A turn is driven by a task of its own,
//! so a client that leaves cannot strand it: the task interrupts the turn on the runner and settles
//! the seconds it ran, whoever is still listening.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use futures_util::{Stream, StreamExt};
use litellm_domain::ids::HarnessSessionId;
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, StopReason, TURN_LIMITS_REFUSED};
use litellm_domain::sandbox::session::HarnessSessionState;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::platform::{HarnessSessionRepo, SandboxProfileRepo, StoredHarnessSession};
use litellm_ports::sandbox::{HarnessRunner, HarnessTurnRequest, RunnerError};
use tokio::sync::mpsc;
use tokio_util::task::TaskTracker;

use super::billing::{SessionBilling, TurnReport};
use super::session::{CreateSession, SessionCaller, SessionError, SessionService, runner_error};

const EVENT_BUFFER: usize = 64;
const MAX_PATH_BYTES: usize = 1024;

pub type TurnEvents = Pin<Box<dyn Stream<Item = HarnessEventWire> + Send>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnInput {
    pub prompt: String,
    pub max_turns: Option<u32>,
    pub timeout_secs: Option<u32>,
}

/// What the gateway API offers on harness sessions.
pub trait HarnessFlows: Send + Sync {
    fn create(
        &self,
        caller: &SessionCaller,
        request: CreateSession,
    ) -> impl Future<Output = Result<StoredHarnessSession, SessionError>> + Send;

    fn get(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> impl Future<Output = Result<StoredHarnessSession, SessionError>> + Send;

    fn delete(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> impl Future<Output = Result<(), SessionError>> + Send;

    fn harnesses(
        &self,
        caller: &SessionCaller,
    ) -> impl Future<Output = Result<Vec<Harness>, SessionError>> + Send;

    /// Starts a turn. The events end with `Done`. Dropping the stream interrupts the turn.
    fn turn(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        input: TurnInput,
    ) -> impl Future<Output = Result<TurnEvents, SessionError>> + Send;

    fn answer_approval(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        approval_id: &str,
        allow: bool,
        reason: Option<String>,
    ) -> impl Future<Output = Result<(), SessionError>> + Send;

    /// Stops the turn in progress; an idle session has none.
    fn interrupt(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> impl Future<Output = Result<StoredHarnessSession, SessionError>> + Send;

    fn read_file(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        path: &str,
    ) -> impl Future<Output = Result<Vec<u8>, SessionError>> + Send;
}

pub struct HarnessTurns<S, P, R, G, C, K, L> {
    service: Arc<SessionService<S, P, R, G, C, K, L>>,
    tasks: TaskTracker,
}

impl<S, P, R, G, C, K, L> HarnessTurns<S, P, R, G, C, K, L> {
    pub fn new(
        service: Arc<SessionService<S, P, R, G, C, K, L>>,
        tasks: TaskTracker,
    ) -> HarnessTurns<S, P, R, G, C, K, L> {
        HarnessTurns { service, tasks }
    }
}

/// A path that names one file inside the workspace: relative, with plain segments only.
fn workspace_path_valid(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= MAX_PATH_BYTES
        && path.split('/').all(|segment| {
            !matches!(segment, "" | "." | "..")
                && segment
                    .chars()
                    .all(|c| !c.is_control() && !matches!(c, '\\' | '?' | '#'))
        })
}

fn lookup_error(error: RunnerError) -> SessionError {
    match error {
        RunnerError::Rejected(_) => SessionError::NotFound,
        other => runner_error(other),
    }
}

/// The runner refuses a turn whose `max_turns` is above the cap the session was created with, a
/// cap only the runner holds (ruling 125); that refusal is the client's to fix, not an outage.
fn turn_error(error: RunnerError) -> SessionError {
    match error {
        RunnerError::Rejected(code) if code == TURN_LIMITS_REFUSED => SessionError::Invalid(
            "max_turns and timeout_s must be at least 1 and within the session's caps".to_owned(),
        ),
        other => runner_error(other),
    }
}

fn failed(elapsed_ms: u64) -> HarnessEventWire {
    HarnessEventWire::Done {
        stop_reason: StopReason::RuntimeError,
        text: String::new(),
        native_session_id: None,
        elapsed_ms,
    }
}

struct Run {
    id: HarnessSessionId,
    org: litellm_domain::ids::OrgId,
    turn: u32,
    runner_instance: String,
    started: Instant,
}

async fn announce_failure(tx: &mpsc::Sender<HarnessEventWire>, run: &Run) {
    if tx.send(failed(run.elapsed_ms())).await.is_err() {
        tracing::debug!(event = "harness_turn_failure_not_delivered", session = %run.id);
    }
}

impl Run {
    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

impl<S, P, R, G, C, K, L> HarnessTurns<S, P, R, G, C, K, L>
where
    S: HarnessSessionRepo + 'static,
    P: SandboxProfileRepo + 'static,
    R: HarnessRunner + 'static,
    G: IdGen + 'static,
    C: Clock + 'static,
    K: SecretRng + 'static,
    L: SessionBilling + 'static,
{
    async fn settle(
        service: &SessionService<S, P, R, G, C, K, L>,
        caller: &SessionCaller,
        run: &Run,
        seconds: u64,
        interrupted: bool,
    ) {
        let report = TurnReport {
            turn: run.turn,
            seconds,
            runner_instance: run.runner_instance.clone(),
            interrupted,
        };
        if let Err(error) = service.end_turn(caller, run.id, &report).await {
            tracing::error!(event = "harness_turn_settlement_failed", session = %run.id, %error);
        }
    }

    async fn pump(
        service: Arc<SessionService<S, P, R, G, C, K, L>>,
        caller: SessionCaller,
        run: Run,
        mut events: litellm_ports::sandbox::HarnessEventStream,
        tx: mpsc::Sender<HarnessEventWire>,
    ) {
        let mut reported: Option<u64> = None;
        let mut interrupted = false;
        loop {
            tokio::select! {
                biased;
                () = tx.closed() => {
                    interrupted = true;
                    break;
                }
                next = events.next() => match next {
                    Some(Ok(event)) => {
                        let done = match &event {
                            HarnessEventWire::Done { elapsed_ms, .. } => Some(*elapsed_ms),
                            _ => None,
                        };
                        let delivered = tx.send(event).await.is_ok();
                        match (done, delivered) {
                            (Some(ms), _) => {
                                reported = Some(ms);
                                break;
                            }
                            (None, false) => {
                                interrupted = true;
                                break;
                            }
                            (None, true) => {}
                        }
                    }
                    Some(Err(error)) => {
                        tracing::warn!(event = "harness_turn_stream_failed", session = %run.id, %error);
                        announce_failure(&tx, &run).await;
                        break;
                    }
                    None => {
                        tracing::warn!(event = "harness_turn_stream_ended_early", session = %run.id);
                        announce_failure(&tx, &run).await;
                        break;
                    }
                }
            }
        }
        drop(events);
        if interrupted {
            tracing::info!(event = "harness_turn_client_disconnected", session = %run.id);
            if let Err(error) = service.runner().interrupt(run.org, run.id.ulid()).await {
                tracing::warn!(event = "harness_turn_interrupt_failed", session = %run.id, %error);
            }
        }
        let observed = run.elapsed_ms();
        let measured = reported.unwrap_or(observed);
        Self::settle(
            &service,
            &caller,
            &run,
            measured.div_ceil(1000),
            interrupted,
        )
        .await;
    }
}

impl<S, P, R, G, C, K, L> HarnessFlows for HarnessTurns<S, P, R, G, C, K, L>
where
    S: HarnessSessionRepo + 'static,
    P: SandboxProfileRepo + 'static,
    R: HarnessRunner + 'static,
    G: IdGen + 'static,
    C: Clock + 'static,
    K: SecretRng + 'static,
    L: SessionBilling + 'static,
{
    async fn create(
        &self,
        caller: &SessionCaller,
        request: CreateSession,
    ) -> Result<StoredHarnessSession, SessionError> {
        self.service.create(caller, request).await
    }

    async fn get(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> Result<StoredHarnessSession, SessionError> {
        self.service.get(caller, id).await
    }

    async fn delete(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> Result<(), SessionError> {
        self.service.delete(caller, id).await
    }

    async fn harnesses(&self, caller: &SessionCaller) -> Result<Vec<Harness>, SessionError> {
        self.service.harnesses(caller).await
    }

    async fn turn(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        input: TurnInput,
    ) -> Result<TurnEvents, SessionError> {
        let session = self
            .service
            .begin_turn(caller, id, input.timeout_secs)
            .await?;
        let run = Run {
            id,
            org: session.org,
            turn: session.billed_turns,
            runner_instance: session.runner_id.clone().unwrap_or_default(),
            started: Instant::now(),
        };
        let request = HarnessTurnRequest {
            session_id: id.ulid(),
            org: session.org,
            prompt: input.prompt,
            max_turns: input.max_turns,
            timeout_secs: input.timeout_secs,
        };
        let events = match self.service.runner().run_turn(&request).await {
            Ok(events) => events,
            Err(error) => {
                Self::settle(&self.service, caller, &run, 0, false).await;
                return Err(turn_error(error));
            }
        };
        let (tx, mut rx) = mpsc::channel(EVENT_BUFFER);
        self.tasks.spawn(Self::pump(
            Arc::clone(&self.service),
            caller.clone(),
            run,
            events,
            tx,
        ));
        Ok(Box::pin(futures_util::stream::poll_fn(move |cx| {
            rx.poll_recv(cx)
        })))
    }

    async fn answer_approval(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        approval_id: &str,
        allow: bool,
        reason: Option<String>,
    ) -> Result<(), SessionError> {
        let session = self.service.get(caller, id).await?;
        if session.owner_principal != caller.identity {
            return Err(SessionError::Forbidden);
        }
        if session.status != HarnessSessionState::Running {
            return Err(SessionError::NotFound);
        }
        self.service
            .runner()
            .answer_approval(session.org, id.ulid(), approval_id, allow, reason)
            .await
            .map_err(lookup_error)
    }

    async fn interrupt(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
    ) -> Result<StoredHarnessSession, SessionError> {
        let session = self.service.get(caller, id).await?;
        if session.status == HarnessSessionState::Running {
            self.service
                .runner()
                .interrupt(session.org, id.ulid())
                .await
                .map_err(runner_error)?;
        }
        Ok(session)
    }

    async fn read_file(
        &self,
        caller: &SessionCaller,
        id: HarnessSessionId,
        path: &str,
    ) -> Result<Vec<u8>, SessionError> {
        let session = self.service.get(caller, id).await?;
        if !workspace_path_valid(path) {
            return Err(SessionError::NotFound);
        }
        self.service
            .runner()
            .read_file(session.org, id.ulid(), path)
            .await
            .map_err(lookup_error)
    }
}
