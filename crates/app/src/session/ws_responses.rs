//! WebSocket `/v1/responses` (design §8.18.4.3): a Session whose turns are Responses calls.
//! The session holds one concurrency permit; every `response.create` frame is a complete Call
//! (steps 2 to 9 of §4.2) counted as a turn, settled on its own. The model is fixed by the first
//! frame or by `?model=`, turns run one at a time, and a frame that admission or a plugin
//! refuses never reaches an upstream and leaves one `audit_log` row with amount 0 instead of a
//! ledger row.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::ids::{EventId, ModelGroupId, RequestId};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::session::limits::LimitHit;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::tenancy::AuditActorKind;
use serde_json::{Map, Value, json};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::engine::error_code;
use super::{ClientSocket, SESSION_LIMIT_CODE, SessionEnd, SessionInbound, SessionSummary};
use crate::admission::{AdmissionShape, CallPlan, Ticket};
use crate::auth::{Credentials, Principal, RequestContext, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallPipeline, CallResponse, ClientStream, Inbound, PipelineServices, ResponseBody,
    ResponsesEndpoint, settle_with_retries, unique_keys,
};
use crate::router::group_row;

const FRAME_TYPE: &str = "response.create";
const ACTIVE_RESPONSE: &str = "conversation_already_has_active_response";
const MIN_DURATION: Duration = Duration::from_secs(60);
const MAX_DURATION: Duration = Duration::from_secs(7200);

/// The limits of one WebSocket Responses session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsResponsesConfig {
    duration: Duration,
    idle: Duration,
}

impl WsResponsesConfig {
    /// `None` when `duration` is outside 60 to 7200 seconds or `idle` is zero.
    pub fn new(duration: Duration, idle: Duration) -> Option<WsResponsesConfig> {
        ((MIN_DURATION..=MAX_DURATION).contains(&duration) && !idle.is_zero())
            .then_some(WsResponsesConfig { duration, idle })
    }
}

impl Default for WsResponsesConfig {
    fn default() -> WsResponsesConfig {
        WsResponsesConfig {
            duration: Duration::from_secs(3600),
            idle: Duration::from_secs(600),
        }
    }
}

struct Fixed {
    name: String,
}

enum Turn {
    Idle,
    Starting {
        run: JoinHandle<Result<CallResponse<ResponsesEndpoint>, AppError>>,
        frame: u32,
        request: RequestId,
    },
    Streaming(ClientStream),
}

enum TurnEvent {
    Started {
        result: Box<Result<CallResponse<ResponsesEndpoint>, AppError>>,
        frame: u32,
        request: RequestId,
    },
    Item(Option<Bytes>),
}

enum Step {
    Shutdown,
    ClientGone,
    Frame(Bytes),
    Turn(TurnEvent),
    Timer,
}

/// Who a session belongs to, for the records of its rejected frames.
#[derive(Clone)]
struct Who {
    principal: Arc<Principal>,
    session: RequestId,
}

struct Live {
    principal: Arc<Principal>,
    request_id: RequestId,
    creds: Option<Credentials>,
    ctx: RequestContext,
    cancel: CancellationToken,
    fixed: Option<Fixed>,
    permit: Option<Ticket>,
    frames: u32,
    turns: u32,
    turn: Turn,
    started: Instant,
    last_activity: Instant,
}

pub struct WsResponsesEndpoint<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    cfg: WsResponsesConfig,
    audit: Arc<dyn AuditSink>,
    pipeline: Arc<CallPipeline<ResponsesEndpoint, A>>,
}

impl Live {
    fn who(&self) -> Who {
        Who {
            principal: Arc::clone(&self.principal),
            session: self.request_id,
        }
    }
}

impl<A: ApiAuthentication + 'static> WsResponsesEndpoint<A> {
    pub fn new(
        svc: Arc<PipelineServices<A>>,
        cfg: WsResponsesConfig,
        audit: Arc<dyn AuditSink>,
    ) -> WsResponsesEndpoint<A> {
        WsResponsesEndpoint {
            pipeline: Arc::new(CallPipeline::with_shape(
                Arc::clone(&svc),
                AdmissionShape::TURN,
            )),
            svc,
            cfg,
            audit,
        }
    }

    /// Runs one session to its end. A session that cannot be opened tells the client in an error
    /// event, holds nothing and returns the error.
    pub async fn run(
        &self,
        inbound: SessionInbound,
        mut client: ClientSocket,
    ) -> Result<SessionSummary, AppError> {
        let span = tracing::info_span!("ws_responses", request_id = %inbound.request_id);
        async {
            match self.open(&inbound).await {
                Ok(mut live) => Ok(self.drive(&mut live, &mut client, &inbound.cancel).await),
                Err(error) => {
                    tracing::warn!(event = "ws_responses_refused", %error);
                    if client.outgoing.send(error_event(&error)).await.is_err() {
                        tracing::debug!(event = "ws_responses_client_gone_before_open");
                    }
                    Err(error)
                }
            }
        }
        .instrument(span)
        .await
    }

    async fn open(&self, inbound: &SessionInbound) -> Result<Live, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::SESSION)
            .await?;
        let mut live = Live {
            principal,
            request_id: inbound.request_id,
            creds: inbound.creds.clone(),
            ctx: inbound.ctx.clone(),
            cancel: inbound.cancel.child_token(),
            fixed: None,
            permit: None,
            frames: 0,
            turns: 0,
            turn: Turn::Idle,
            started: Instant::now(),
            last_activity: Instant::now(),
        };
        let named = inbound
            .query
            .iter()
            .find(|(name, _)| name == "model")
            .map(|(_, value)| value.as_str());
        if let Some(name) = named {
            self.fix_model(&mut live, name).await?;
        }
        Ok(live)
    }

    /// Fixes the session's model and takes the session's permit with the group it names.
    async fn fix_model(&self, live: &mut Live, name: &str) -> Result<(), AppError> {
        let svc = &*self.svc;
        let snapshot = svc.snapshot.load();
        let requested = match resolve_requested_model(&snapshot, &live.principal, name) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        group_row(&snapshot, &live.principal, requested.group)
            .and_then(|row| row.settings.as_ref())
            .ok_or(AppError::ModelNotFound)?;
        let ticket = svc
            .admission
            .admit(
                &live.principal,
                AdmissionShape::SESSION,
                session_plan(requested.group),
            )
            .await?;
        live.permit = Some(ticket);
        live.fixed = Some(Fixed {
            name: name.to_owned(),
        });
        Ok(())
    }

    async fn drive(
        &self,
        live: &mut Live,
        client: &mut ClientSocket,
        cancel: &CancellationToken,
    ) -> SessionSummary {
        let end = loop {
            let wake = self.next_wake(live);
            let step = tokio::select! {
                biased;
                () = cancel.cancelled() => Step::Shutdown,
                frame = client.incoming.recv() => match frame {
                    None => Step::ClientGone,
                    Some(frame) => Step::Frame(frame),
                },
                event = advance(&mut live.turn) => Step::Turn(event),
                () = tokio::time::sleep_until(wake) => Step::Timer,
            };
            let ended = match step {
                Step::Shutdown => {
                    let frame =
                        protocol_error(503, "gateway_shutdown", "the gateway is shutting down");
                    send(client, frame).await;
                    Some(SessionEnd::Shutdown)
                }
                Step::ClientGone => Some(SessionEnd::ClientClosed),
                Step::Frame(frame) => self.on_frame(live, client, frame).await,
                Step::Turn(event) => self.on_turn(live, client, event).await,
                Step::Timer => match self.limit_hit(live) {
                    Some(hit) => self.limit_end(client, hit).await,
                    None => None,
                },
            };
            if let Some(end) = ended {
                break end;
            }
        };
        self.release(live).await;
        SessionSummary {
            turns: live.turns,
            end,
        }
    }

    fn next_wake(&self, live: &Live) -> Instant {
        let total = live.started + self.cfg.duration;
        match live.turn {
            Turn::Idle => total.min(live.last_activity + self.cfg.idle),
            _ => total,
        }
    }

    fn limit_hit(&self, live: &Live) -> Option<LimitHit> {
        if live.started.elapsed() >= self.cfg.duration {
            Some(LimitHit::MaxDuration)
        } else if matches!(live.turn, Turn::Idle) && live.last_activity.elapsed() >= self.cfg.idle {
            Some(LimitHit::Idle)
        } else {
            None
        }
    }

    async fn limit_end(&self, client: &ClientSocket, hit: LimitHit) -> Option<SessionEnd> {
        let frame = protocol_error(429, SESSION_LIMIT_CODE, hit.message());
        send(client, frame).await;
        Some(SessionEnd::Limit(hit))
    }

    async fn on_frame(
        &self,
        live: &mut Live,
        client: &ClientSocket,
        raw: Bytes,
    ) -> Option<SessionEnd> {
        live.last_activity = Instant::now();
        let mut body = match parse_frame(&raw) {
            Ok(body) => body,
            Err(frame) => return tell(client, frame).await,
        };
        if !matches!(live.turn, Turn::Idle) {
            let frame = protocol_error(
                409,
                ACTIVE_RESPONSE,
                "the conversation already has an active response",
            );
            return tell(client, frame).await;
        }
        let frame = live.frames;
        live.frames = live.frames.saturating_add(1);
        let request = RequestId::from_ulid(self.svc.ids.ulid());
        let named = body.get("model").and_then(Value::as_str).map(str::to_owned);
        let held = live.fixed.as_ref().map(|fixed| fixed.name.clone());
        let model = match (held, named) {
            (Some(held), None) => held,
            (Some(held), Some(named)) if named == held => named,
            (Some(_), Some(_)) => {
                let frame = protocol_error(
                    400,
                    "model_change_not_allowed",
                    "the model of a session is fixed by its first frame",
                );
                return tell(client, frame).await;
            }
            (None, Some(named)) => {
                if let Err(error) = self.fix_model(live, &named).await {
                    return self
                        .reject(live.who(), client, (frame, request), error)
                        .await;
                }
                named
            }
            (None, None) => {
                let frame = protocol_error(400, "invalid_request_error", "the frame needs a model");
                return tell(client, frame).await;
            }
        };
        body.insert("model".to_owned(), Value::String(model));
        body.insert("stream".to_owned(), Value::Bool(true));
        let Ok(encoded) = serde_json::to_vec(&Value::Object(body)) else {
            let error = AppError::Internal("frame encoding");
            return self
                .reject(live.who(), client, (frame, request), error)
                .await;
        };
        let inbound = Inbound {
            creds: live.creds.clone(),
            ctx: live.ctx.clone(),
            headers: Vec::new(),
            api_version: None,
            body: Bytes::from(encoded),
            request_id: request,
            trace: None,
            cancel: live.cancel.child_token(),
        };
        let pipeline = Arc::clone(&self.pipeline);
        let run = self
            .svc
            .tasks
            .spawn(async move { pipeline.run(inbound).await }.instrument(tracing::Span::current()));
        live.turn = Turn::Starting {
            run,
            frame,
            request,
        };
        None
    }

    async fn on_turn(
        &self,
        live: &mut Live,
        client: &ClientSocket,
        event: TurnEvent,
    ) -> Option<SessionEnd> {
        live.last_activity = Instant::now();
        match event {
            TurnEvent::Started {
                result,
                frame,
                request,
            } => {
                live.turn = Turn::Idle;
                match *result {
                    Ok(CallResponse {
                        body: ResponseBody::Stream(stream),
                        ..
                    }) => {
                        live.turn = Turn::Streaming(stream);
                        None
                    }
                    Ok(CallResponse {
                        body: ResponseBody::Complete(response),
                        ..
                    }) => {
                        live.turns = live.turns.saturating_add(1);
                        let event = json!({"type": "response.completed", "response": response});
                        tell(client, Bytes::from(event.to_string())).await
                    }
                    Err(error) => {
                        self.reject(live.who(), client, (frame, request), error)
                            .await
                    }
                }
            }
            TurnEvent::Item(Some(frame)) => match event_data(&frame) {
                Some(data) => tell(client, data).await,
                None => None,
            },
            TurnEvent::Item(None) => {
                live.turn = Turn::Idle;
                live.turns = live.turns.saturating_add(1);
                None
            }
        }
    }

    /// A frame that did not become a call: the client reads why, and a refusal by admission or a
    /// plugin leaves its audit row.
    async fn reject(
        &self,
        who: Who,
        client: &ClientSocket,
        (frame, request): (u32, RequestId),
        error: AppError,
    ) -> Option<SessionEnd> {
        tracing::warn!(event = "ws_frame_rejected", frame, %request, code = error_code(&error), %error);
        if refused_before_upstream(&error) {
            self.audit_rejection(&who, frame, request, &error).await;
        }
        tell(client, error_event(&error)).await
    }

    async fn audit_rejection(&self, who: &Who, frame: u32, request: RequestId, error: &AppError) {
        let (actor_kind, actor_id) = match who.principal.key {
            Some(key) => (AuditActorKind::Key, key.to_string()),
            None => (AuditActorKind::System, "ws_responses".to_owned()),
        };
        let entry = AuditEntry {
            id: EventId::new(self.svc.ids.ulid()),
            actor_kind,
            actor_id,
            action: "ws_frame_rejected",
            target_kind: "response_session",
            target_id: who.session.to_string(),
            org: Some(who.principal.org),
            details: json!({
                "request_id": request.to_string(),
                "frame_index": frame,
                "reason": error_code(error),
                "amount": "0",
            }),
        };
        if let Err(failure) = self.audit.record(entry).await {
            tracing::error!(event = "ws_frame_audit_failed", %failure);
        }
    }

    /// The end of every session: the turn in flight is dropped (the pipeline settles what the
    /// client saw) and the permit is released.
    async fn release(&self, live: &mut Live) {
        live.cancel.cancel();
        live.turn = Turn::Idle;
        let Some(ticket) = live.permit.take() else {
            return;
        };
        if let Err(error) = settle_with_retries(
            &*self.svc.admission,
            self.svc.cfg.settle_retries,
            ticket,
            Vec::new(),
            0,
        )
        .await
        {
            tracing::error!(event = "ws_responses_permit_release_failed", %error);
        }
    }
}

async fn advance(turn: &mut Turn) -> TurnEvent {
    match turn {
        Turn::Idle => std::future::pending().await,
        Turn::Starting {
            run,
            frame,
            request,
        } => {
            let result = run
                .await
                .unwrap_or(Err(AppError::Internal("the call task failed")));
            TurnEvent::Started {
                result: Box::new(result),
                frame: *frame,
                request: *request,
            }
        }
        Turn::Streaming(stream) => TurnEvent::Item(stream.next().await),
    }
}

/// The frame's request body: a JSON object of type `response.create`, with no repeated key (the
/// body the pipeline reads is the one the frame was judged by).
fn parse_frame(raw: &[u8]) -> Result<Map<String, Value>, Bytes> {
    let invalid = |code: &str, message: &str| protocol_error(400, code, message);
    unique_keys(raw).map_err(|reason| invalid("invalid_request_error", &reason))?;
    let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(raw) else {
        return Err(invalid("invalid_event", "the frame is not a JSON object"));
    };
    match object.remove("type") {
        Some(Value::String(kind)) if kind == FRAME_TYPE => Ok(object),
        _ => Err(invalid(
            "unknown_event_type",
            "only response.create frames are accepted",
        )),
    }
}

/// Whether admission, authentication, a plugin or the request itself refused the frame, so that
/// no upstream was called for it.
fn refused_before_upstream(error: &AppError) -> bool {
    matches!(
        error,
        AppError::Auth(_)
            | AppError::Control(_)
            | AppError::InvalidRequest { .. }
            | AppError::Admission(_)
            | AppError::ModelNotFound
            | AppError::ModelUnavailable { .. }
            | AppError::NotFound
            | AppError::Plugin(_)
            | AppError::PluginAborted
            | AppError::Bridge(_)
            | AppError::ConversationNotSupported
            | AppError::BackgroundRequiresStore
            | AppError::UnsupportedMediaType
    )
}

fn session_plan(group: ModelGroupId) -> CallPlan {
    CallPlan {
        captured_model: None,
        served_group: group,
        deployment: None,
        provider: None,
        tags: Vec::new(),
        requested_class: None,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
        input: InputTokens {
            uncached: 0,
            cache_read: 0,
        },
        max_output: 0,
        unboundable: None,
        n: 1,
        ops: Vec::new(),
        admit_effects: Vec::new(),
    }
}

fn status_of(error: &AppError) -> u16 {
    match error {
        AppError::Auth(_) => 401,
        AppError::ModelNotFound | AppError::NotFound => 404,
        AppError::Admission(crate::admission::AdmissionFailure::RateLimited(_)) => 429,
        AppError::Admission(crate::admission::AdmissionFailure::BudgetExceeded { .. }) => 402,
        other if other.is_client_fault() => 400,
        _ => 500,
    }
}

fn error_event(error: &AppError) -> Bytes {
    protocol_error(status_of(error), error_code(error), &error.client_message())
}

fn protocol_error(status: u16, code: &str, message: &str) -> Bytes {
    let kind = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    Bytes::from(
        json!({
            "type": "error",
            "status": status,
            "error": {"type": kind, "code": code, "message": message},
        })
        .to_string(),
    )
}

/// The JSON of one server-sent event; keepalive comments and the end marker carry none.
fn event_data(frame: &[u8]) -> Option<Bytes> {
    let text = std::str::from_utf8(frame).ok()?;
    let lines: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| data.strip_prefix(' ').unwrap_or(data))
        .collect();
    if lines.is_empty() {
        return None;
    }
    let joined = lines.join("\n");
    (joined != "[DONE]").then(|| Bytes::from(joined))
}

async fn send(client: &ClientSocket, frame: Bytes) -> bool {
    client.outgoing.send(frame).await.is_ok()
}

/// Sends `frame`; the session ends when the client is gone.
async fn tell(client: &ClientSocket, frame: Bytes) -> Option<SessionEnd> {
    if send(client, frame).await {
        None
    } else {
        Some(SessionEnd::ClientClosed)
    }
}
