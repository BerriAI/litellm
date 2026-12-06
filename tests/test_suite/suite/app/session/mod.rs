//! The session engine on real PostgreSQL and Redis (plan P4 Task 10; design §8.18.5): the world
//! of a realtime deployment behind a typed upstream stub, a client socket and the ledger rows of
//! each turn window.

mod limits;
mod realtime;
mod stub;
mod ws_responses;

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use litellm_app::error::AppError;
use litellm_app::session::{
    AllowAll, ClientSocket, SessionConfig, SessionEndpoint, SessionPipeline, SessionSummary,
    TranscriptionCheck,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{OperationId, RequestId};
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub(crate) use stub::{STUB_REALTIME, StubRealtimeProvider};

use super::admission::e2e::Setup;
use super::inference::rig::{Api, Rig, closed_base};

pub(super) use stub::{response_created, response_done, response_done_without_usage, text_usage};

/// The real catalog row the OpenAI cases price against.
pub(super) const MODEL: &str = "gpt-realtime";

pub(super) struct World {
    pub(super) rig: Rig,
    /// The one deployment of the `realtime` group (the rig seeds another one for its own group).
    pub(super) deployment: litellm_domain::ids::DeploymentId,
}

impl World {
    /// A group `realtime` served by one stub deployment of `model`, capped at `cap` output tokens.
    pub(super) async fn open(case: &str, setup: Setup, model: &str, cap: Option<u32>) -> World {
        let params = DeploymentParams {
            max_response_output_tokens: cap.and_then(std::num::NonZeroU32::new),
            ..DeploymentParams::default()
        };
        World::open_with(case, setup, model, &params).await
    }

    /// A group `realtime` served by one stub deployment of `model` with `params`.
    pub(super) async fn open_with(
        case: &str,
        setup: Setup,
        model: &str,
        params: &DeploymentParams,
    ) -> World {
        let mut rig = Rig::open(case, setup).await;
        let group = rig
            .group("realtime", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let deployment = rig
            .deployment_with(group, STUB_REALTIME, closed_base(), model, params)
            .await;
        rig.publish().await;
        World { rig, deployment }
    }

    pub(super) fn stub(&self) -> &Arc<StubRealtimeProvider> {
        &self.rig.stub_realtime
    }

    /// Starts a session over `S` and returns it running.
    pub(super) fn start<S: SessionEndpoint>(
        &self,
        cfg: SessionConfig,
        query: &[(&str, &str)],
    ) -> Running {
        self.start_with::<S>(Arc::new(AllowAll), cfg, query)
    }

    pub(super) fn start_with<S: SessionEndpoint>(
        &self,
        check: Arc<dyn TranscriptionCheck>,
        cfg: SessionConfig,
        query: &[(&str, &str)],
    ) -> Running {
        let mut inbound = self.rig.session_inbound(query);
        if !query.iter().any(|(name, _)| *name == "model") {
            inbound
                .query
                .push(("model".to_owned(), "realtime".to_owned()));
        }
        let request = inbound.request_id;
        let cancel = inbound.cancel.clone();
        let pipe = SessionPipeline::<S, Api>::new(Arc::clone(&self.rig.svc), cfg, check);
        let (to_gateway, incoming) = mpsc::channel(64);
        let (outgoing, from_gateway) = mpsc::channel(64);
        let socket = ClientSocket { incoming, outgoing };
        let task = tokio::spawn(async move { pipe.run(inbound, socket).await });
        Running {
            task,
            request,
            cancel,
            client: Client {
                to_gateway: Some(to_gateway),
                from_gateway,
            },
        }
    }

    /// The ledger rows of the windows of `request`, by turn.
    pub(super) async fn ops(&self, request: RequestId) -> Vec<OpRow> {
        sqlx::query!(
            r#"SELECT id, part_index, state, settlement_basis, settled_amount, evidence,
                      xmin::text::bigint AS "writer!"
                 FROM billing_operations WHERE request_id = $1 ORDER BY part_index"#,
            to_uuid(request.ulid())
        )
        .fetch_all(self.rig.pg())
        .await
        .unwrap()
        .into_iter()
        .map(|row| OpRow {
            id: OperationId::new(litellm_infra_postgres::ids::from_uuid(row.id)),
            part: row.part_index,
            state: row.state,
            basis: row.settlement_basis,
            amount: row.settled_amount,
            evidence: row.evidence,
            writer: row.writer,
        })
        .collect()
    }

    /// Waits until the rows of `request` satisfy `done`, and returns them.
    pub(super) async fn until(
        &self,
        request: RequestId,
        what: &str,
        done: impl Fn(&[OpRow]) -> bool,
    ) -> Vec<OpRow> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        loop {
            let rows = self.ops(request).await;
            if done(&rows) {
                return rows;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {what}: {rows:?}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    pub(super) async fn close(self) {
        self.rig.close().await;
    }
}

#[derive(Debug, Clone)]
pub(super) struct OpRow {
    pub(super) id: OperationId,
    pub(super) part: i64,
    pub(super) state: String,
    pub(super) basis: Option<String>,
    pub(super) amount: Option<Decimal>,
    pub(super) evidence: Option<Value>,
    pub(super) writer: i64,
}

impl OpRow {
    pub(super) fn settled_as(&self, basis: &str) -> bool {
        self.state == "settled" && self.basis.as_deref() == Some(basis)
    }
}

pub(super) struct Running {
    pub(super) task: JoinHandle<Result<SessionSummary, AppError>>,
    pub(super) request: RequestId,
    pub(super) cancel: tokio_util::sync::CancellationToken,
    pub(super) client: Client,
}

impl Running {
    pub(super) async fn finished(&mut self) -> Result<SessionSummary, AppError> {
        tokio::time::timeout(Duration::from_secs(20), &mut self.task)
            .await
            .expect("the session ended in time")
            .expect("the session task did not panic")
    }
}

pub(super) struct Client {
    to_gateway: Option<mpsc::Sender<Bytes>>,
    pub(super) from_gateway: mpsc::Receiver<Bytes>,
}

impl Client {
    pub(super) async fn send(&self, frame: Value) {
        self.to_gateway
            .as_ref()
            .expect("the client is connected")
            .send(Bytes::from(frame.to_string()))
            .await
            .unwrap();
    }

    pub(super) async fn send_raw(&self, frame: &str) {
        self.to_gateway
            .as_ref()
            .expect("the client is connected")
            .send(Bytes::from(frame.to_owned()))
            .await
            .unwrap();
    }

    /// The client goes away.
    pub(super) fn disconnect(&mut self) {
        self.to_gateway.take();
    }

    /// The next frame the client receives.
    pub(super) async fn next(&mut self) -> Value {
        let frame = tokio::time::timeout(Duration::from_secs(20), self.from_gateway.recv())
            .await
            .expect("a frame arrived in time")
            .expect("the gateway kept the socket open");
        serde_json::from_slice(&frame).unwrap()
    }
}

pub(super) fn audio(seconds: usize) -> Value {
    use base64::Engine;
    let pcm = vec![0u8; 48_000 * seconds];
    serde_json::json!({
        "type": "input_audio_buffer.append",
        "audio": base64::engine::general_purpose::STANDARD.encode(pcm),
    })
}

pub(super) fn user_text(text: &str) -> Value {
    serde_json::json!({
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
    })
}
