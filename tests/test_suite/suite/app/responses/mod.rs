//! Stored Responses over the call pipeline (plan P4 Task 7; design §8.15, §8.18.4.5): creation,
//! storage and continuation, on the real admission stack and the real store.
//!
//! D2 exception (plan OD-8): the upstream is the typed `ResponsesProvider` stub
//! `rig::StubResp`. Its answers and usage are chosen by the tests and serve only to drive this
//! repository's state, arithmetic and control flow; it imitates no provider's bytes. The real
//! upstream is the live case `e2e::p4_responses_live`.

mod background;
mod cleanup;
mod compact;
mod continuation;
mod conversation;
mod create;
mod read;
mod recovery;

use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::auth::{Credentials, Principal};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::{CallResponse, ClientStream, ResponseBody, ResponsesEndpoint};
use litellm_app::responses::read::ResponsesRead;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::authz::Role;
use litellm_domain::ids::{DeploymentId, ModelGroupId, ResponseId};
use litellm_domain::responses::ResponseProtocol;
use litellm_domain::state::response::ResponseState;
use litellm_ports::responses::{ResponseRecord, ResponseRow};
use litellm_protocol::responses::Response;
use litellm_test_suite::tenant::GroupPolicy;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::inference::rig::{Api, Rig, STUB_RESPONSES, Scripted, closed_base};
use super::keys::{body, request};
use crate::app::admission::e2e::Setup;

pub(super) const MODEL: &str = "resp-model";
pub(super) const PRICED_MODEL: &str = "gpt-4o";

pub(super) struct World {
    pub(super) rig: Rig,
    pub(super) group: ModelGroupId,
    pub(super) deployment: DeploymentId,
}

pub(super) async fn world(case: &str) -> World {
    world_with(case, Vec::new()).await
}

pub(super) async fn world_with(
    case: &str,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
) -> World {
    let mut rig = Rig::open_full(case, Setup::default(), false, plugins).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    World {
        rig,
        group,
        deployment,
    }
}

pub(super) async fn create(
    rig: &Rig,
    body: Value,
) -> Result<CallResponse<ResponsesEndpoint>, AppError> {
    rig.pipeline::<ResponsesEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

/// A call made with another caller's key.
pub(super) async fn create_as(
    rig: &Rig,
    secret: &SecretValue,
    body: Value,
) -> Result<CallResponse<ResponsesEndpoint>, AppError> {
    let mut inbound = rig.inbound(body, &[]);
    inbound.creds = Some(Credentials::Bearer(secret.clone()));
    rig.pipeline::<ResponsesEndpoint>().run(inbound).await
}

pub(super) fn complete(response: CallResponse<ResponsesEndpoint>) -> Response {
    match response.body {
        ResponseBody::Complete(response) => response,
        ResponseBody::Stream(_) => panic!("a complete response was expected"),
    }
}

pub(super) fn streamed(response: CallResponse<ResponsesEndpoint>) -> ClientStream {
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

pub(super) fn id_of(response: &Response) -> ResponseId {
    ResponseId::from_str(&response.id).expect("the response carries a gateway id")
}

pub(super) async fn row(rig: &Rig, id: &ResponseId) -> Option<ResponseRow> {
    litellm_ports::responses::ResponseRepo::get(&rig.responses_repo, id)
        .await
        .unwrap()
}

pub(super) async fn count_rows(rig: &Rig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM responses"#)
        .fetch_one(&rig.stack.fx.h.pool)
        .await
        .unwrap()
}

pub(super) async fn count_items(rig: &Rig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM response_items"#)
        .fetch_one(&rig.stack.fx.h.pool)
        .await
        .unwrap()
}

/// The plaintext of the items of `hashes`.
pub(super) async fn items(rig: &Rig, row: &ResponseRow, outputs: bool) -> Vec<Value> {
    let hashes = if outputs {
        &row.output_items
    } else {
        &row.input_snapshot
    };
    rig.svc
        .responses
        .store
        .load_items(row.owner.team, hashes)
        .await
        .unwrap()
        .iter()
        .map(|item| serde_json::to_value(item).unwrap())
        .collect()
}

pub(super) async fn envelope(rig: &Rig, row: &ResponseRow) -> Value {
    rig.svc
        .responses
        .store
        .open_envelope(
            row.owner.team,
            &row.id,
            row.envelope
                .as_ref()
                .expect("a stored terminal has an envelope"),
        )
        .await
        .unwrap()
}

/// Writes a stored terminal row owned by the fixture's key owner.
pub(super) async fn seed(w: &World, id: ResponseId, state: ResponseState, depth: u32) {
    let fx = &w.rig.stack.fx;
    let sealed = w
        .rig
        .svc
        .responses
        .store
        .seal_envelope(fx.team, &id, &json!({ "status": state.name() }))
        .await
        .unwrap();
    let now = jiff::Timestamp::now();
    let record = ResponseRecord {
        id,
        team: fx.team,
        user: Some(fx.owner),
        service_account: None,
        key: w.rig.stack.key.key,
        model_group: w.group,
        origin_deployment: None,
        previous_response: None,
        depth,
        protocol: ResponseProtocol::Responses,
        background: false,
        status: state,
        input_snapshot: Vec::new(),
        output_items: Vec::new(),
        envelope: sealed,
        usage: None,
        created_at: now,
        expires_at: now
            .checked_add(jiff::SignedDuration::from_hours(24))
            .unwrap(),
    };
    litellm_ports::responses::ResponseRepo::persist_terminal(&w.rig.responses_repo, &record)
        .await
        .unwrap();
}

/// A key of another member of the caller's team.
pub(crate) async fn member_key(rig: &Rig, email: &str) -> SecretValue {
    let fx = &rig.stack.fx;
    let user = fx.h.user(email, None).await;
    let actor = fx.h.member(user, fx.org, Some(fx.team), Role::Member).await;
    fx.keys
        .create(
            &actor,
            request(fx.team, OwnerRef::User(user)),
            email,
            &body(email),
        )
        .await
        .unwrap()
        .secret
}

/// A key of a member of another team of the caller's organization.
pub(crate) async fn other_team_key(rig: &mut Rig, name: &str) -> SecretValue {
    let secret = {
        let fx = &rig.stack.fx;
        let team = fx.h.team(fx.org, name).await;
        let user = fx.h.user(&format!("{name}@example.test"), None).await;
        let actor = fx.h.member(user, fx.org, Some(team), Role::Member).await;
        fx.keys
            .create(
                &actor,
                request(team, OwnerRef::User(user)),
                name,
                &body(name),
            )
            .await
            .unwrap()
            .secret
    };
    let org = rig.org();
    rig.bump_org(org).await;
    rig.publish().await;
    secret
}

pub(super) async fn next_frame(body: &mut ClientStream) -> Option<String> {
    tokio::time::timeout(Duration::from_secs(20), body.next())
        .await
        .expect("the stream stalled")
        .map(|frame: Bytes| String::from_utf8_lossy(&frame).into_owned())
}

/// The JSON of the `data:` line of an SSE frame.
pub(super) fn data_of(frame: &str) -> Value {
    let line = frame
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("an event frame has a data line");
    serde_json::from_str(line).unwrap()
}

/// Waits until `n` operations are settled in the ledger.
pub(super) async fn settled(rig: &Rig, n: i64) {
    for _ in 0..500 {
        if rig.stack.in_state("settled").await >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{n} operations were not settled in time");
}

pub(super) fn message(text: &str) -> Value {
    json!({
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

/// The events of a whole streamed answer, the closing one carrying the final response.
pub(super) fn stream_of(text: &str, usage: &litellm_domain::usage::Usage) -> Vec<Scripted> {
    vec![
        Scripted::Chunk(json!({
            "type": "response.created",
            "response": {"id": "resp_upstream", "object": "response", "status": "in_progress",
                         "model": "stub", "output": []},
        })),
        Scripted::Chunk(json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
            "content_index": 0, "delta": text,
        })),
        Scripted::Chunk(json!({
            "type": "response.output_item.done", "output_index": 0, "item": message(text),
        })),
        Scripted::Chunk(json!({
            "type": "response.completed",
            "response": super::inference::rig::StubResp::answer(text),
        })),
        Scripted::Usage(usage.clone()),
    ]
}

pub(super) fn ask(input: &str) -> Value {
    json!({ "model": MODEL, "input": input })
}

/// The id of the response a `response.created` frame announces.
pub(super) fn id_of_event(frame: &str) -> ResponseId {
    ResponseId::from_str(
        data_of(frame)["response"]["id"]
            .as_str()
            .expect("the event names a response"),
    )
    .expect("the event carries a gateway id")
}

/// A world whose one deployment declares `params`.
pub(super) async fn world_declaring(
    case: &str,
    params: &litellm_domain::router::policy::DeploymentParams,
) -> World {
    let mut rig = Rig::open_full(case, Setup::default(), false, Vec::new()).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment_with(group, STUB_RESPONSES, closed_base(), PRICED_MODEL, params)
        .await;
    rig.publish().await;
    World {
        rig,
        group,
        deployment,
    }
}

/// The caller `secret` authenticates as.
pub(super) async fn principal(rig: &Rig, secret: &SecretValue) -> Arc<Principal> {
    let inbound = rig.inbound(json!({}), &[]);
    rig.svc
        .auth
        .authenticate_inference(Some(&Credentials::Bearer(secret.clone())), &inbound.ctx)
        .await
        .expect("the key authenticates")
}

pub(super) fn reader(rig: &Rig) -> ResponsesRead<Api> {
    ResponsesRead::new(Arc::clone(&rig.svc))
}

/// A background resource that is still generating, owned by the fixture's key owner, whose frozen
/// input is `inputs` (one user message each).
pub(super) async fn insert_generating(w: &World, id: ResponseId, status: &str, inputs: &[&str]) {
    let fx = &w.rig.stack.fx;
    let items: Vec<litellm_protocol::responses::Item> = inputs
        .iter()
        .map(|text| serde_json::from_value(json!({"role": "user", "content": text})).unwrap())
        .collect();
    let hashes = w
        .rig
        .svc
        .responses
        .store
        .put_items(fx.team, &items)
        .await
        .unwrap();
    sqlx::query!(
        "INSERT INTO responses (id, team_id, owner_user_id, key_id, model_group_id, protocol, \
             background, status, input_snapshot, expires_at) \
         VALUES ($1, $2, $3, $4, $5, 'responses', true, $6, $7, now() + interval '1 hour')",
        id.to_string(),
        litellm_infra_postgres::ids::to_uuid(fx.team.ulid()),
        litellm_infra_postgres::ids::to_uuid(fx.owner.ulid()),
        litellm_infra_postgres::ids::to_uuid(w.rig.stack.key.key.ulid()),
        litellm_infra_postgres::ids::to_uuid(w.group.ulid()),
        status,
        serde_json::to_value(&hashes).unwrap()
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
}

/// Moves the expiry of a stored resource into the past.
pub(super) async fn expire(rig: &Rig, id: &ResponseId) {
    sqlx::query!(
        "UPDATE responses SET expires_at = now() - interval '1 hour' WHERE id = $1",
        id.to_string()
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
}

/// A world whose team may make `rpm` requests a minute.
pub(super) async fn world_limited(case: &str, rpm: u64) -> World {
    let setup = Setup {
        team_policy: Some(crate::app::admission::e2e::policy(
            None,
            Some(crate::app::admission::e2e::rates(
                Some(rpm),
                Some(100_000),
                Some(5),
            )),
        )),
        ..Setup::default()
    };
    world_setup(case, setup).await
}

/// A world over the admission stack `setup` describes.
pub(super) async fn world_setup(case: &str, setup: Setup) -> World {
    let mut rig = Rig::open_full(case, setup, false, Vec::new()).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    World {
        rig,
        group,
        deployment,
    }
}
