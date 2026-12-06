//! The call pipeline hands the resources a request references to the router (plan P4 Task 12's
//! owed pipeline-level test, written with Task 13; design §8.18.7.3).
//!
//! No endpoint of the product yet produces `Prepared.resources`, so the endpoint here is chat
//! with one hook: `prepare` resolves the `file_id` the request carries through the real resource
//! service, the way a media or vector store endpoint will. The rows, the bindings, the ownership
//! check, the freeze of the request and the router run for real.

use std::collections::BTreeSet;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_app::auth::{Credentials, Principal};
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallEndpoint, CallPipeline, ChatEndpoint, PipelineServices, Prepared, ResponseBody,
};
use litellm_app::resources::{Activation, CreateSpec};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::commit::EventKind;
use litellm_domain::state::managed_resource::MinBindings;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::chat;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::Kind;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Api, Rig, STUB, closed_base};
use crate::support::bounded;

const PRICED: &str = "gpt-4o";
const MODEL: &str = "res-pipe";

struct FileChat;

impl CallEndpoint for FileChat {
    type Req = chat::Request;
    type Resp = chat::Response;
    type Chunk = chat::Chunk;
    const PROTOCOL: Protocol = Protocol::Chat;
    const DONE: Option<&'static [u8]> = <ChatEndpoint as CallEndpoint>::DONE;

    fn unknown_keys(req: &chat::Request) -> Vec<String> {
        ChatEndpoint::unknown_keys(req)
    }

    fn model(req: &chat::Request) -> &str {
        ChatEndpoint::model(req)
    }

    fn max_tokens(req: &chat::Request) -> Option<u64> {
        ChatEndpoint::max_tokens(req)
    }

    fn n(req: &chat::Request) -> u32 {
        ChatEndpoint::n(req)
    }

    fn stream(req: &chat::Request) -> bool {
        ChatEndpoint::stream(req)
    }

    fn output_cap_param(req: &chat::Request) -> &'static str {
        ChatEndpoint::output_cap_param(req)
    }

    fn set_output_cap(req: &mut chat::Request, cap: u64, param: &str) {
        ChatEndpoint::set_output_cap(req, cap, param);
    }

    fn frozen_body(req: &chat::Request) -> FrozenBody {
        ChatEndpoint::frozen_body(req)
    }

    fn identities(req: &chat::Request) -> RequestIdentities {
        ChatEndpoint::identities(req)
    }

    fn prefix_messages(req: &chat::Request) -> Vec<Vec<u8>> {
        ChatEndpoint::prefix_messages(req)
    }

    fn estimate_text(req: &chat::Request) -> String {
        ChatEndpoint::estimate_text(req)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, chat::Request>,
    ) -> Option<CallResult<'a, chat::Response, chat::Chunk>> {
        ChatEndpoint::invoke(ports, call)
    }

    fn kind(chunk: &chat::Chunk) -> EventKind {
        ChatEndpoint::kind(chunk)
    }

    fn event_name(chunk: &chat::Chunk) -> Option<String> {
        ChatEndpoint::event_name(chunk)
    }

    fn generated_text(chunk: &chat::Chunk, out: &mut String) {
        ChatEndpoint::generated_text(chunk, out);
    }

    fn observed_input(chunk: &chat::Chunk) -> Option<u64> {
        ChatEndpoint::observed_input(chunk)
    }

    fn requested_usage(req: &chat::Request) -> bool {
        ChatEndpoint::requested_usage(req)
    }

    fn inject_usage(req: &mut chat::Request) {
        ChatEndpoint::inject_usage(req);
    }

    fn strip_usage(chunk: chat::Chunk) -> Option<chat::Chunk> {
        ChatEndpoint::strip_usage(chunk)
    }

    fn mock_response(
        req: &chat::Request,
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<chat::Response, serde_json::Error> {
        ChatEndpoint::mock_response(req, model, mock, id, created)
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Vec<chat::Chunk>, serde_json::Error> {
        ChatEndpoint::mock_chunks(model, mock, id, created)
    }

    fn prepare<'a, A: litellm_app::identity::api_auth::ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        _group: ModelGroupId,
        req: chat::Request,
    ) -> BoxFuture<'a, Result<Prepared<chat::Request>, AppError>> {
        Box::pin(async move {
            let referenced: Vec<String> = req
                .extra
                .get("file_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .into_iter()
                .collect();
            let resources = svc.resources.resolve_refs(&referenced, principal).await?;
            let mut prepared = Prepared::unchanged(req);
            prepared.resources = resources;
            Ok(prepared)
        })
    }
}

struct World {
    rig: Rig,
    unbound: DeploymentId,
    bound: DeploymentId,
    file: String,
    pipe: CallPipeline<FileChat, Api>,
}

async fn world(case: &str) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let first = rig.deployment(group, STUB, closed_base(), PRICED).await;
    let second = rig.deployment(group, STUB, closed_base(), PRICED).await;
    // The rig's router draws 0 and serves the first deployment in snapshot (id) order, and ids
    // made within one millisecond are not ordered by creation: the copy is withheld from the one
    // an unreferenced call is served by.
    let (unbound, bound) = (first.min(second), first.max(second));
    rig.publish().await;
    let kind = Arc::new(Kind::default());
    kind.fail_create_on(unbound);
    let owner = crate::app::responses::principal(&rig, &rig.stack.key.secret).await;
    let spec = CreateSpec {
        groups: vec![group],
        min: MinBindings::Any,
        purpose: None,
        metadata: json!({}),
        bytes: Some(1),
        expires_at: None,
        parent: None,
        activation: Activation::Now,
    };
    let made = rig
        .svc
        .resources
        .create(&*kind, &owner, spec, &"x".to_owned())
        .await
        .unwrap();
    let pipe = CallPipeline::<FileChat, Api>::new(Arc::clone(&rig.svc));
    World {
        rig,
        unbound,
        bound,
        file: made.record.id.to_string(),
        pipe,
    }
}

fn request(file: Option<&str>) -> Value {
    let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    if let Some(file) = file {
        body["file_id"] = json!(file);
    }
    body
}

async fn served_by(w: &World, body: Value) -> Result<Option<DeploymentId>, AppError> {
    let out = w.pipe.run(w.rig.inbound(body, &[])).await?;
    assert!(matches!(out.body, ResponseBody::Complete(_)));
    Ok(out.headers.deployment)
}

#[tokio::test]
async fn a_referenced_resource_limits_the_call_to_deployments_with_an_active_binding() {
    bounded(async {
        let w = world("res_pipeline_filter").await;
        let mut open = BTreeSet::new();
        for _ in 0..40 {
            open.insert(served_by(&w, request(None)).await.unwrap().unwrap());
        }
        assert!(
            open.contains(&w.unbound),
            "without a reference the router serves from the deployment that holds no copy: {open:?}"
        );
        for _ in 0..40 {
            let served = served_by(&w, request(Some(&w.file))).await.unwrap();
            assert_eq!(
                served,
                Some(w.bound),
                "only the deployment whose binding is active may be chosen"
            );
        }
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_resource_of_another_team_is_not_found_before_any_deployment_is_tried() {
    bounded(async {
        let mut w = world("res_pipeline_foreign").await;
        let other = crate::app::responses::other_team_key(&mut w.rig, "pipeline-other").await;
        let mut inbound = w.rig.inbound(request(Some(&w.file)), &[]);
        inbound.creds = Some(Credentials::Bearer(other));
        let error = w.pipe.run(inbound).await.err().unwrap();
        assert!(matches!(error, AppError::NotFound), "{error:?}");
        let ghost = litellm_domain::managed::ManagedId::generate("file", ulid::Ulid::new())
            .unwrap()
            .to_string();
        let missing = served_by(&w, request(Some(&ghost))).await.unwrap_err();
        assert!(matches!(missing, AppError::NotFound), "{missing:?}");
        w.rig.close().await;
    })
    .await;
}
