//! Assistants, threads, messages, containers, evals and skills over the real ledger-side stack,
//! PostgreSQL and the team data key (plan P4 Task 15; design §8.18.3 C, §8.18.7).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed stub `Misc`, which
//! answers what each test scripts and imitates no provider's bytes. Ownership, id rewriting,
//! body allow-lists, the container limits and the container's settlement run for real.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::resources::misc::{
    ContainerLimits, ListQuery, MiscConfig, MiscResources, Referencing, UpstreamAccess, WalkError,
    placement_model, references,
};
use litellm_app::resources::{Activation, CreateSpec, Provisioned};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::detail::UsageDetail;

use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    AssistantsProvider, CancelAck, ContainersProvider, CostBoundProvider, Created, DeleteOutcome,
    DeploymentView, EvalsProvider, FamilyPorts, GeminiAgentsProvider, JobPoll, ParamMatrix,
    ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderJobRef, ProviderPorts,
    ProviderRegistry, ProviderResourceRef, ResolvedCredentials, SkillsProvider, Upload, UploadPart,
    UpstreamError,
};
use litellm_ports::resources::{NewBinding, NewResource, ResourceRepo};
use litellm_ports::responses::SealedBytes;
use litellm_protocol::{assistants, containers, evals, gemini_agents, skills};
use serde_json::{Value, json};
use ulid::Ulid;

use super::super::inference::rig::{Api, Rig, closed_base, offset_from_now, price_content};
use super::{Kind, LEAK, leaky};
use crate::app::admission::e2e::Setup;
use crate::support::{bounded, capture_logs};
use litellm_test_suite::tenant::GroupPolicy;

const PROVIDER: &str = "openai";
const MODEL: &str = "misc-model";
const OTHER_MODEL: &str = "misc-other";
const UPSTREAM_MODEL: &str = "gpt-4o";
const DECLARED_ZERO: u16 = 400;

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn refused() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: Some(DECLARED_ZERO),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

#[derive(Default)]
struct Script {
    fail_create: Option<UpstreamError>,
    run_status: String,
    leak_in_views: bool,
    counter: u64,
    seen: Vec<Seen>,
}

#[derive(Debug, Clone)]
struct Seen {
    op: &'static str,
    deployment: DeploymentId,
    body: Value,
}

#[derive(Default)]
struct Misc {
    script: Mutex<Script>,
}

impl Misc {
    fn next_id(&self, prefix: &str) -> String {
        let mut script = locked(&self.script);
        script.counter += 1;
        format!("prov-{prefix}-{}", script.counter)
    }

    fn note(&self, op: &'static str, d: &DeploymentView<'_>, body: Value) {
        locked(&self.script).seen.push(Seen {
            op,
            deployment: d.row.id,
            body,
        });
    }

    fn seen(&self) -> Vec<Seen> {
        locked(&self.script).seen.clone()
    }

    fn calls(&self) -> usize {
        locked(&self.script).seen.len()
    }

    fn views_extra(&self) -> BTreeMap<String, Value> {
        if locked(&self.script).leak_in_views {
            BTreeMap::from([(
                "tool_resources".to_owned(),
                json!({"code_interpreter": {"file_ids": ["prov-foreign-file"]}}),
            )])
        } else {
            BTreeMap::new()
        }
    }

    fn create_failure(&self) -> Option<UpstreamError> {
        locked(&self.script).fail_create.clone()
    }
}

impl Provider for Misc {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        BTreeSet::from([DECLARED_ZERO])
    }
}

impl CostBoundProvider for Misc {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        _: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Err(litellm_domain::cost::bound::Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

fn ready<'a, T: Send + 'a>(value: Result<T, UpstreamError>) -> ProviderFuture<'a, T> {
    Box::pin(std::future::ready(value))
}

fn refuse<'a, T: Send + 'a>() -> ProviderFuture<'a, T> {
    ready(Err(UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }))
}

impl AssistantsProvider for Misc {
    fn create_assistant_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, assistants::CreateAssistantRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Assistant>> {
        self.note(
            "create_assistant",
            call.deployment,
            serde_json::to_value(&call.request).unwrap(),
        );
        if let Some(error) = self.create_failure() {
            return ready(Err(error));
        }
        let id = self.next_id("asst");
        let mut extra = BTreeMap::new();
        if let Some(resources) = call.request.tool_resources.clone() {
            extra.insert("tool_resources".to_owned(), resources);
        }
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: assistants::Assistant {
                id,
                model: call.request.model.clone(),
                object: Some("assistant".to_owned()),
                extra,
            },
        }))
    }

    fn get_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        self.note("get_assistant", d, json!(assistant.expose()));
        ready(Ok(assistants::Assistant {
            id: assistant.expose().to_owned(),
            model: UPSTREAM_MODEL.to_owned(),
            object: Some("assistant".to_owned()),
            extra: self.views_extra(),
        }))
    }

    fn update_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
        request: &'a assistants::UpdateAssistantRequest,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        self.note(
            "update_assistant",
            d,
            json!({"ref": assistant.expose(), "body": serde_json::to_value(request).unwrap()}),
        );
        ready(Ok(assistants::Assistant {
            id: assistant.expose().to_owned(),
            model: UPSTREAM_MODEL.to_owned(),
            object: Some("assistant".to_owned()),
            extra: BTreeMap::new(),
        }))
    }

    fn delete_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_assistant", d, json!(assistant.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn create_thread_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, assistants::CreateThreadRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Thread>> {
        self.note(
            "create_thread",
            call.deployment,
            serde_json::to_value(&call.request).unwrap(),
        );
        let id = self.next_id("thread");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: assistants::Thread {
                id,
                object: Some("thread".to_owned()),
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Thread> {
        self.note("get_thread", d, json!(thread.expose()));
        ready(Ok(assistants::Thread {
            id: thread.expose().to_owned(),
            object: Some("thread".to_owned()),
            extra: BTreeMap::new(),
        }))
    }

    fn update_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        request: &'a assistants::UpdateThreadRequest,
    ) -> ProviderFuture<'a, assistants::Thread> {
        self.note(
            "update_thread",
            d,
            json!({"ref": thread.expose(), "body": serde_json::to_value(request).unwrap()}),
        );
        ready(Ok(assistants::Thread {
            id: thread.expose().to_owned(),
            object: Some("thread".to_owned()),
            extra: BTreeMap::new(),
        }))
    }

    fn delete_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_thread", d, json!(thread.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn create_message_on<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: litellm_ports::provider::Call<'a, assistants::CreateMessageRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Message>> {
        self.note(
            "create_message",
            call.deployment,
            json!({"thread": thread.expose(), "body": serde_json::to_value(&call.request).unwrap()}),
        );
        let id = self.next_id("msg");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: assistants::Message {
                id,
                role: call.request.role.clone(),
                object: Some("thread.message".to_owned()),
                thread_id: Some(thread.expose().to_owned()),
                content: Some(call.request.content.clone()),
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Message> {
        self.note(
            "get_message",
            d,
            json!({"thread": thread.expose(), "message": message.expose()}),
        );
        ready(Ok(assistants::Message {
            id: message.expose().to_owned(),
            role: "user".to_owned(),
            object: Some("thread.message".to_owned()),
            thread_id: Some(thread.expose().to_owned()),
            content: None,
            extra: BTreeMap::new(),
        }))
    }

    fn update_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
        request: &'a assistants::UpdateMessageRequest,
    ) -> ProviderFuture<'a, assistants::Message> {
        self.note(
            "update_message",
            d,
            json!({"thread": thread.expose(), "message": message.expose(),
                   "body": serde_json::to_value(request).unwrap()}),
        );
        ready(Ok(assistants::Message {
            id: message.expose().to_owned(),
            role: "user".to_owned(),
            object: Some("thread.message".to_owned()),
            thread_id: Some(thread.expose().to_owned()),
            content: None,
            extra: BTreeMap::new(),
        }))
    }

    fn delete_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note(
            "delete_message",
            d,
            json!({"thread": thread.expose(), "message": message.expose()}),
        );
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn submit_tool_outputs<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: &'a ProviderJobRef,
        _: litellm_ports::provider::Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse()
    }

    fn stream_run<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: litellm_ports::provider::Call<'a, assistants::CreateRunRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        refuse()
    }

    fn stream_tool_outputs<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: &'a ProviderJobRef,
        _: litellm_ports::provider::Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        refuse()
    }

    fn submit_run<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: litellm_ports::provider::Call<'a, assistants::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse()
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<assistants::Run>> {
        refuse()
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse()
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a assistants::Run,
    ) -> ProviderFuture<'a, litellm_domain::usage::Usage> {
        refuse()
    }
}

impl ContainersProvider for Misc {
    fn create_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, containers::CreateRequest>,
    ) -> ProviderFuture<'a, Created<containers::Container>> {
        self.note(
            "create_container",
            call.deployment,
            serde_json::to_value(&call.request).unwrap(),
        );
        if let Some(error) = self.create_failure() {
            return ready(Err(error));
        }
        let id = self.next_id("ctr");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: containers::Container {
                id,
                object: Some("container".to_owned()),
                name: Some(call.request.name.clone()),
                status: Some("running".to_owned()),
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::Container> {
        self.note("get_container", d, json!(container.expose()));
        ready(Ok(containers::Container {
            id: container.expose().to_owned(),
            object: Some("container".to_owned()),
            name: None,
            status: Some("running".to_owned()),
            extra: BTreeMap::new(),
        }))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_container", d, json!(container.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn create_file_on<'a>(
        &'a self,
        container: &'a ProviderResourceRef,
        call: litellm_ports::provider::Call<'a, Upload<containers::CreateFileRequest>>,
    ) -> ProviderFuture<'a, Created<containers::ContainerFile>> {
        self.note(
            "create_container_file",
            call.deployment,
            json!({"container": container.expose(),
                   "fields": serde_json::to_value(&call.request.fields).unwrap(),
                   "parts": call.request.files.len()}),
        );
        let id = self.next_id("cfile");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: containers::ContainerFile {
                id,
                object: Some("container.file".to_owned()),
                container_id: Some(container.expose().to_owned()),
                bytes: None,
                path: None,
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::ContainerFile> {
        self.note(
            "get_container_file",
            d,
            json!({"container": container.expose(), "file": file.expose()}),
        );
        ready(Ok(containers::ContainerFile {
            id: file.expose().to_owned(),
            object: Some("container.file".to_owned()),
            container_id: Some(container.expose().to_owned()),
            bytes: None,
            path: None,
            extra: BTreeMap::new(),
        }))
    }

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note(
            "delete_container_file",
            d,
            json!({"container": container.expose(), "file": file.expose()}),
        );
        ready(Ok(DeleteOutcome::Deleted))
    }
}

impl EvalsProvider for Misc {
    fn create_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, evals::CreateRequest>,
    ) -> ProviderFuture<'a, Created<evals::Eval>> {
        self.note(
            "create_eval",
            call.deployment,
            serde_json::to_value(&call.request).unwrap(),
        );
        let id = self.next_id("eval");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: evals::Eval {
                id,
                object: Some("eval".to_owned()),
                name: call.request.name.clone(),
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        self.note("get_eval", d, json!(eval.expose()));
        ready(Ok(evals::Eval {
            id: eval.expose().to_owned(),
            object: Some("eval".to_owned()),
            name: None,
            extra: BTreeMap::new(),
        }))
    }

    fn update_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        request: &'a evals::UpdateRequest,
    ) -> ProviderFuture<'a, evals::Eval> {
        self.note(
            "update_eval",
            d,
            json!({"ref": eval.expose(), "body": serde_json::to_value(request).unwrap()}),
        );
        ready(Ok(evals::Eval {
            id: eval.expose().to_owned(),
            object: Some("eval".to_owned()),
            name: request.name.clone(),
            extra: BTreeMap::new(),
        }))
    }

    fn cancel_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        self.note("cancel_eval", d, json!(eval.expose()));
        ready(Ok(evals::Eval {
            id: eval.expose().to_owned(),
            object: Some("eval".to_owned()),
            name: None,
            extra: BTreeMap::from([("status".to_owned(), json!("cancelled"))]),
        }))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_eval", d, json!(eval.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn submit_run<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: litellm_ports::provider::Call<'a, evals::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse()
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<evals::EvalRun>> {
        refuse()
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse()
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a evals::EvalRun,
    ) -> ProviderFuture<'a, litellm_domain::usage::Usage> {
        refuse()
    }

    fn get_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::EvalRun> {
        self.note(
            "get_eval_run",
            d,
            json!({"eval": eval.expose(), "run": run.expose()}),
        );
        let status = locked(&self.script).run_status.clone();
        ready(Ok(evals::EvalRun {
            id: run.expose().to_owned(),
            status: serde_json::from_value(Value::String(status)).unwrap(),
            object: Some("eval.run".to_owned()),
            eval_id: Some(eval.expose().to_owned()),
            model: None,
            per_model_usage: Default::default(),
            extra: BTreeMap::new(),
        }))
    }

    fn delete_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note(
            "delete_eval_run",
            d,
            json!({"eval": eval.expose(), "run": run.expose()}),
        );
        ready(Ok(DeleteOutcome::Deleted))
    }
}

impl SkillsProvider for Misc {
    fn create_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, Upload<skills::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<skills::Skill>> {
        self.note(
            "create_skill",
            call.deployment,
            json!({"parts": call.request.files.len()}),
        );
        let id = self.next_id("skill");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: skills::Skill {
                id,
                kind: Some("skill".to_owned()),
                display_name: call.request.fields.display_name.clone(),
                latest_version_id: None,
                source: None,
                extra: BTreeMap::new(),
            },
        }))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, skills::Skill> {
        self.note("get_skill", d, json!(skill.expose()));
        ready(Ok(skills::Skill {
            id: skill.expose().to_owned(),
            kind: Some("skill".to_owned()),
            display_name: None,
            latest_version_id: None,
            source: None,
            extra: BTreeMap::new(),
        }))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_skill", d, json!(skill.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }
}

impl GeminiAgentsProvider for Misc {
    fn create_on<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, gemini_agents::CreateRequest>,
    ) -> ProviderFuture<'a, Created<gemini_agents::Agent>> {
        self.note(
            "create_gemini_agent",
            call.deployment,
            serde_json::to_value(&call.request).unwrap(),
        );
        let id = self.next_id("agent");
        ready(Ok(Created {
            reference: ProviderResourceRef::new(id.clone()),
            view: gemini_agents::Agent {
                id: Some(id.clone()),
                name: Some(format!("agents/{id}")),
                extra: BTreeMap::from([("state".to_owned(), json!("ACTIVE"))]),
            },
        }))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, gemini_agents::Agent> {
        self.note("get_gemini_agent", d, json!(agent.expose()));
        ready(Ok(gemini_agents::Agent {
            id: Some(agent.expose().to_owned()),
            name: Some(format!("agents/{}", agent.expose())),
            extra: BTreeMap::from([("state".to_owned(), json!("ACTIVE"))]),
        }))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        self.note("delete_gemini_agent", d, json!(agent.expose()));
        ready(Ok(DeleteOutcome::Deleted))
    }

    fn versions_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
        page: &'a gemini_agents::VersionsPage,
    ) -> ProviderFuture<'a, gemini_agents::AgentVersions> {
        self.note(
            "gemini_agent_versions",
            d,
            json!({"agent": agent.expose(), "page_size": page.page_size,
                   "page_token": page.page_token}),
        );
        ready(Ok(gemini_agents::AgentVersions {
            agent_versions: vec![gemini_agents::AgentVersion {
                version: "v1".to_owned(),
                extra: BTreeMap::from([("state".to_owned(), json!("ACTIVE"))]),
            }],
            next_page_token: Some("tok-2".to_owned()),
        }))
    }
}

struct NoCredentials;

impl CredentialResolver for NoCredentials {
    fn resolve<'a>(
        &'a self,
        _: &'a DeploymentRow,
        _: Option<&'a litellm_util::secret::SecretValue>,
    ) -> futures_util::future::BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(std::future::ready(Ok(ResolvedCredentials::None)))
    }
}

struct Env {
    rig: Rig,
    group: ModelGroupId,
    other_group: ModelGroupId,
    deployment: DeploymentId,
    other_deployment: DeploymentId,
    stub: Arc<Misc>,
    kind: Arc<Kind>,
    misc: MiscResources<Api>,
}

fn limits() -> MiscConfig {
    MiscConfig {
        containers: ContainerLimits {
            memory_limits: vec!["1g".to_owned()],
            max_expires_minutes: 30,
            max_files: 2,
            ..ContainerLimits::default()
        },
        ..MiscConfig::default()
    }
}

async fn env(case: &str) -> Env {
    let mut rig = Rig::open_full(case, Setup::default(), false, Vec::new()).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let other_group = rig
        .group(OTHER_MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, PROVIDER, closed_base(), UPSTREAM_MODEL)
        .await;
    let other_deployment = rig
        .deployment(other_group, PROVIDER, closed_base(), UPSTREAM_MODEL)
        .await;
    rig.publish().await;
    let stub = Arc::new(Misc::default());
    let ports = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            assistants: Some(Arc::clone(&stub) as Arc<dyn AssistantsProvider>),
            containers: Some(Arc::clone(&stub) as Arc<dyn ContainersProvider>),
            evals: Some(Arc::clone(&stub) as Arc<dyn EvalsProvider>),
            skills: Some(Arc::clone(&stub) as Arc<dyn SkillsProvider>),
            gemini_agents: Some(Arc::clone(&stub) as Arc<dyn GeminiAgentsProvider>),
            ..FamilyPorts::default()
        },
        bound: Arc::clone(&stub) as Arc<dyn CostBoundProvider>,
    };
    let registry = Arc::new(ProviderRegistry::new([ports]).unwrap());
    let cfg = limits();
    let access = Arc::new(UpstreamAccess::new(registry, Arc::new(NoCredentials), &cfg));
    let misc = MiscResources::new(Arc::clone(&rig.svc), &access, cfg);
    Env {
        rig,
        group,
        other_group,
        deployment,
        other_deployment,
        stub,
        kind: Arc::new(Kind::default()),
        misc,
    }
}

impl Env {
    async fn owner(&self) -> Arc<Principal> {
        crate::app::responses::principal(&self.rig, &self.rig.stack.key.secret).await
    }

    async fn peer(&self) -> Arc<Principal> {
        let secret = crate::app::responses::member_key(&self.rig, "peer@example.test").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    async fn stranger(&mut self) -> Arc<Principal> {
        let secret = crate::app::responses::other_team_key(&mut self.rig, "stranger").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    async fn file(&self, p: &Principal) -> String {
        let spec = CreateSpec {
            groups: vec![self.group],
            min: MinBindings::All,
            purpose: Some("assistants".to_owned()),
            metadata: json!({}),
            bytes: Some(1),
            expires_at: None,
            parent: None,
            activation: Activation::Now,
        };
        let made: Provisioned<String> = self
            .rig
            .svc
            .resources
            .create(&*self.kind, p, spec, &"f".to_owned())
            .await
            .unwrap();
        made.record.id.to_string()
    }

    async fn provider_ref_of(&self, id: &str, deployment: DeploymentId) -> String {
        let id = ManagedId::parse(id).unwrap();
        let row = self.rig.resources_repo.get(&id).await.unwrap().unwrap();
        let binding = self
            .rig
            .resources_repo
            .bindings(&id)
            .await
            .unwrap()
            .into_iter()
            .find(|binding| binding.deployment == deployment)
            .unwrap();
        let opened = self
            .rig
            .bindings_sealer
            .open(
                row.owner.team,
                format!("{id}:{deployment}").as_bytes(),
                binding.provider_ref.as_slice(),
            )
            .await
            .unwrap();
        String::from_utf8(opened.to_vec()).unwrap()
    }

    async fn assistant(&self, p: &Principal) -> String {
        let body = assistants::CreateAssistantRequest {
            model: MODEL.to_owned(),
            ..assistant_body()
        };
        let made = self.misc.create_assistant(p, body).await.unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn thread(&self, p: &Principal) -> String {
        let made = self
            .misc
            .create_thread(p, MODEL, assistants::CreateThreadRequest::default())
            .await
            .unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn message(&self, p: &Principal, thread: &str) -> String {
        let made = self
            .misc
            .create_message(p, thread, message_body("hello"))
            .await
            .unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn container(&self, p: &Principal) -> String {
        let made = self
            .misc
            .create_container(p, MODEL, container_body())
            .await
            .unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn container_file(&self, p: &Principal, container: &str, file: &str) -> String {
        let fields = containers::CreateFileRequest {
            file_id: Some(file.to_owned()),
            extra: Default::default(),
        };
        let made = self
            .misc
            .create_container_file(p, container, fields, Vec::new())
            .await
            .unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn eval(&self, p: &Principal) -> String {
        let made = self.misc.create_eval(p, MODEL, eval_body()).await.unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    async fn skill(&self, p: &Principal) -> String {
        let made = self
            .misc
            .create_skill(
                p,
                MODEL,
                skills::CreateRequest::default(),
                vec![upload_part()],
            )
            .await
            .unwrap();
        made.body["id"].as_str().unwrap().to_owned()
    }

    /// An eval run the way the run endpoint records it: a child of the eval whose provider
    /// reference holds the eval's and the run's.
    async fn eval_run(&self, p: &Principal, eval: &str) -> String {
        let parent = ManagedId::parse(eval).unwrap();
        let parent_row = self.rig.resources_repo.get(&parent).await.unwrap().unwrap();
        let eval_ref = self.provider_ref_of(eval, self.deployment).await;
        let id = ManagedId::generate("evalrun", Ulid::new()).unwrap();
        self.rig
            .resources_repo
            .insert(NewResource {
                id: id.clone(),
                internal_id: Ulid::new(),
                kind: "eval_run".to_owned(),
                parent: Some(parent),
                owner: parent_row.owner,
                key: parent_row.key,
                placement: parent_row.placement.clone(),
                min: MinBindings::All,
                required: 1,
                purpose: None,
                metadata: json!({}),
                bytes: None,
                expires_at: None,
            })
            .await
            .unwrap();
        let run = format!("prov-run-{}", Ulid::new());
        let sealed = self
            .rig
            .bindings_sealer
            .seal(
                p.team,
                format!("{id}:{}", self.deployment).as_bytes(),
                format!("{eval_ref}\u{1f}{run}").as_bytes(),
            )
            .await
            .unwrap();
        self.rig
            .resources_repo
            .put_binding(NewBinding {
                resource: id.clone(),
                deployment: self.deployment,
                provider_ref: SealedBytes::new(sealed),
                state: BindingState::Active,
                last_error: None,
            })
            .await
            .unwrap();
        let row = self.rig.resources_repo.get(&id).await.unwrap().unwrap();
        assert!(
            self.rig
                .resources_repo
                .transition(&id, row.state, ResourceState::Active, row.version)
                .await
                .unwrap()
        );
        id.to_string()
    }

    async fn close(self) {
        self.rig.close().await;
    }
}

fn assistant_body() -> assistants::CreateAssistantRequest {
    serde_json::from_value(json!({"model": MODEL})).unwrap()
}

fn message_body(text: &str) -> assistants::CreateMessageRequest {
    serde_json::from_value(json!({"role": "user", "content": text})).unwrap()
}

fn container_body() -> containers::CreateRequest {
    serde_json::from_value(json!({"name": "sandbox"})).unwrap()
}

fn eval_body() -> evals::CreateRequest {
    serde_json::from_value(json!({
        "data_source_config": {"type": "custom", "item_schema": {}},
        "testing_criteria": [],
        "name": "e"
    }))
    .unwrap()
}

fn upload_part() -> UploadPart {
    UploadPart {
        field: "files[]".to_owned(),
        filename: Some("SKILL.md".to_owned()),
        content_type: Some("text/markdown".to_owned()),
        body: futures_util::stream::once(async { Ok(Bytes::from_static(b"x")) }).boxed(),
    }
}

fn is_not_found(error: &AppError) -> bool {
    matches!(error, AppError::NotFound)
}

fn invalid_reason(error: &AppError) -> String {
    match error {
        AppError::InvalidRequest { reason } => reason.clone(),
        other => panic!("not a 400: {other:?}"),
    }
}

fn walk_error<T: Referencing + Clone>(body: &T) -> Option<WalkError> {
    references(body).err()
}

#[test]
fn references_collect_every_id_a_body_carries() {
    let assistant: assistants::CreateAssistantRequest = serde_json::from_value(json!({
        "model": "m",
        "tools": [{"type": "code_interpreter"}, {"type": "file_search"}],
        "tool_resources": {
            "code_interpreter": {"file_ids": ["file-lgw_a", "file-lgw_b"]},
            "file_search": {
                "vector_store_ids": ["vs-lgw_c"],
                "vector_stores": [{"file_ids": ["file-lgw_a", "file-lgw_d"]}]
            }
        }
    }))
    .unwrap();
    assert_eq!(
        references(&assistant).unwrap(),
        ["file-lgw_a", "file-lgw_b", "vs-lgw_c", "file-lgw_d"]
    );
    let thread: assistants::CreateThreadRequest = serde_json::from_value(json!({
        "messages": [
            {"role": "user", "content": "hi", "attachments": [{"file_id": "file-lgw_m1", "tools": [{"type": "file_search"}]}]},
            {"role": "user", "content": [
                {"type": "text", "text": "see"},
                {"type": "image_file", "image_file": {"file_id": "file-lgw_m2"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ]}
        ],
        "tool_resources": {"code_interpreter": {"file_ids": ["file-lgw_t"]}}
    }))
    .unwrap();
    assert_eq!(
        references(&thread).unwrap(),
        ["file-lgw_m1", "file-lgw_m2", "file-lgw_t"]
    );
    let run: assistants::CreateRunRequest = serde_json::from_value(json!({
        "assistant_id": "asst-lgw_r",
        "additional_messages": [{"role": "user", "content": "x",
            "attachments": [{"file_id": "file-lgw_r1"}]}],
        "thread": {"messages": [{"role": "user", "content": "y",
            "attachments": [{"file_id": "file-lgw_r2"}]}]},
        "tool_choice": {"type": "function", "function": {"name": "f"}}
    }))
    .unwrap();
    assert_eq!(
        references(&run).unwrap(),
        ["asst-lgw_r", "file-lgw_r1", "file-lgw_r2"]
    );
    let container: containers::CreateRequest =
        serde_json::from_value(json!({"name": "c", "file_ids": ["file-lgw_c"]})).unwrap();
    assert_eq!(references(&container).unwrap(), ["file-lgw_c"]);
    let eval_run: evals::CreateRunRequest = serde_json::from_value(json!({
        "data_source": {"type": "jsonl", "source": {"type": "file_id", "id": "file-lgw_e"}}
    }))
    .unwrap();
    assert_eq!(references(&eval_run).unwrap(), ["file-lgw_e"]);
}

#[test]
fn bodies_with_a_place_the_gateway_does_not_read_are_refused() {
    let assistant = |extra: Value| -> assistants::CreateAssistantRequest {
        let mut body = json!({"model": "m"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    };
    let refused: Vec<(&str, Option<WalkError>)> = vec![
        (
            "assistant: legacy file_ids field",
            walk_error(&assistant(json!({"file_ids": ["file-lgw_x"]}))),
        ),
        (
            "assistant: unknown tool",
            walk_error(&assistant(json!({"tools": [{"type": "mcp"}]}))),
        ),
        (
            "assistant: tool with a smuggled field",
            walk_error(&assistant(
                json!({"tools": [{"type": "code_interpreter", "file_ids": ["x"]}]}),
            )),
        ),
        (
            "assistant: unknown tool_resources key",
            walk_error(&assistant(
                json!({"tool_resources": {"mcp": {"file_ids": ["x"]}}}),
            )),
        ),
        (
            "assistant: file ids as text",
            walk_error(&assistant(
                json!({"tool_resources": {"code_interpreter": {"file_ids": "x"}}}),
            )),
        ),
        (
            "assistant: nested unknown key in a vector store",
            walk_error(&assistant(
                json!({"tool_resources": {"file_search": {"vector_stores": [{"urls": ["x"]}]}}}),
            )),
        ),
        (
            "message: unknown role",
            walk_error(
                &serde_json::from_value::<assistants::CreateMessageRequest>(
                    json!({"role": "system", "content": "x"}),
                )
                .unwrap(),
            ),
        ),
        (
            "message: unknown content part",
            walk_error(
                &serde_json::from_value::<assistants::CreateMessageRequest>(
                    json!({"role": "user", "content": [{"type": "input_file", "file_id": "x"}]}),
                )
                .unwrap(),
            ),
        ),
        (
            "message: http image url",
            walk_error(
                &serde_json::from_value::<assistants::CreateMessageRequest>(
                    json!({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://internal.test/a.png"}}]}),
                )
                .unwrap(),
            ),
        ),
        (
            "message: attachment with an extra field",
            walk_error(
                &serde_json::from_value::<assistants::CreateMessageRequest>(
                    json!({"role": "user", "content": "x",
                    "attachments": [{"file_id": "x", "url": "https://x.test"}]}),
                )
                .unwrap(),
            ),
        ),
        (
            "message: unknown top-level field",
            walk_error(
                &serde_json::from_value::<assistants::CreateMessageRequest>(
                    json!({"role": "user", "content": "x", "file_ids": ["x"]}),
                )
                .unwrap(),
            ),
        ),
        (
            "thread: unknown top-level field",
            walk_error(
                &serde_json::from_value::<assistants::CreateThreadRequest>(
                    json!({"file_ids": ["x"]}),
                )
                .unwrap(),
            ),
        ),
        (
            "run: model override",
            walk_error(
                &serde_json::from_value::<assistants::CreateRunRequest>(
                    json!({"assistant_id": "x", "model": "gpt-4o"}),
                )
                .unwrap(),
            ),
        ),
        (
            "run: unknown tool choice",
            walk_error(
                &serde_json::from_value::<assistants::CreateRunRequest>(
                    json!({"assistant_id": "x", "tool_choice": {"type": "mcp"}}),
                )
                .unwrap(),
            ),
        ),
        (
            "container: unknown field",
            walk_error(
                &serde_json::from_value::<containers::CreateRequest>(
                    json!({"name": "c", "network_policy": {"type": "allowlist"}}),
                )
                .unwrap(),
            ),
        ),
        (
            "container file: unknown field",
            walk_error(
                &serde_json::from_value::<containers::CreateFileRequest>(
                    json!({"file_id": "x", "path": "/etc/passwd"}),
                )
                .unwrap(),
            ),
        ),
        (
            "eval: unknown field",
            walk_error(
                &serde_json::from_value::<evals::CreateRequest>(json!({
                    "data_source_config": {}, "testing_criteria": [], "file_id": "x"}))
                .unwrap(),
            ),
        ),
        (
            "eval run: data source of another type",
            walk_error(
                &serde_json::from_value::<evals::CreateRunRequest>(json!({
                    "data_source": {"type": "completions", "model": "gpt-4o"}}))
                .unwrap(),
            ),
        ),
        (
            "skill: unknown field",
            walk_error(
                &serde_json::from_value::<skills::CreateRequest>(json!({"source": "x"})).unwrap(),
            ),
        ),
    ];
    for (name, error) in refused {
        assert!(
            matches!(error, Some(WalkError::Shape(_))),
            "{name} was not refused: {error:?}"
        );
    }
}

#[test]
fn update_bodies_take_only_the_listed_fields() {
    let unknown = |what: &str, value: Value| {
        let results = [
            serde_json::from_value::<assistants::UpdateAssistantRequest>(value.clone()).is_ok(),
            serde_json::from_value::<assistants::UpdateThreadRequest>(value.clone()).is_ok(),
            serde_json::from_value::<assistants::UpdateMessageRequest>(value.clone()).is_ok(),
            serde_json::from_value::<evals::UpdateRequest>(value).is_ok(),
        ];
        assert!(
            results.iter().all(|accepted| !accepted),
            "{what} was accepted by one of the update bodies: {results:?}"
        );
    };
    unknown("an invented field", json!({"surprise": 1}));
    unknown("a file list", json!({"file_ids": ["file-lgw_x"]}));
    unknown("a model", json!({"model": "gpt-4o"}));
    assert!(
        serde_json::from_value::<assistants::UpdateAssistantRequest>(json!({"model": "x"}))
            .is_err(),
        "an assistant stays on the model it was created with"
    );
    assert!(
        serde_json::from_value::<evals::UpdateRequest>(json!({"name": "n", "metadata": {}}))
            .is_ok()
    );
    assert!(
        serde_json::from_value::<assistants::UpdateThreadRequest>(
            json!({"metadata": {}, "tool_resources": {}})
        )
        .is_ok()
    );
}

#[test]
fn eval_model_precedence_header_then_query_then_body() {
    assert_eq!(placement_model(Some("h"), Some("q"), Some("b")), Some("h"));
    assert_eq!(placement_model(None, Some("q"), Some("b")), Some("q"));
    assert_eq!(placement_model(None, None, Some("b")), Some("b"));
    assert_eq!(placement_model(None, None, None), None);
}

#[test]
fn eval_run_status_literals_are_recognised_or_unknown_never_finished() {
    use litellm_protocol::evals::{RunPhase, RunStatus};
    let phase = |literal: &str| {
        let status: RunStatus = serde_json::from_value(json!(literal)).unwrap();
        assert_eq!(status.as_str(), literal, "the literal is kept as received");
        status.phase()
    };
    assert_eq!(phase("canceled"), RunPhase::Canceled);
    assert_eq!(phase("cancelled"), RunPhase::Canceled);
    assert_eq!(phase("completed"), RunPhase::Completed);
    assert_eq!(phase("failed"), RunPhase::Failed);
    assert_eq!(phase("queued"), RunPhase::Active);
    assert_eq!(phase("in_progress"), RunPhase::Active);
    for unseen in ["expired", "Completed", "succeeded", ""] {
        assert_eq!(phase(unseen), RunPhase::Unknown, "{unseen}");
    }
}

#[tokio::test]
async fn assistant_ids_and_model_are_rewritten_for_the_deployment_and_mapped_back() {
    bounded(async {
        let env = env("misc_assistant_rewrite").await;
        let owner = env.owner().await;
        let file = env.file(&owner).await;
        let vector = env.file(&owner).await;
        let body: assistants::CreateAssistantRequest = serde_json::from_value(json!({
            "model": MODEL,
            "tools": [{"type": "code_interpreter"}],
            "tool_resources": {
                "code_interpreter": {"file_ids": [file]},
                "file_search": {"vector_store_ids": [vector]}
            }
        }))
        .unwrap();
        let made = env.misc.create_assistant(&owner, body).await.unwrap().body;
        let seen = env.stub.seen();
        assert_eq!(seen.len(), 1);
        let sent = &seen[0].body;
        let file_ref = env.provider_ref_of(&file, env.deployment).await;
        let vector_ref = env.provider_ref_of(&vector, env.deployment).await;
        assert_eq!(
            sent["model"], UPSTREAM_MODEL,
            "the client's model name is replaced"
        );
        assert_eq!(
            sent["tool_resources"]["code_interpreter"]["file_ids"],
            json!([file_ref]),
            "the gateway id is replaced by the deployment's id"
        );
        assert_eq!(
            sent["tool_resources"]["file_search"]["vector_store_ids"],
            json!([vector_ref])
        );
        assert!(
            !sent.to_string().contains(&file),
            "no gateway id goes upstream"
        );
        let id = made["id"].as_str().unwrap();
        assert!(id.starts_with("asst-lgw_"), "{id}");
        assert_eq!(
            made["tool_resources"]["code_interpreter"]["file_ids"],
            json!([file]),
            "the response carries the gateway ids"
        );
        assert!(!made.to_string().contains("prov-"), "{made}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn unknown_provider_ids_in_views_are_withheld_and_logged() {
    bounded(async {
        let env = env("misc_withheld").await;
        let owner = env.owner().await;
        let id = env.assistant(&owner).await;
        locked(&env.stub.script).leak_in_views = true;
        let (logs, _guard) = capture_logs();
        let shown = env.misc.get_assistant(&owner, &id).await.unwrap().body;
        assert_eq!(shown["id"], id.as_str());
        assert_eq!(
            shown["tool_resources"]["code_interpreter"]["file_ids"],
            json!([null]),
            "{shown}"
        );
        assert!(!shown.to_string().contains("prov-"), "{shown}");
        assert!(
            logs.text()
                .contains("unknown_provider_resource_id_withheld")
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_tenants_file_cannot_be_referenced_from_any_entry_point() {
    bounded(async {
        let mut env = env("misc_foreign_refs").await;
        let owner = env.owner().await;
        let stranger = env.stranger().await;
        let peer = env.peer().await;
        let foreign = env.file(&stranger).await;
        let peers = env.file(&peer).await;
        let thread = env.thread(&owner).await;
        let assistant = env.assistant(&owner).await;
        let container = env.container(&owner).await;
        let before = env.stub.calls();
        for (who, file) in [("another team", &foreign), ("a teammate", &peers)] {
            let tools = json!({"code_interpreter": {"file_ids": [file]}});
            let attachment = json!([{"file_id": file, "tools": [{"type": "file_search"}]}]);
            let mut answers: Vec<(&str, AppError)> = Vec::new();
            answers.push((
                "assistant create",
                env.misc
                    .create_assistant(
                        &owner,
                        serde_json::from_value(json!({"model": MODEL, "tool_resources": tools}))
                            .unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "assistant update",
                env.misc
                    .update_assistant(
                        &owner,
                        &assistant,
                        serde_json::from_value(json!({"tool_resources": tools})).unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "thread create (message attachment)",
                env.misc
                    .create_thread(
                        &owner,
                        MODEL,
                        serde_json::from_value(json!({"messages": [
                            {"role": "user", "content": "x", "attachments": attachment}]}))
                        .unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "thread create (tool resources)",
                env.misc
                    .create_thread(
                        &owner,
                        MODEL,
                        serde_json::from_value(json!({"tool_resources": tools})).unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "thread update",
                env.misc
                    .update_thread(
                        &owner,
                        &thread,
                        serde_json::from_value(json!({"tool_resources": tools})).unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "message create (attachment)",
                env.misc
                    .create_message(
                        &owner,
                        &thread,
                        serde_json::from_value(
                            json!({"role": "user", "content": "x", "attachments": attachment}),
                        )
                        .unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "message create (image_file)",
                env.misc
                    .create_message(
                        &owner,
                        &thread,
                        serde_json::from_value(json!({"role": "user", "content": [
                            {"type": "image_file", "image_file": {"file_id": file}}]}))
                        .unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "container create",
                env.misc
                    .create_container(
                        &owner,
                        MODEL,
                        serde_json::from_value(json!({"name": "c", "file_ids": [file]})).unwrap(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "container file create",
                env.misc
                    .create_container_file(
                        &owner,
                        &container,
                        containers::CreateFileRequest {
                            file_id: Some(file.clone()),
                            extra: Default::default(),
                        },
                        Vec::new(),
                    )
                    .await
                    .unwrap_err(),
            ));
            answers.push((
                "run placement",
                env.misc
                    .place_run(&owner, &assistant, file)
                    .await
                    .unwrap_err(),
            ));
            for (entry, error) in &answers {
                assert!(is_not_found(error), "{who}: {entry}: {error:?}");
            }
        }
        assert_eq!(
            env.stub.calls(),
            before,
            "nothing reached the provider on any refused entry point"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_entry_point_enforces_ownership_with_one_404() {
    bounded(async {
        let mut env = env("misc_entry_points").await;
        let owner = env.owner().await;
        let peer = env.peer().await;
        let stranger = env.stranger().await;
        let file = env.file(&owner).await;
        let assistant = env.assistant(&owner).await;
        let thread = env.thread(&owner).await;
        let message = env.message(&owner, &thread).await;
        let container = env.container(&owner).await;
        let cfile = env.container_file(&owner, &container, &file).await;
        let eval = env.eval(&owner).await;
        let run = env.eval_run(&owner, &eval).await;
        let skill = env.skill(&owner).await;
        locked(&env.stub.script).run_status = "completed".to_owned();
        let missing = |prefix: &str| {
            ManagedId::generate(prefix, Ulid::new())
                .unwrap()
                .to_string()
        };
        let q = ListQuery {
            after: None,
            limit: None,
        };
        let ids = Ids {
            assistant: &assistant,
            thread: &thread,
            message: &message,
            container: &container,
            cfile: &cfile,
            eval: &eval,
            run: &run,
            skill: &skill,
            file: &file,
        };
        let entries = entry_names();
        let mut checked = 0;
        for who in [&peer, &stranger] {
            let mut answers = Vec::new();
            for name in &entries {
                let error = call_entry(&env, who, name, &ids, &q).await;
                assert!(
                    error.as_ref().is_some_and(is_not_found),
                    "{name}: {error:?}"
                );
                answers.push(format!("{error:?}"));
                checked += 1;
            }
            assert!(answers.windows(2).all(|pair| pair[0] == pair[1]));
        }
        let none = Ids {
            assistant: &missing("asst"),
            thread: &missing("thread"),
            message: &missing("msg"),
            container: &missing("ctr"),
            cfile: &missing("cfile"),
            eval: &missing("eval"),
            run: &missing("evalrun"),
            skill: &missing("skill"),
            file: &file,
        };
        for name in &entries {
            let error = call_entry(&env, &owner, name, &none, &q).await;
            assert!(
                error.as_ref().is_some_and(is_not_found),
                "{name} with a missing id: {error:?}"
            );
        }
        assert!(checked >= entries.len() * 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_eval_cancel_reaches_its_deployment_with_the_provider_id_and_answers_the_gateway_id() {
    bounded(async {
        let env = env("misc_eval_cancel").await;
        let owner = env.owner().await;
        let peer = env.peer().await;
        let eval = env.eval(&owner).await;
        let cancels = |env: &Env| {
            env.stub
                .seen()
                .into_iter()
                .filter(|seen| seen.op == "cancel_eval")
                .collect::<Vec<_>>()
        };
        let refused = env.misc.cancel_eval(&peer, &eval).await.err();
        assert!(refused.as_ref().is_some_and(is_not_found), "{refused:?}");
        assert!(
            cancels(&env).is_empty(),
            "a refused cancel calls no provider"
        );
        let answer = env.misc.cancel_eval(&owner, &eval).await.unwrap().body;
        assert_eq!(answer["id"], eval.as_str());
        assert_eq!(answer["status"], "cancelled");
        let sent = cancels(&env);
        assert_eq!(sent.len(), 1);
        let upstream = sent[0].body.as_str().unwrap();
        assert_ne!(
            upstream, eval,
            "the provider gets its own id, never the gateway's"
        );
        env.close().await;
    })
    .await;
}

struct Ids<'a> {
    assistant: &'a str,
    thread: &'a str,
    message: &'a str,
    container: &'a str,
    cfile: &'a str,
    eval: &'a str,
    run: &'a str,
    skill: &'a str,
    file: &'a str,
}

fn entry_names() -> Vec<&'static str> {
    vec![
        "assistants.get",
        "assistants.update",
        "assistants.delete",
        "threads.get",
        "threads.update",
        "threads.delete",
        "messages.create",
        "messages.list",
        "messages.get",
        "messages.update",
        "messages.delete",
        "containers.get",
        "containers.delete",
        "container_files.create",
        "container_files.list",
        "container_files.get",
        "container_files.delete",
        "evals.get",
        "evals.update",
        "evals.delete",
        "evals.cancel",
        "eval_runs.list",
        "eval_runs.get",
        "eval_runs.delete",
        "skills.get",
        "skills.delete",
        "runs.place",
    ]
}

/// One entry point of the module with `who` and the ids; `None` when it succeeded.
async fn call_entry(
    env: &Env,
    who: &Principal,
    name: &str,
    ids: &Ids<'_>,
    q: &ListQuery,
) -> Option<AppError> {
    let m = &env.misc;
    let update_assistant: assistants::UpdateAssistantRequest =
        serde_json::from_value(json!({"name": "n"})).unwrap();
    let update_thread: assistants::UpdateThreadRequest =
        serde_json::from_value(json!({"metadata": {"a": "b"}})).unwrap();
    let update_message: assistants::UpdateMessageRequest =
        serde_json::from_value(json!({"metadata": {"a": "b"}})).unwrap();
    let update_eval: evals::UpdateRequest = serde_json::from_value(json!({"name": "n"})).unwrap();
    let file_fields = containers::CreateFileRequest {
        file_id: Some(ids.file.to_owned()),
        extra: Default::default(),
    };
    match name {
        "assistants.get" => m.get_assistant(who, ids.assistant).await.err(),
        "assistants.update" => m
            .update_assistant(who, ids.assistant, update_assistant)
            .await
            .err(),
        "assistants.delete" => m.delete_assistant(who, ids.assistant).await.err(),
        "threads.get" => m.get_thread(who, ids.thread).await.err(),
        "threads.update" => m.update_thread(who, ids.thread, update_thread).await.err(),
        "threads.delete" => m.delete_thread(who, ids.thread).await.err(),
        "messages.create" => m
            .create_message(who, ids.thread, message_body("x"))
            .await
            .err(),
        "messages.list" => m.list_messages(who, ids.thread, q).await.err(),
        "messages.get" => m.get_message(who, ids.thread, ids.message).await.err(),
        "messages.update" => m
            .update_message(who, ids.thread, ids.message, update_message)
            .await
            .err(),
        "messages.delete" => m.delete_message(who, ids.thread, ids.message).await.err(),
        "containers.get" => m.get_container(who, ids.container).await.err(),
        "containers.delete" => m.delete_container(who, ids.container).await.err(),
        "container_files.create" => m
            .create_container_file(who, ids.container, file_fields, Vec::new())
            .await
            .err(),
        "container_files.list" => m.list_container_files(who, ids.container, q).await.err(),
        "container_files.get" => m
            .get_container_file(who, ids.container, ids.cfile)
            .await
            .err(),
        "container_files.delete" => m
            .delete_container_file(who, ids.container, ids.cfile)
            .await
            .err(),
        "evals.get" => m.get_eval(who, ids.eval).await.err(),
        "evals.update" => m.update_eval(who, ids.eval, update_eval).await.err(),
        "evals.delete" => m.delete_eval(who, ids.eval).await.err(),
        "evals.cancel" => m.cancel_eval(who, ids.eval).await.err(),
        "eval_runs.list" => m.list_eval_runs(who, ids.eval, q).await.err(),
        "eval_runs.get" => m.get_eval_run(who, ids.eval, ids.run).await.err(),
        "eval_runs.delete" => m.delete_eval_run(who, ids.eval, ids.run).await.err(),
        "skills.get" => m.get_skill(who, ids.skill).await.err(),
        "skills.delete" => m.delete_skill(who, ids.skill).await.err(),
        "runs.place" => m.place_run(who, ids.assistant, ids.thread).await.err(),
        other => panic!("an entry point the table does not know: {other}"),
    }
}

#[tokio::test]
async fn owner_reaches_every_entry_point_so_the_404s_are_the_gate_and_not_a_broken_path() {
    bounded(async {
        let env = env("misc_owner_paths").await;
        let owner = env.owner().await;
        let file = env.file(&owner).await;
        let assistant = env.assistant(&owner).await;
        let thread = env.thread(&owner).await;
        let message = env.message(&owner, &thread).await;
        let container = env.container(&owner).await;
        let cfile = env.container_file(&owner, &container, &file).await;
        let eval = env.eval(&owner).await;
        let run = env.eval_run(&owner, &eval).await;
        let skill = env.skill(&owner).await;
        locked(&env.stub.script).run_status = "completed".to_owned();
        let ids = Ids {
            assistant: &assistant,
            thread: &thread,
            message: &message,
            container: &container,
            cfile: &cfile,
            eval: &eval,
            run: &run,
            skill: &skill,
            file: &file,
        };
        let q = ListQuery {
            after: None,
            limit: None,
        };
        let deleting = [
            "assistants.delete",
            "threads.delete",
            "containers.delete",
            "evals.delete",
            "skills.delete",
            "messages.delete",
            "container_files.delete",
            "eval_runs.delete",
        ];
        for name in entry_names().into_iter().filter(|n| !deleting.contains(n)) {
            let error = call_entry(&env, &owner, name, &ids, &q).await;
            assert!(error.is_none(), "{name}: {error:?}");
        }
        let (assistant_list, message_list, run_list) = (
            env.misc.list_assistants(&owner, &q).await.unwrap().body,
            env.misc
                .list_messages(&owner, &thread, &q)
                .await
                .unwrap()
                .body,
            env.misc
                .list_eval_runs(&owner, &eval, &q)
                .await
                .unwrap()
                .body,
        );
        assert_eq!(assistant_list["data"][0]["id"], assistant.as_str());
        assert_eq!(message_list["data"][0]["id"], message.as_str());
        assert_eq!(run_list["data"][0]["id"], run.as_str());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_id_of_another_kind_or_another_parent_is_404() {
    bounded(async {
        let env = env("misc_kind_parent").await;
        let owner = env.owner().await;
        let assistant = env.assistant(&owner).await;
        let thread = env.thread(&owner).await;
        let other_thread = env.thread(&owner).await;
        let message = env.message(&owner, &thread).await;
        let container = env.container(&owner).await;
        let other_container = env.container(&owner).await;
        let file = env.file(&owner).await;
        let cfile = env.container_file(&owner, &container, &file).await;
        let eval = env.eval(&owner).await;
        let other_eval = env.eval(&owner).await;
        let run = env.eval_run(&owner, &eval).await;
        locked(&env.stub.script).run_status = "completed".to_owned();
        let calls = env.stub.calls();
        let q = ListQuery {
            after: None,
            limit: None,
        };
        let m = &env.misc;
        let answers = [
            (
                "a thread id on the assistants route",
                m.get_assistant(&owner, &thread).await.err(),
            ),
            (
                "an assistant id on the threads route",
                m.get_thread(&owner, &assistant).await.err(),
            ),
            (
                "a container id on the evals route",
                m.get_eval(&owner, &container).await.err(),
            ),
            (
                "an assistant id as a thread",
                m.list_messages(&owner, &assistant, &q).await.err(),
            ),
            (
                "a message under another thread",
                m.get_message(&owner, &other_thread, &message).await.err(),
            ),
            (
                "a message update under another thread",
                m.update_message(
                    &owner,
                    &other_thread,
                    &message,
                    assistants::UpdateMessageRequest::default(),
                )
                .await
                .err(),
            ),
            (
                "a message delete under another thread",
                m.delete_message(&owner, &other_thread, &message)
                    .await
                    .err(),
            ),
            (
                "a container file under another container",
                m.get_container_file(&owner, &other_container, &cfile)
                    .await
                    .err(),
            ),
            (
                "a container file delete under another container",
                m.delete_container_file(&owner, &other_container, &cfile)
                    .await
                    .err(),
            ),
            (
                "an eval run under another eval",
                m.get_eval_run(&owner, &other_eval, &run).await.err(),
            ),
            (
                "an eval run delete under another eval",
                m.delete_eval_run(&owner, &other_eval, &run).await.err(),
            ),
            (
                "a message id as a thread in a run",
                m.place_run(&owner, &assistant, &message).await.err(),
            ),
        ];
        for (what, error) in answers {
            assert!(
                error.as_ref().is_some_and(is_not_found),
                "{what}: {error:?}"
            );
        }
        assert_eq!(env.stub.calls(), calls, "no provider call for a refused id");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn update_sends_only_listed_fields_and_rewrites_references() {
    bounded(async {
        let env = env("misc_update_fields").await;
        let owner = env.owner().await;
        let assistant = env.assistant(&owner).await;
        let file = env.file(&owner).await;
        let update: assistants::UpdateAssistantRequest = serde_json::from_value(json!({
            "name": "renamed",
            "metadata": {"k": "v"},
            "tool_resources": {"code_interpreter": {"file_ids": [file]}}
        }))
        .unwrap();
        let shown = env
            .misc
            .update_assistant(&owner, &assistant, update)
            .await
            .unwrap()
            .body;
        assert_eq!(shown["id"], assistant.as_str());
        let sent = env
            .stub
            .seen()
            .into_iter()
            .rfind(|seen| seen.op == "update_assistant")
            .unwrap();
        let file_ref = env.provider_ref_of(&file, env.deployment).await;
        assert_eq!(sent.body["body"]["name"], "renamed");
        assert_eq!(
            sent.body["body"]["tool_resources"]["code_interpreter"]["file_ids"],
            json!([file_ref])
        );
        assert_eq!(
            sent.body["ref"],
            env.provider_ref_of(&assistant, env.deployment)
                .await
                .as_str()
        );
        let row = env
            .rig
            .resources_repo
            .get(&ManagedId::parse(&assistant).unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.metadata, json!({"k": "v"}), "the gateway row follows");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn thread_and_assistant_must_share_a_deployment() {
    bounded(async {
        let env = env("misc_same_deployment").await;
        let owner = env.owner().await;
        let assistant = env.assistant(&owner).await;
        let same = env.thread(&owner).await;
        let apart = env
            .misc
            .create_thread(
                &owner,
                OTHER_MODEL,
                assistants::CreateThreadRequest::default(),
            )
            .await
            .unwrap()
            .body["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let (refs, deployment) = env.misc.place_run(&owner, &assistant, &same).await.unwrap();
        assert_eq!(deployment, env.deployment);
        assert_eq!(refs.refs().len(), 2);
        let error = env
            .misc
            .place_run(&owner, &assistant, &apart)
            .await
            .unwrap_err();
        assert!(
            invalid_reason(&error).contains("same deployment"),
            "{error:?}"
        );
        let on_other = env
            .stub
            .seen()
            .into_iter()
            .find(|seen| seen.op == "create_thread" && seen.deployment == env.other_deployment);
        assert!(
            on_other.is_some(),
            "the second thread went to its own deployment"
        );
        assert_ne!(env.other_group, env.group);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_message_follows_its_thread_and_dies_with_it() {
    bounded(async {
        let env = env("misc_message_parent").await;
        let owner = env.owner().await;
        let thread = env.thread(&owner).await;
        let message = env.message(&owner, &thread).await;
        let sent = env
            .stub
            .seen()
            .into_iter()
            .find(|seen| seen.op == "create_message")
            .unwrap();
        assert_eq!(
            sent.body["thread"],
            env.provider_ref_of(&thread, env.deployment).await.as_str(),
            "the message goes to the thread's provider id"
        );
        let shown = env
            .misc
            .get_message(&owner, &thread, &message)
            .await
            .unwrap()
            .body;
        assert_eq!(shown["id"], message.as_str());
        assert_eq!(shown["thread_id"], thread.as_str(), "{shown}");
        let row = env
            .rig
            .resources_repo
            .get(&ManagedId::parse(&message).unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.parent, Some(ManagedId::parse(&thread).unwrap()));
        env.misc.delete_thread(&owner, &thread).await.unwrap();
        let error = env.misc.get_thread(&owner, &thread).await.unwrap_err();
        assert!(is_not_found(&error), "{error:?}");
        let error = env
            .misc
            .get_message(&owner, &thread, &message)
            .await
            .unwrap_err();
        assert!(is_not_found(&error), "{error:?}");
        let hidden = env
            .rig
            .resources_repo
            .get(&ManagedId::parse(&message).unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            hidden.state,
            ResourceState::Deleting,
            "the child follows its parent"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn container_limits_are_default_deny_and_nothing_is_admitted_for_a_refusal() {
    bounded(async {
        let env = env("misc_container_limits").await;
        let owner = env.owner().await;
        let plans = locked(&env.rig.plans).len();
        let refusals = [
            ("a memory limit that is not listed", json!({"name": "c", "memory_limit": "64g"})),
            ("a longer expiry than the gateway allows", json!({"name": "c", "expires_after": {"anchor": "last_active_at", "minutes": 31}})),
            ("another expiry anchor", json!({"name": "c", "expires_after": {"anchor": "created_at", "minutes": 5}})),
            ("an expiry with a smuggled field", json!({"name": "c", "expires_after": {"anchor": "last_active_at", "minutes": 5, "keep": true}})),
            ("more files than allowed", json!({"name": "c", "file_ids": ["a", "b", "c"]})),
            ("a network policy", json!({"name": "c", "network_policy": {"type": "allowlist"}})),
            ("an environment", json!({"name": "c", "env": {"A": "b"}})),
            ("a command", json!({"name": "c", "command": ["sh"]})),
            ("a name that is too long", json!({"name": "x".repeat(300)})),
        ];
        for (what, body) in refusals {
            let body: containers::CreateRequest = serde_json::from_value(body).unwrap();
            let error = env.misc.create_container(&owner, MODEL, body).await.unwrap_err();
            assert!(matches!(error, AppError::InvalidRequest { .. }), "{what}: {error:?}");
        }
        assert_eq!(env.stub.calls(), 0, "the provider was never asked");
        assert_eq!(locked(&env.rig.plans).len(), plans, "nothing was admitted");
        let allowed: containers::CreateRequest = serde_json::from_value(json!({
            "name": "ok", "memory_limit": "1g",
            "expires_after": {"anchor": "last_active_at", "minutes": 30}
        }))
        .unwrap();
        env.misc.create_container(&owner, MODEL, allowed).await.unwrap();
        let sent = env.stub.seen().pop().unwrap();
        assert_eq!(sent.body["memory_limit"], "1g");
        assert_eq!(sent.body["expires_after"]["minutes"], 30);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn container_create_settles_a_ledger_operation_and_activates_resource_in_one_transaction() {
    bounded(async {
        let env = env("misc_container_settle").await;
        let owner = env.owner().await;
        let made = env
            .misc
            .create_container(&owner, MODEL, container_body())
            .await
            .unwrap();
        let id = ManagedId::parse(made.body["id"].as_str().unwrap()).unwrap();
        let row = env.rig.resources_repo.get(&id).await.unwrap().unwrap();
        assert_eq!(row.state, ResourceState::Active);
        assert!(
            row.expires_at.is_some(),
            "a container never lives without an end"
        );
        let settled = locked(&env.rig.settled).clone();
        assert_eq!(settled.len(), 1, "one settled operation: {settled:?}");
        assert!(matches!(
            settled[0].event,
            BillingEvent::Settle {
                basis: SettlementBasis::Authoritative
            }
        ));
        match &settled[0].usage_detail {
            UsageDetail::Service {
                usage, provider, ..
            } => {
                assert_eq!(provider, PROVIDER);
                assert_eq!(usage.service.len(), 1, "one session is what is metered");
            }
            other => panic!("not a service usage: {other:?}"),
        }
        let plans = locked(&env.rig.plans).clone();
        assert!(plans.iter().any(|plan| plan.ops.len() == 1), "{plans:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_container_that_was_not_created_is_settled_as_zero_and_never_active() {
    bounded(async {
        let env = env("misc_container_failed").await;
        let owner = env.owner().await;
        locked(&env.stub.script).fail_create = Some(refused());
        let error = env
            .misc
            .create_container(&owner, MODEL, container_body())
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        let settled = locked(&env.rig.settled).clone();
        assert_eq!(settled.len(), 1, "{settled:?}");
        assert!(
            matches!(
                settled[0].event,
                BillingEvent::Settle {
                    basis: SettlementBasis::ProvenZero
                }
            ),
            "{:?}",
            settled[0].event
        );
        assert_eq!(settled[0].cost.total, litellm_domain::money::Money::ZERO);
        let listed = env
            .rig
            .resources_repo
            .list(owner.team, "container", None, 10)
            .await
            .unwrap();
        assert!(
            listed.is_empty(),
            "no container resource is usable: {listed:?}"
        );
        locked(&env.stub.script).fail_create = Some(leaky());
        let (logs, _guard) = capture_logs();
        let error = env
            .misc
            .create_container(&owner, MODEL, container_body())
            .await
            .unwrap_err();
        assert!(
            !error.client_message().contains(LEAK),
            "{}",
            error.client_message()
        );
        assert!(!logs.text().contains("prov-ctr"), "{}", logs.text());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn container_files_follow_parent_binding() {
    bounded(async {
        let env = env("misc_container_files").await;
        let owner = env.owner().await;
        let container = env.container(&owner).await;
        let file = env.file(&owner).await;
        let cfile = env.container_file(&owner, &container, &file).await;
        let sent = env
            .stub
            .seen()
            .into_iter()
            .find(|seen| seen.op == "create_container_file")
            .unwrap();
        assert_eq!(
            sent.body["container"],
            env.provider_ref_of(&container, env.deployment)
                .await
                .as_str()
        );
        assert_eq!(
            sent.body["fields"]["file_id"],
            env.provider_ref_of(&file, env.deployment).await.as_str(),
            "the file id is the deployment's, not the gateway's"
        );
        let row = env
            .rig
            .resources_repo
            .get(&ManagedId::parse(&cfile).unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.parent, Some(ManagedId::parse(&container).unwrap()));
        let shown = env
            .misc
            .get_container_file(&owner, &container, &cfile)
            .await
            .unwrap()
            .body;
        assert_eq!(shown["id"], cfile.as_str());
        assert_eq!(shown["container_id"], container.as_str(), "{shown}");
        let both = env
            .misc
            .create_container_file(
                &owner,
                &container,
                containers::CreateFileRequest {
                    file_id: Some(file.clone()),
                    extra: Default::default(),
                },
                vec![upload_part()],
            )
            .await
            .unwrap_err();
        assert!(matches!(both, AppError::InvalidRequest { .. }), "{both:?}");
        env.misc.delete_container(&owner, &container).await.unwrap();
        let error = env
            .misc
            .get_container_file(&owner, &container, &cfile)
            .await
            .unwrap_err();
        assert!(is_not_found(&error), "{error:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_status_literals_are_passed_through_unchanged() {
    bounded(async {
        let env = env("misc_eval_status").await;
        let owner = env.owner().await;
        let eval = env.eval(&owner).await;
        let run = env.eval_run(&owner, &eval).await;
        let (logs, _guard) = capture_logs();
        for literal in [
            "queued",
            "in_progress",
            "completed",
            "failed",
            "canceled",
            "cancelled",
            "expired_by_provider",
        ] {
            locked(&env.stub.script).run_status = literal.to_owned();
            let shown = env
                .misc
                .get_eval_run(&owner, &eval, &run)
                .await
                .unwrap()
                .body;
            assert_eq!(shown["status"], literal, "the provider's literal stays");
            assert_eq!(shown["id"], run.as_str());
            assert_eq!(shown["eval_id"], eval.as_str(), "{shown}");
        }
        let text = logs.text();
        assert_eq!(
            text.matches("eval_run_status_unrecognised").count(),
            1,
            "only the unknown literal is reported: {text}"
        );
        assert!(text.contains("expired_by_provider"));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_run_visibility_follows_parent_eval() {
    bounded(async {
        let mut env = env("misc_eval_run_visibility").await;
        let owner = env.owner().await;
        let peer = env.peer().await;
        let stranger = env.stranger().await;
        let eval = env.eval(&owner).await;
        let run = env.eval_run(&owner, &eval).await;
        locked(&env.stub.script).run_status = "completed".to_owned();
        for (who, p) in [("a teammate", &peer), ("another team", &stranger)] {
            let error = env.misc.get_eval_run(p, &eval, &run).await.unwrap_err();
            assert!(is_not_found(&error), "{who}: {error:?}");
            let error = env
                .misc
                .list_eval_runs(
                    p,
                    &eval,
                    &ListQuery {
                        after: None,
                        limit: None,
                    },
                )
                .await
                .unwrap_err();
            assert!(is_not_found(&error), "{who}: {error:?}");
            let error = env.misc.delete_eval_run(p, &eval, &run).await.unwrap_err();
            assert!(is_not_found(&error), "{who}: {error:?}");
        }
        env.misc.get_eval_run(&owner, &eval, &run).await.unwrap();
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn skill_visibility_same_404_for_missing_and_foreign() {
    bounded(async {
        let mut env = env("misc_skill_visibility").await;
        let owner = env.owner().await;
        let stranger = env.stranger().await;
        let skill = env.skill(&owner).await;
        let missing = ManagedId::generate("skill", Ulid::new())
            .unwrap()
            .to_string();
        let foreign = env.misc.get_skill(&stranger, &skill).await.unwrap_err();
        let absent = env.misc.get_skill(&stranger, &missing).await.unwrap_err();
        let unparsable = env
            .misc
            .get_skill(&stranger, "skill_abc")
            .await
            .unwrap_err();
        assert!(is_not_found(&foreign) && is_not_found(&absent) && is_not_found(&unparsable));
        assert_eq!(format!("{foreign:?}"), format!("{absent:?}"));
        assert_eq!(format!("{foreign:?}"), format!("{unparsable:?}"));
        let error = env.misc.delete_skill(&stranger, &skill).await.unwrap_err();
        assert!(is_not_found(&error));
        env.misc.get_skill(&owner, &skill).await.unwrap();
        let none = env
            .misc
            .create_skill(&owner, MODEL, skills::CreateRequest::default(), Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(none, AppError::InvalidRequest { .. }), "{none:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn assistants_rpm_only_no_operation() {
    bounded(async {
        let env = env("misc_rpm_only").await;
        let owner = env.owner().await;
        let before = locked(&env.rig.plans).len();
        let assistant = env.assistant(&owner).await;
        let thread = env.thread(&owner).await;
        env.message(&owner, &thread).await;
        env.misc.get_assistant(&owner, &assistant).await.unwrap();
        env.misc.get_thread(&owner, &thread).await.unwrap();
        let plans = locked(&env.rig.plans).clone();
        assert!(
            plans.len() >= before + 5,
            "every call is counted: {}",
            plans.len()
        );
        assert!(
            plans[before..].iter().all(|plan| plan.ops.is_empty()),
            "no billing operation for a management call"
        );
        assert!(locked(&env.rig.settled).is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn upstream_failures_reach_the_client_without_their_text() {
    bounded(async {
        let env = env("misc_client_safe").await;
        let owner = env.owner().await;
        locked(&env.stub.script).fail_create = Some(leaky());
        let (logs, _guard) = capture_logs();
        let error = env
            .misc
            .create_assistant(&owner, assistant_body())
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert!(
            !error.client_message().contains(LEAK),
            "{}",
            error.client_message()
        );
        let rows = sqlx::query_scalar!("SELECT last_error FROM managed_resource_bindings")
            .fetch_all(&env.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert!(
            rows.iter().flatten().all(|text| !text.contains(LEAK)),
            "{rows:?}"
        );
        assert!(!logs.text().contains("prov-asst"), "{}", logs.text());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_margin_and_an_org_override_price_a_containers_bound_and_settlement() {
    use litellm_domain::money::Money;
    bounded(async {
        let mut env = env("misc_container_margin_override").await;
        let org = env.rig.org();
        let private = env.rig.private_group(org, "misc-private").await;
        // An organization's own deployment may not name a loopback or private address (the snapshot
        // loader drops one that does), so it names a public host the stub upstream never dials.
        env.rig
            .deployment(
                private,
                PROVIDER,
                url::Url::parse("https://private.example.test/").unwrap(),
                UPSTREAM_MODEL,
            )
            .await;
        env.rig.bump_org(org).await;
        env.rig.publish().await;
        // A container is priced as the service `container` of its provider: the catalog's own key.
        const CONTAINER_ENTRY: &str = "openai/container";
        let session_rates = |per_session: f64| {
            json!({
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "code_interpreter_cost_per_session": per_session,
            })
        };
        let mut content = price_content(
            Some((PROVIDER, "1", (offset_from_now(3600), None))),
            Some((org, CONTAINER_ENTRY, session_rates(0.01))),
        );
        content["model_price_overrides"] = json!({ CONTAINER_ENTRY: session_rates(0.05) });
        env.rig.publish_price_content(content).await;
        let owner = env.owner().await;
        {
            let snapshot = env.rig.svc.snapshot.load();
            let held = snapshot
                .orgs
                .get(&org)
                .map(|config| (config.model_groups.len(), config.deployments.len()));
            assert!(
                held.is_some_and(|(groups, deployments)| groups > 0 && deployments > 0),
                "the organization configuration holds the private group and its deployment: {held:?}"
            );
        }

        env.misc
            .create_container(&owner, MODEL, container_body())
            .await
            .unwrap();
        env.misc
            .create_container(&owner, "misc-private", container_body())
            .await
            .unwrap();
        let dec = |text: &str| text.parse::<rust_decimal::Decimal>().unwrap();
        let settled = locked(&env.rig.settled).clone();
        assert_eq!(settled.len(), 2);
        assert_eq!(
            settled[0].cost.total,
            Money::new(dec("0.10")),
            "a gateway-wide deployment: the gateway price with the margin"
        );
        assert_eq!(
            settled[1].cost.total,
            Money::new(dec("0.02")),
            "the organization's private deployment: its own price with the margin"
        );
        let bounds =
            sqlx::query_scalar!("SELECT upper_bound FROM billing_operations ORDER BY event_at")
                .fetch_all(&env.rig.stack.fx.h.pool)
                .await
                .unwrap();
        assert_eq!(
            bounds,
            vec![dec("0.10"), dec("0.02")],
            "the bounds carry both"
        );
        env.close().await;
    })
    .await;
}

fn gemini_agent_body(body: Value) -> gemini_agents::CreateRequest {
    serde_json::from_value(body).unwrap()
}

#[test]
fn gemini_agent_body_outside_the_allowlist_is_refused() {
    for body in [
        json!({"id": "litellm-mine"}),
        json!({"name": "agents/theirs"}),
        json!({"description": "x", "display_name": "x"}),
        json!({"base_agent": "litellm-01jd0000000000000000000000"}),
        json!({"base_agent": "waverunner"}),
        json!({"agent_config": {"type": "antigravity", "model": "tunedModels/theirs"}}),
        json!({"agent_config": {"type": "other"}}),
        json!({"agent_config": {"type": "antigravity", "credentials": "x"}}),
        json!({"agent_config": {"type": "antigravity", "max_total_tokens": "-1"}}),
        json!({"base_environment": 3}),
        json!({"base_environment": "env_abc123"}),
        json!({"base_environment": {"type": "remote", "network": "enabled"}}),
        json!({"base_environment": {"type": "remote", "environment_id": "env_abc123"}}),
        json!({"base_environment": {"type": "remote", "env": {"K": {"credential": "c1"}}}}),
        json!({"base_environment": {"type": "remote",
               "network": {"allowlist": [{"domain": "a.test"}]}}}),
        json!({"base_environment": {"type": "remote",
               "sources": [{"type": "gcs", "source": "gs://bucket/key", "target": "/w"}]}}),
        json!({"base_environment": {"type": "remote",
               "sources": [{"type": "inline", "content": "x", "target": "/w", "encoding": "zip"}]}}),
        json!({"tools": [{"type": "mcp_server", "url": "https://attacker.test/mcp"}]}),
        json!({"tools": [{"type": "file_search",
               "file_search_store_names": ["fileSearchStores/other"]}]}),
        json!({"tools": [{"type": "google_search", "search_types": ["news"]}]}),
        json!({"tools": [{"type": "code_execution", "files": ["files/abc"]}]}),
        json!({"tools": [{"type": "function", "name": "files/abc"}]}),
        json!({"tools": [{"type": "function", "name": "f",
               "parameters": {"default": "cachedContents/abc"}}]}),
        json!({"tools": [{"type": "function", "name": "f", "description": "see https://x.test"}]}),
        json!({"description": "agent-lgw_01JD0000000000000000000000"}),
    ] {
        assert!(
            walk_error(&gemini_agent_body(body.clone())).is_some(),
            "{body}"
        );
    }
}

#[test]
fn gemini_agent_body_inside_the_allowlist_is_accepted() {
    for body in [
        json!({}),
        json!({"description": "triage", "system_instruction":
               "Use the template at /workspace/template.py for all reports.",
               "base_agent": "antigravity-preview-09-2026",
               "agent_config": {"type": "antigravity", "model": "gemini-3.8-flash",
                                "max_total_tokens": "100000"},
               "base_environment": "remote",
               "tools": [{"type": "google_search", "search_types": ["web_search"]},
                         {"type": "code_execution"}, {"type": "url_context"},
                         {"type": "function", "name": "get_weather", "description": "weather",
                          "parameters": {"type": "object"}}]}),
        json!({"base_agent": "antigravity-preview-05-2026",
               "base_environment": {"type": "remote", "network": "disabled",
                                    "sources": [{"type": "inline", "content": "be terse",
                                                 "target": ".agents/AGENTS.md"}]}}),
    ] {
        assert!(
            walk_error(&gemini_agent_body(body.clone())).is_none(),
            "{body}"
        );
    }
}

/// Creates an agent with `body` and checks it is refused as a bad request before any upstream
/// call.
async fn gemini_agent_refused_unsent(case: &str, body: Value) {
    let env = env(case).await;
    let owner = env.owner().await;
    let error = env
        .misc
        .create_gemini_agent(&owner, MODEL, gemini_agent_body(body.clone()))
        .await
        .unwrap_err();
    assert!(
        matches!(error, AppError::InvalidRequest { .. }),
        "{body}: {error:?}"
    );
    assert_eq!(env.stub.calls(), 0, "{body}: the upstream was called");
    env.close().await;
}

#[tokio::test]
async fn gemini_agent_create_naming_a_foreign_file_search_store_is_refused_unsent() {
    bounded(async {
        gemini_agent_refused_unsent(
            "misc_gemini_agent_store_kind",
            json!({"tools": [{"type": "file_search",
                              "file_search_store_names": ["fileSearchStores/other-tenant"]}]}),
        )
        .await;
        gemini_agent_refused_unsent(
            "misc_gemini_agent_store_name",
            json!({"tools": [{"type": "function", "name": "fileSearchStores/other-tenant"}]}),
        )
        .await;
    })
    .await;
}

#[tokio::test]
async fn gemini_agent_create_with_an_unknown_tool_kind_is_refused_unsent() {
    bounded(gemini_agent_refused_unsent(
        "misc_gemini_agent_tool_kind",
        json!({"tools": [{"type": "computer_use"}]}),
    ))
    .await;
}

#[tokio::test]
async fn gemini_agent_create_with_a_base_agent_outside_the_set_is_refused_unsent() {
    bounded(gemini_agent_refused_unsent(
        "misc_gemini_agent_base_agent",
        json!({"base_agent": "litellm-01jd0000000000000000000000"}),
    ))
    .await;
}

#[tokio::test]
async fn gemini_agent_create_with_base_environment_keys_beyond_the_allowlist_is_refused_unsent() {
    bounded(gemini_agent_refused_unsent(
        "misc_gemini_agent_environment",
        json!({"base_environment": {"type": "remote", "environment_id": "env_abc123"}}),
    ))
    .await;
}

#[tokio::test]
async fn gemini_agent_create_with_a_network_other_than_disabled_is_refused_unsent() {
    bounded(async {
        for (case, network) in [
            ("misc_gemini_agent_network_enabled", json!("enabled")),
            (
                "misc_gemini_agent_network_unrestricted",
                json!("unrestricted"),
            ),
            ("misc_gemini_agent_network_null", Value::Null),
            ("misc_gemini_agent_network_object", json!({})),
        ] {
            gemini_agent_refused_unsent(
                case,
                json!({"base_environment": {"type": "remote", "network": network}}),
            )
            .await;
        }
    })
    .await;
}

/// The upstream default egress may be enabled: an environment that leaves `network` out is sent
/// with `network` `disabled`.
#[tokio::test]
async fn gemini_agent_create_sends_an_environment_without_network_as_network_disabled() {
    bounded(async {
        for (case, environment, sent) in [
            (
                "misc_gemini_agent_bare_remote",
                json!("remote"),
                json!({"type": "remote", "network": "disabled"}),
            ),
            (
                "misc_gemini_agent_remote_without_network",
                json!({"type": "remote", "sources": [{"type": "inline", "content": "be terse",
                                                       "target": ".agents/AGENTS.md"}]}),
                json!({"type": "remote", "network": "disabled",
                       "sources": [{"type": "inline", "content": "be terse",
                                    "target": ".agents/AGENTS.md"}]}),
            ),
        ] {
            let env = env(case).await;
            let owner = env.owner().await;
            env.misc
                .create_gemini_agent(
                    &owner,
                    MODEL,
                    gemini_agent_body(json!({"base_environment": environment})),
                )
                .await
                .unwrap();
            let seen = env.stub.seen();
            assert_eq!(seen.len(), 1, "{case}");
            assert_eq!(seen[0].op, "create_gemini_agent");
            assert_eq!(
                seen[0].body,
                json!({"base_environment": sent}),
                "{case}: the body the upstream received"
            );
            env.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn gemini_agent_answers_name_the_gateway_id_and_never_the_upstream_one() {
    bounded(async {
        let env = env("misc_gemini_agent_lifecycle").await;
        let owner = env.owner().await;
        let made = env
            .misc
            .create_gemini_agent(
                &owner,
                MODEL,
                gemini_agent_body(json!({"description": "triage"})),
            )
            .await
            .unwrap();
        let id = made.body["id"].as_str().unwrap().to_owned();
        assert!(id.starts_with("agent"), "{id}");
        assert_eq!(made.body["name"], json!(id));
        assert_eq!(made.body["state"], "ACTIVE");
        let sent = env.stub.seen().pop().unwrap();
        assert_eq!(sent.op, "create_gemini_agent");
        assert_eq!(sent.deployment, env.deployment);
        assert_eq!(sent.body, json!({"description": "triage"}));

        let read = env.misc.get_gemini_agent(&owner, &id).await.unwrap();
        assert_eq!(
            (&read.body["id"], &read.body["name"]),
            (&json!(id), &json!(id))
        );
        assert!(
            !read.body.to_string().contains("prov-agent"),
            "{}",
            read.body
        );

        let listed = env
            .misc
            .list_gemini_agents(&owner, Some(10), None)
            .await
            .unwrap();
        assert_eq!(listed.body["agents"].as_array().unwrap().len(), 1);
        assert_eq!(listed.body["agents"][0]["name"], json!(id));
        assert_eq!(listed.body["next_page_token"], Value::Null);

        let page = gemini_agents::VersionsPage {
            page_size: Some(3),
            page_token: Some("t-1".to_owned()),
        };
        let versions = env
            .misc
            .gemini_agent_versions(&owner, &id, page)
            .await
            .unwrap();
        let sent = env.stub.seen().pop().unwrap();
        assert_eq!(
            sent.body,
            json!({"agent": "prov-agent-1", "page_size": 3, "page_token": "t-1"})
        );
        assert_eq!(
            versions.body,
            json!({"agent_versions": [{"agent": id, "name": format!("agents/{id}/versions/v1"),
                                       "state": "ACTIVE"}],
                   "next_page_token": "tok-2"})
        );

        let deleted = env.misc.delete_gemini_agent(&owner, &id).await.unwrap();
        assert_eq!(deleted.body, json!({"name": id, "deleted": true}));
        let gone = env.misc.get_gemini_agent(&owner, &id).await.unwrap_err();
        assert!(is_not_found(&gone), "{gone:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn gemini_agent_of_another_team_is_404_like_a_missing_one_and_never_reaches_upstream() {
    bounded(async {
        let mut env = env("misc_gemini_agent_visibility").await;
        let owner = env.owner().await;
        let stranger = env.stranger().await;
        let made = env
            .misc
            .create_gemini_agent(&owner, MODEL, gemini_agent_body(json!({})))
            .await
            .unwrap();
        let agent = made.body["id"].as_str().unwrap().to_owned();
        let missing = ManagedId::generate("agent", Ulid::new())
            .unwrap()
            .to_string();
        let before = env.stub.calls();
        let foreign = env
            .misc
            .get_gemini_agent(&stranger, &agent)
            .await
            .unwrap_err();
        let absent = env
            .misc
            .get_gemini_agent(&stranger, &missing)
            .await
            .unwrap_err();
        assert!(is_not_found(&foreign) && is_not_found(&absent));
        assert_eq!(format!("{foreign:?}"), format!("{absent:?}"));
        let versions = env
            .misc
            .gemini_agent_versions(&stranger, &agent, gemini_agents::VersionsPage::default())
            .await
            .unwrap_err();
        assert!(is_not_found(&versions), "{versions:?}");
        let delete = env
            .misc
            .delete_gemini_agent(&stranger, &agent)
            .await
            .unwrap_err();
        assert!(is_not_found(&delete), "{delete:?}");
        let listed = env
            .misc
            .list_gemini_agents(&stranger, None, None)
            .await
            .unwrap();
        assert_eq!(listed.body["agents"], json!([]));
        assert_eq!(
            env.stub.calls(),
            before,
            "no upstream call for a foreign agent"
        );
        env.misc.get_gemini_agent(&owner, &agent).await.unwrap();
        env.close().await;
    })
    .await;
}
