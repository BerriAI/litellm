//! The production side of what the built-in plugins ask of the call they run in (design §8.23):
//! asking the model again, resolving the caller, billing an execution, embedding for scoring and
//! noting what compression saved. Every one reads the [`CallScope`] of the hook that is running and
//! refuses a context that is not that call's, so a plugin can only act as the call it serves.

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{ApiKeyId, SandboxProfileId};
use litellm_ports::plugin::{CallContextView, PrincipalSummary};
use serde_json::Value;
use ulid::Ulid;

use super::rerun::{RerunFailure, RerunModel};
use crate::admission::AdmissionFailure;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallEndpoint, CallPipeline, CallResponse, CallScope, ChatEndpoint, InternalCall,
    MessagesEndpoint, PipelineServices, ResponseBody, ResponsesEndpoint,
};
use crate::platform::compression::{EmbedFailure, SavingsSink, ScoreEmbedder, control_entry};
use crate::platform::skills::{CallerResolver, SkillBundle, SkillSource, SkillSourceError};
use crate::router::smart::Embedder;
use crate::sandbox::code_exec::{ExecutionScopes, MeterFailure, Wire};
use crate::sandbox::{BillingScope, ExecutionScope, SessionCaller};
use crate::subcall::{SubCallParent, internal_inbound};

const ROUTE: &str = "/internal/plugin-rerun";

/// The scope of the running hook when `who` is the caller it runs for.
fn scope_of(who: &PrincipalSummary) -> Option<CallScope> {
    let scope = CallScope::current()?;
    let key = scope
        .principal
        .key
        .unwrap_or_else(|| ApiKeyId::new(Ulid::nil()));
    (key == who.key_id && Some(scope.principal.team) == who.team_id).then_some(scope)
}

/// [`CallerResolver`] for the call in flight: the principal of the hook that is running.
pub struct ScopedCaller;

impl CallerResolver for ScopedCaller {
    fn resolve<'a>(
        &'a self,
        who: &'a PrincipalSummary,
    ) -> BoxFuture<'a, Option<Arc<crate::auth::Principal>>> {
        Box::pin(async move { scope_of(who).map(|scope| scope.principal) })
    }
}

/// [`ExecutionScopes`] for the call in flight: the request, the principal's budgets and the one
/// sandbox profile code runs under.
pub struct ScopedExecutionScopes {
    profile: SandboxProfileId,
}

impl ScopedExecutionScopes {
    pub fn new(profile: SandboxProfileId) -> ScopedExecutionScopes {
        ScopedExecutionScopes { profile }
    }
}

impl ExecutionScopes for ScopedExecutionScopes {
    fn scope<'a>(
        &'a self,
        ctx: &'a CallContextView,
    ) -> BoxFuture<'a, Result<ExecutionScope, MeterFailure>> {
        Box::pin(async move {
            let scope = scope_of(&ctx.principal).ok_or(MeterFailure::Unavailable)?;
            let caller = SessionCaller::from_principal(&scope.principal);
            let billing =
                BillingScope::of(&caller, self.profile).map_err(|_| MeterFailure::Unavailable)?;
            Ok(ExecutionScope {
                request: scope.request_id,
                scope: billing,
                profile: self.profile,
            })
        })
    }
}

/// [`ScoreEmbedder`] over the booked embedding sub call: the caller's principal pays for it as an
/// operation of its own under the request, with the origin `compaction`.
pub struct ScopedEmbedder<E> {
    embedder: Arc<E>,
    model: String,
    timeout: Duration,
}

impl<E> ScopedEmbedder<E> {
    pub fn new(embedder: Arc<E>, model: String, timeout: Duration) -> ScopedEmbedder<E> {
        ScopedEmbedder {
            embedder,
            model,
            timeout,
        }
    }
}

impl<E: Embedder> ScoreEmbedder for ScopedEmbedder<E> {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContextView,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, EmbedFailure>> {
        Box::pin(async move {
            let scope = scope_of(&ctx.principal).ok_or(EmbedFailure::Failed)?;
            let parent = SubCallParent {
                principal: scope.principal,
                request_id: Some(scope.request_id),
                origin: UsageOrigin::Compaction,
                cancel: scope.cancel,
                deadline: Instant::now() + self.timeout,
            };
            self.embedder
                .embed(&parent, &self.model, texts, self.timeout)
                .await
                .map(|reply| reply.vectors)
                .map_err(|_| EmbedFailure::Failed)
        })
    }
}

/// [`SavingsSink`] that lists what compression saved among the controls of the call's usage event.
pub struct ControlsSavings;

impl SavingsSink for ControlsSavings {
    fn record(&self, ctx: &CallContextView, call: &str, saved_tokens: u64) {
        if let Some(scope) = scope_of(&ctx.principal) {
            tracing::info!(event = "compression_saved_tokens", call, saved_tokens);
            scope.note_control(control_entry(saved_tokens));
        }
    }
}

/// [`RerunModel`] on the call pipelines: a rerun is a call of its own as the principal of the
/// call it serves, under the same request id as part `n`, so it is admitted, bounded, billed and
/// checked by the request's guardrails like the call before it. It is an internal call, so the
/// gateway plugins do not run on it.
pub struct PipelineRerun<A: ApiAuthentication + 'static> {
    chat: CallPipeline<ChatEndpoint, A>,
    messages: CallPipeline<MessagesEndpoint, A>,
    responses: CallPipeline<ResponsesEndpoint, A>,
}

impl<A: ApiAuthentication + 'static> PipelineRerun<A> {
    pub fn new(services: Arc<PipelineServices<A>>) -> PipelineRerun<A> {
        PipelineRerun {
            chat: CallPipeline::new(Arc::clone(&services)),
            messages: CallPipeline::new(Arc::clone(&services)),
            responses: CallPipeline::new(services),
        }
    }

    async fn call<E: CallEndpoint>(
        pipeline: &CallPipeline<E, A>,
        scope: CallScope,
        request: Value,
        part: u32,
    ) -> Result<Value, RerunFailure> {
        let typed: E::Req =
            serde_json::from_value(request.clone()).map_err(|_| RerunFailure::Failed)?;
        let mut inbound = internal_inbound(ROUTE, scope.cancel.clone());
        inbound.request_id = scope.request_id;
        inbound.body = Bytes::from(serde_json::to_vec(&request).map_err(|_| RerunFailure::Failed)?);
        let call = InternalCall {
            parent: None,
            origin: UsageOrigin::User,
            single_attempt: false,
            part_index: part,
            guarded: true,
            run_gateway_plugins: false,
            job_budget: None,
        };
        let CallResponse { body, .. } = pipeline
            .run_internal(scope.principal, inbound, typed, call)
            .await
            .map_err(failure_of)?;
        let ResponseBody::Complete(response) = body else {
            return Err(RerunFailure::Failed);
        };
        serde_json::to_value(&response).map_err(|_| RerunFailure::Failed)
    }
}

fn failure_of(error: AppError) -> RerunFailure {
    match error {
        AppError::Admission(AdmissionFailure::BudgetExceeded { .. }) => RerunFailure::BudgetDenied,
        AppError::Cancelled => RerunFailure::Cancelled,
        other => {
            tracing::warn!(error = %other, "a plugin rerun failed");
            RerunFailure::Failed
        }
    }
}

impl<A: ApiAuthentication + 'static> RerunModel for PipelineRerun<A> {
    fn rerun<'a>(
        &'a self,
        ctx: &'a CallContextView,
        request: Value,
        part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>> {
        Box::pin(async move {
            let scope = scope_of(&ctx.principal).ok_or(RerunFailure::Failed)?;
            match Wire::of_request(&request) {
                Wire::Responses => Self::call(&self.responses, scope, request, part_index).await,
                Wire::Chat => Self::call(&self.chat, scope, request, part_index).await,
                Wire::Messages => Self::call(&self.messages, scope, request, part_index).await,
            }
        })
    }
}

/// A collaborator that exists only once the pipeline services do, though the plugins that need it
/// are part of those services: it is bound after construction and refuses until then.
pub struct Late<T: ?Sized>(Arc<OnceLock<Arc<T>>>);

impl<T: ?Sized> Clone for Late<T> {
    fn clone(&self) -> Late<T> {
        Late(Arc::clone(&self.0))
    }
}

impl<T: ?Sized> Default for Late<T> {
    fn default() -> Late<T> {
        Late(Arc::new(OnceLock::new()))
    }
}

impl<T: ?Sized> Late<T> {
    /// Binds the collaborator; a second binding is ignored.
    pub fn bind(&self, value: Arc<T>) {
        if self.0.set(value).is_err() {
            tracing::error!(event = "late_collaborator_bound_twice");
        }
    }

    pub(crate) fn get(&self) -> Option<&Arc<T>> {
        self.0.get()
    }
}

impl RerunModel for Late<dyn RerunModel> {
    fn rerun<'a>(
        &'a self,
        ctx: &'a CallContextView,
        request: Value,
        part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>> {
        match self.get() {
            Some(inner) => inner.rerun(ctx, request, part_index),
            None => Box::pin(std::future::ready(Err(RerunFailure::Failed))),
        }
    }
}

impl Embedder for Late<dyn Embedder> {
    fn embed<'a>(
        &'a self,
        parent: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<crate::subcall::EmbedReply, crate::subcall::SubCallError>> {
        match self.get() {
            Some(inner) => inner.embed(parent, model, texts, timeout),
            None => Box::pin(std::future::ready(Err(
                crate::subcall::SubCallError::Internal("not_ready"),
            ))),
        }
    }
}

impl SkillSource for Late<dyn SkillSource> {
    fn load<'a>(
        &'a self,
        who: &'a PrincipalSummary,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SkillBundle>, SkillSourceError>> {
        match self.get() {
            Some(inner) => inner.load(who, id),
            None => Box::pin(std::future::ready(Err(SkillSourceError::Unavailable))),
        }
    }
}
