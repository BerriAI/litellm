//! What the HTTP edge of the prompt registry calls, behind one trait so that a route group holds
//! one service type.

use std::future::Future;

use crate::agents::AgentCredentials;
use litellm_domain::ids::PromptId;
use litellm_domain::platform::prompt::template::PromptTemplate;
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    CreatedPrompt, PatchedVersion, Prompt, PromptRepo, PromptSourceRepo, PromptVersion,
    TemplateEngine,
};
use litellm_ports::tenancy::Actor;

use super::service::{
    AllowedPrompts, CreatePrompt, CreateSourcedPrompt, IdempotencyRequest, PromptError,
    PromptService, PromptVersions, TestPrompt, TestRequest,
};

pub trait PromptFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        request: CreatePrompt,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<CreatedPrompt, PromptError>> + Send;

    fn create_sourced(
        &self,
        actor: &Actor,
        request: CreateSourcedPrompt,
    ) -> impl Future<Output = Result<Prompt, PromptError>> + Send;

    fn put(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        template: PromptTemplate,
    ) -> impl Future<Output = Result<PromptVersion, PromptError>> + Send;

    fn patch(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        version_no: Option<u32>,
        template: PromptTemplate,
    ) -> impl Future<Output = Result<PatchedVersion, PromptError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: PromptId,
    ) -> impl Future<Output = Result<(), PromptError>> + Send;

    fn info(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<Prompt, PromptError>> + Send;

    fn versions(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<PromptVersions, PromptError>> + Send;

    fn list(
        &self,
        actor: &Actor,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<Vec<Prompt>, PromptError>> + Send;

    fn convert_dotprompt(&self, source: &str) -> Result<PromptTemplate, PromptError>;

    fn test(&self, actor: &Actor, request: TestPrompt) -> Result<TestRequest, PromptError>;
}

impl<R, E, C, G> PromptFlows for PromptService<R, E, C, G>
where
    R: PromptRepo + PromptSourceRepo + 'static,
    E: TemplateEngine + 'static,
    C: AgentCredentials + 'static,
    G: IdGen + 'static,
{
    fn create(
        &self,
        actor: &Actor,
        request: CreatePrompt,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<CreatedPrompt, PromptError>> + Send {
        PromptService::create(self, actor, request, idempotency)
    }

    fn create_sourced(
        &self,
        actor: &Actor,
        request: CreateSourcedPrompt,
    ) -> impl Future<Output = Result<Prompt, PromptError>> + Send {
        PromptService::create_sourced(self, actor, request)
    }

    fn put(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        template: PromptTemplate,
    ) -> impl Future<Output = Result<PromptVersion, PromptError>> + Send {
        PromptService::put(self, actor, id, expected_version, environment, template)
    }

    fn patch(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        version_no: Option<u32>,
        template: PromptTemplate,
    ) -> impl Future<Output = Result<PatchedVersion, PromptError>> + Send {
        PromptService::patch(
            self,
            actor,
            id,
            expected_version,
            environment,
            version_no,
            template,
        )
    }

    fn delete(
        &self,
        actor: &Actor,
        id: PromptId,
    ) -> impl Future<Output = Result<(), PromptError>> + Send {
        PromptService::delete(self, actor, id)
    }

    fn info(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<Prompt, PromptError>> + Send {
        PromptService::info(self, actor, id, permitted)
    }

    fn versions(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<PromptVersions, PromptError>> + Send {
        PromptService::versions(self, actor, id, permitted)
    }

    fn list(
        &self,
        actor: &Actor,
        permitted: &AllowedPrompts,
    ) -> impl Future<Output = Result<Vec<Prompt>, PromptError>> + Send {
        PromptService::list(self, actor, permitted)
    }

    fn convert_dotprompt(&self, source: &str) -> Result<PromptTemplate, PromptError> {
        PromptService::convert_dotprompt(self, source)
    }

    fn test(&self, actor: &Actor, request: TestPrompt) -> Result<TestRequest, PromptError> {
        PromptService::test(self, actor, request)
    }
}
