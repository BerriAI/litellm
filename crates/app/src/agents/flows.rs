//! What the HTTP edge of the agent registry calls: the management use cases and the data-plane
//! listing, behind one trait so that a route group holds one service type.

use std::future::Future;
use std::sync::Arc;

use litellm_domain::ids::{AgentId, GrantId};
use litellm_domain::platform::agent::record::{Agent, AgentSpec};
use litellm_ports::clock::IdGen;
use litellm_ports::config::Grantee;
use litellm_ports::platform::{AgentGrant, AgentOutbound, AgentRepo, Created, SearchModelSource};
use litellm_ports::tenancy::Actor;
use serde_json::Value;

use super::kill_switch::{AgentCredentials, Fired};
use super::service::{
    AgentError, AgentService, CredentialEdits, DiscoverRequest, IdempotencyRequest, ListQuery,
    Listed,
};
use crate::auth::Principal;
use crate::router::smart::Embedder;

pub trait AgentFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        spec: AgentSpec,
    ) -> impl Future<Output = Result<Agent, AgentError>> + Send;

    fn create_idempotent(
        &self,
        actor: &Actor,
        spec: AgentSpec,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<Created, AgentError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<Agent, AgentError>> + Send;

    fn list(&self, actor: &Actor) -> impl Future<Output = Result<Vec<Agent>, AgentError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
        spec: AgentSpec,
        edits: CredentialEdits,
    ) -> impl Future<Output = Result<u64, AgentError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<(), AgentError>> + Send;

    fn make_public(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, AgentError>> + Send;

    fn fire_kill_switch(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<Option<Fired>, AgentError>> + Send;

    fn discover(
        &self,
        actor: &Actor,
        request: DiscoverRequest,
    ) -> impl Future<Output = Result<Value, AgentError>> + Send;

    fn grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, AgentError>> + Send;

    fn revoke_grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grant: GrantId,
    ) -> impl Future<Output = Result<(), AgentError>> + Send;

    fn grants(
        &self,
        actor: &Actor,
        agent: AgentId,
    ) -> impl Future<Output = Result<Vec<AgentGrant>, AgentError>> + Send;

    fn listing(
        &self,
        caller: &Arc<Principal>,
        query: ListQuery,
    ) -> impl Future<Output = Result<Vec<Listed>, AgentError>> + Send;
}

impl<R, O, C, E, M, G> AgentFlows for AgentService<R, O, C, E, M, G>
where
    R: AgentRepo + 'static,
    O: AgentOutbound + 'static,
    C: AgentCredentials + 'static,
    E: Embedder + 'static,
    M: SearchModelSource + 'static,
    G: IdGen + 'static,
{
    fn create(
        &self,
        actor: &Actor,
        spec: AgentSpec,
    ) -> impl Future<Output = Result<Agent, AgentError>> + Send {
        AgentService::create(self, actor, spec)
    }

    fn create_idempotent(
        &self,
        actor: &Actor,
        spec: AgentSpec,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<Created, AgentError>> + Send {
        AgentService::create_idempotent(self, actor, spec, idempotency)
    }

    fn get(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<Agent, AgentError>> + Send {
        AgentService::get(self, actor, id)
    }

    fn list(&self, actor: &Actor) -> impl Future<Output = Result<Vec<Agent>, AgentError>> + Send {
        AgentService::list(self, actor)
    }

    fn update(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
        spec: AgentSpec,
        edits: CredentialEdits,
    ) -> impl Future<Output = Result<u64, AgentError>> + Send {
        AgentService::update(self, actor, id, expected_version, spec, edits)
    }

    fn delete(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<(), AgentError>> + Send {
        AgentService::delete(self, actor, id)
    }

    fn make_public(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, AgentError>> + Send {
        AgentService::make_public(self, actor, id, expected_version)
    }

    fn fire_kill_switch(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl Future<Output = Result<Option<Fired>, AgentError>> + Send {
        AgentService::fire_kill_switch(self, actor, id)
    }

    fn discover(
        &self,
        actor: &Actor,
        request: DiscoverRequest,
    ) -> impl Future<Output = Result<Value, AgentError>> + Send {
        AgentService::discover(self, actor, request)
    }

    fn grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, AgentError>> + Send {
        AgentService::grant(self, actor, agent, grantee)
    }

    fn revoke_grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grant: GrantId,
    ) -> impl Future<Output = Result<(), AgentError>> + Send {
        AgentService::revoke_grant(self, actor, agent, grant)
    }

    fn grants(
        &self,
        actor: &Actor,
        agent: AgentId,
    ) -> impl Future<Output = Result<Vec<AgentGrant>, AgentError>> + Send {
        AgentService::grants(self, actor, agent)
    }

    fn listing(
        &self,
        caller: &Arc<Principal>,
        query: ListQuery,
    ) -> impl Future<Output = Result<Vec<Listed>, AgentError>> + Send {
        AgentService::listing(self, caller, query)
    }
}
