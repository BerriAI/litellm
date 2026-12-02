//! Authentication of managed agent identities on the data plane (design §8.23.7): a bearer token
//! whose application (`iss`, `tid`, `azp`) is bound to an agent is verified through the
//! [`ManagedIdentityVerifier`] and acts as that agent, in the agent owner's organization.
//!
//! Everything else is the inner chain's: a token that names no bound application, and every other
//! credential. A token that does name a bound application is never handed to the inner chain, so
//! it cannot be taken for a user, and it never reaches the management API: the route allowlist
//! (inference, MCP, agent routes) is judged before anything is read, an unbound, disabled or
//! stale binding is 401, and a gateway-wide agent, which has no organization to act in, is 401.

use std::net::IpAddr;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::KeyScope;
use litellm_domain::platform::agent::identity::route_allowed;
use litellm_ports::agent_identity::AgentIdentityRepo;
use litellm_ports::identity::JwksSource;
use litellm_ports::tenancy::Actor;

use super::identity::{
    ManagedCaller, ManagedIdentityError, ManagedIdentityVerifier, TrustedProviders,
};
use crate::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext, system_principal};
use crate::config::SnapshotHandle;
use crate::identity::api_auth::{ApiAuthentication, GrantedMcp, McpAuthenticated};

pub struct ManagedAuth<A, P, J, R> {
    inner: A,
    verifier: Arc<ManagedIdentityVerifier<P, J, R>>,
    snapshot: SnapshotHandle,
}

impl<A, P, J, R> ManagedAuth<A, P, J, R>
where
    A: ApiAuthentication,
    P: TrustedProviders,
    J: JwksSource,
    R: AgentIdentityRepo,
{
    pub fn new(
        inner: A,
        verifier: Arc<ManagedIdentityVerifier<P, J, R>>,
        snapshot: SnapshotHandle,
    ) -> Self {
        Self {
            inner,
            verifier,
            snapshot,
        }
    }

    /// The authentication chain this wraps.
    pub fn inner(&self) -> &A {
        &self.inner
    }

    /// The principal a managed token stands for, `None` when the token names no bound
    /// application (the inner chain judges it), or the refusal.
    async fn managed(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
        scope: KeyScope,
    ) -> Option<Result<Arc<Principal>, AuthError>> {
        let Some(Credentials::Bearer(token)) = creds else {
            return None;
        };
        let agent = self.verifier.agent_named(token).await?;
        Some(self.identity(agent, token, ctx, scope).await)
    }

    async fn identity(
        &self,
        agent: litellm_domain::ids::AgentId,
        token: &litellm_util::secret::SecretValue,
        ctx: &RequestContext,
        scope: KeyScope,
    ) -> Result<Arc<Principal>, AuthError> {
        if !route_allowed(&ctx.route) {
            tracing::info!(event = "auth_rejected", reason = "managed_route", route = %ctx.route);
            return Err(AuthError::Unauthenticated);
        }
        let caller = self
            .verifier
            .authenticate(agent, &ctx.route, token, Timestamp::now())
            .await
            .map_err(|error| match error {
                ManagedIdentityError::Unavailable => AuthError::Unavailable,
                other => {
                    tracing::info!(event = "auth_rejected", reason = "managed_identity", check = %other);
                    AuthError::Unauthenticated
                }
            })?;
        self.principal(&caller, scope)
    }

    fn principal(
        &self,
        caller: &ManagedCaller,
        scope: KeyScope,
    ) -> Result<Arc<Principal>, AuthError> {
        let Some(owner) = caller.owner else {
            tracing::info!(event = "auth_rejected", reason = "managed_global_agent");
            return Err(AuthError::Unauthenticated);
        };
        let mut principal = system_principal(&self.snapshot.load(), Some(owner))?;
        principal.agent = Some(caller.agent);
        principal.scopes = std::collections::BTreeSet::from([scope]);
        principal.subject.caller = litellm_domain::authz::Caller::External {
            user: None,
            method: litellm_domain::authz::AuthMethod::System,
            scopes: principal.scopes.clone(),
        };
        Ok(Arc::new(principal))
    }

    /// Whether the credentials are a managed identity's: such a caller never administers.
    async fn is_managed(&self, creds: Option<&Credentials>) -> bool {
        match creds {
            Some(Credentials::Bearer(token)) => self.verifier.agent_named(token).await.is_some(),
            _ => false,
        }
    }
}

impl<A, P, J, R> ApiAuthentication for ManagedAuth<A, P, J, R>
where
    A: ApiAuthentication,
    P: TrustedProviders,
    J: JwksSource,
    R: AgentIdentityRepo,
{
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        match self.managed(creds, ctx, KeyScope::Inference).await {
            Some(decided) => decided,
            None => self.inner.authenticate_inference(creds, ctx).await,
        }
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        if self.is_managed(creds).await {
            tracing::info!(event = "auth_rejected", reason = "managed_admin");
            return Err(AuthError::Unauthenticated);
        }
        self.inner.authenticate_admin(creds, ctx).await
    }

    async fn authenticate_mcp(
        &self,
        creds: &ApiCredentials,
        ctx: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        if let Some(decided) = self
            .managed(creds.gateway.as_ref(), ctx, KeyScope::Mcp)
            .await
        {
            return Ok(McpAuthenticated {
                principal: decided?,
                upstream_credential: creds.upstream.clone(),
                consumed: creds.consumed.clone(),
                client_id: None,
            });
        }
        self.inner.authenticate_mcp(creds, ctx).await
    }

    async fn authenticate_granted_mcp(
        &self,
        granted: GrantedMcp,
        ctx: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        self.inner.authenticate_granted_mcp(granted, ctx).await
    }

    async fn check_ip_refused(&self, ip: IpAddr) -> Result<(), AuthError> {
        self.inner.check_ip_refused(ip).await
    }

    async fn count_ip_failure(&self, ip: IpAddr, reason: &'static str) {
        self.inner.count_ip_failure(ip, reason).await
    }
}
