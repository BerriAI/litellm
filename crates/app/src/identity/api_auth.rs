//! The single entry of API authentication (design §8.21.8, D3, R-8). Inference (P3),
//! administration (P6/P10) and MCP (P7) authenticate only through [`ApiAuthentication`], whose
//! one implementation is [`ApiAuthenticator`]; callers stay generic over the trait, so the
//! methods added later (JWT, introspection, webhook, trusted header, network controls) change
//! only its type parameters. This version carries the virtual-key path: the P2 key authenticator
//! is its internal building block, and the failure throttle counts the request context's client
//! IP.

use std::future::Future;
use std::sync::Arc;

use litellm_ports::auth::PrincipalRepo;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::limits::RateLimiter;
use litellm_ports::tenancy::Actor;

use crate::auth::{AuthError, Authenticator, Credentials, Principal, RequestContext};

pub trait ApiAuthentication: Send + Sync {
    /// The principal of an inference request; no credentials is `Unauthenticated`.
    fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Arc<Principal>, AuthError>> + Send;

    /// The actor of an administrative call, with its current roles; no credentials is
    /// `Unauthenticated`.
    fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Actor, AuthError>> + Send;
}

pub struct ApiAuthenticator<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> {
    keys: Arc<Authenticator<P, L, C, G>>,
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> ApiAuthenticator<P, L, C, G> {
    pub fn new(keys: Arc<Authenticator<P, L, C, G>>) -> ApiAuthenticator<P, L, C, G> {
        ApiAuthenticator { keys }
    }
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> ApiAuthentication
    for ApiAuthenticator<P, L, C, G>
{
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        let creds = creds.ok_or(AuthError::Unauthenticated)?;
        self.keys.authenticate_key(creds, ctx.client_ip).await
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        let creds = creds.ok_or(AuthError::Unauthenticated)?;
        self.keys.authenticate_key_admin(creds, ctx.client_ip).await
    }
}
