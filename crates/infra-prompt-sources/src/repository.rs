//! Reading one prompt file from GitLab or Bitbucket over the outbound seam. The seam checks every
//! address against the URL policy and never follows a redirect, so a source that answers with a
//! redirect is a source that is not available.

use futures_util::future::BoxFuture;
use litellm_domain::platform::prompt::source::{Repository, SourceConfig};
use litellm_ports::platform::{
    AgentOutbound, OutboundCall, OutboundFailure, PromptSource, SourceError, SourceRequest,
};
use litellm_util::secret::SecretValue;

const GITLAB_TOKEN_HEADER: &str = "private-token";

pub struct RepositorySource<O> {
    outbound: O,
}

impl<O: AgentOutbound> RepositorySource<O> {
    pub fn new(outbound: O) -> RepositorySource<O> {
        RepositorySource { outbound }
    }

    async fn read(&self, request: &SourceRequest<'_>) -> Result<String, SourceError> {
        let url = request
            .config
            .file_url(request.reference)
            .map_err(|_| SourceError::Refused)?;
        let call = OutboundCall {
            method: http::Method::GET,
            url,
            headers: headers(request.config, request.token),
            body: None,
            timeout: request.limits.timeout,
            max_body_bytes: request.limits.max_bytes.saturating_add(1),
            network: request.network,
        };
        let reply = self
            .outbound
            .send(&call)
            .await
            .map_err(|failure| match failure {
                OutboundFailure::Refused => SourceError::Refused,
                OutboundFailure::Unreachable | OutboundFailure::Timeout => SourceError::Unavailable,
            })?;
        match reply.status {
            200 => {}
            404 => return Err(SourceError::NotFound),
            _ => return Err(SourceError::Unavailable),
        }
        if reply.body.len() > request.limits.max_bytes {
            return Err(SourceError::TooLarge);
        }
        String::from_utf8(reply.body.to_vec()).map_err(|_| SourceError::NotText)
    }
}

fn headers(config: &SourceConfig, token: Option<&SecretValue>) -> Vec<(String, SecretValue)> {
    let Some(token) = token else {
        return Vec::new();
    };
    let header = match config.repository {
        Repository::Gitlab { .. } => (
            GITLAB_TOKEN_HEADER.to_owned(),
            SecretValue::new(token.expose().to_owned()),
        ),
        Repository::Bitbucket { .. } => (
            "authorization".to_owned(),
            SecretValue::new(format!("Bearer {}", token.expose())),
        ),
    };
    vec![header]
}

impl<O: AgentOutbound> PromptSource for RepositorySource<O> {
    fn fetch<'a>(
        &'a self,
        request: &'a SourceRequest<'a>,
    ) -> BoxFuture<'a, Result<String, SourceError>> {
        Box::pin(self.read(request))
    }
}
