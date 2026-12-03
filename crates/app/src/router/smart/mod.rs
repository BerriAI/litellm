//! Smart routing in the application layer (design §8.24).

pub mod adaptive;
pub mod admin;
pub mod affinity;
pub mod baseline_recorder;
pub mod complexity;
pub mod embeddings_job;
pub mod feedback;
pub mod hook;
pub mod insight;
pub mod params;
pub mod quality;
pub mod rollup;
pub mod savings;
pub mod semantic;
pub mod shadow_consumer;
pub mod shadow_evals;
pub mod shadow_jobs;
pub mod shadow_runner;
pub mod shadow_stage;

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_protocol::embeddings;
use serde_json::json;

use crate::identity::api_auth::ApiAuthentication;
use crate::subcall::{
    EmbedReply, SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape,
};

/// How the router embeds text: as a child of `parent`, so the call is admitted, limited and
/// billed like any other.
pub trait Embedder: Send + Sync {
    fn embed<'a>(
        &'a self,
        parent: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>>;
}

impl<A: ApiAuthentication + 'static> Embedder for SubCallRunner<A> {
    fn embed<'a>(
        &'a self,
        parent: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            let request: embeddings::Request =
                serde_json::from_value(json!({ "model": model, "input": texts }))
                    .map_err(|_| SubCallError::Internal("rejected"))?;
            SubCallRunner::embed(
                self,
                parent,
                request,
                SubCallOpts {
                    timeout,
                    shape: SubCallShape::Independent,
                },
            )
            .await
        })
    }
}
