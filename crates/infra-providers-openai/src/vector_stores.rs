//! `VectorStoresProvider` on the OpenAI wire: stores, their files and the search.

use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, ProviderFuture, ProviderResourceRef,
    ResolvedCredentials, UnaryResult, VectorStoresProvider,
};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_protocol::{Extra, vector_stores};

use crate::families::{Ctx, OpenAiFamilies, Spec, created};
use crate::usage::requested;

const STORES: &str = "vector_stores";
const FILES: &str = "files";
const CONTENT: &str = "content";
/// The attribute the reference keeps to itself (`_visible_attributes`).
const HIDDEN_ATTRIBUTE: &str = "hidden_params";

/// Refuses, before anything is sent, a request that carries a key the vector store type does not
/// name: the body goes on whole, under the deployment key (user ruling 122).
fn no_extra(extra: &Extra) -> Result<(), litellm_ports::provider::UpstreamError> {
    if extra.is_empty() {
        Ok(())
    } else {
        Err(refused(UpstreamErrorClass::BadRequest))
    }
}

/// The attributes an update sends, as the reference's `_visible_attributes`: every string
/// attribute but `hidden_params`, all of them, so that the provider enforces its own key limit.
fn visible_attributes(
    attributes: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    attributes
        .iter()
        .filter(|(name, value)| name.as_str() != HIDDEN_ATTRIBUTE && value.is_string())
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

impl VectorStoresProvider for OpenAiFamilies {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, vector_stores::CreateRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStore>> {
        Box::pin(async move {
            no_extra(&call.request.extra)?;
            let ctx = Ctx::of(&call);
            let store: vector_stores::VectorStore = self
                .json(&ctx, Spec::post(&[STORES]).json(&call.request)?)
                .await?;
            Ok(created(&store.id.clone(), store))
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStore> {
        Box::pin(async move {
            self.json(&Ctx::bare(d, c), Spec::get(&[STORES, store.expose()]))
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        request: &'a vector_stores::UpdateRequest,
    ) -> ProviderFuture<'a, vector_stores::VectorStore> {
        Box::pin(async move {
            let spec = Spec::post(&[STORES, store.expose()]).json(request)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(&Ctx::bare(d, c), &[STORES, store.expose()])
                .await
        })
    }

    fn create_file_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, vector_stores::CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStoreFile>> {
        Box::pin(async move {
            no_extra(&call.request.extra)?;
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&[STORES, store.expose(), FILES]).json(&call.request)?;
            let file: vector_stores::VectorStoreFile = self.json(&ctx, spec).await?;
            Ok(created(&file.id.clone(), file))
        })
    }

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFile> {
        Box::pin(async move {
            let spec = Spec::get(&[STORES, store.expose(), FILES, file.expose()]);
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(
                &Ctx::bare(d, c),
                &[STORES, store.expose(), FILES, file.expose()],
            )
            .await
        })
    }

    fn update_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
        request: &'a vector_stores::UpdateFileRequest,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFile> {
        Box::pin(async move {
            let body = vector_stores::UpdateFileRequest {
                attributes: visible_attributes(&request.attributes),
            };
            let spec = Spec::post(&[STORES, store.expose(), FILES, file.expose()]).json(&body)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn file_content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFileContent> {
        Box::pin(async move {
            let spec = Spec::get(&[STORES, store.expose(), FILES, file.expose(), CONTENT]);
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, vector_stores::SearchRequest>,
    ) -> UnaryResult<'a, vector_stores::SearchResponse> {
        Box::pin(async move {
            no_extra(&call.request.extra)?;
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&[STORES, store.expose(), "search"]).json(&call.request)?;
            Ok((self.json(&ctx, spec).await?, requested()))
        })
    }
}
