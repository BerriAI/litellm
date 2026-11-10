//! `VectorStoresProvider` on the OpenAI wire: stores, their files and the search.

use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, ProviderFuture, ProviderResourceRef,
    ResolvedCredentials, UnaryResult, VectorStoresProvider,
};
use litellm_protocol::vector_stores;

use crate::families::{Ctx, OpenAiFamilies, Spec, created};
use crate::usage::requested;

const STORES: &str = "vector_stores";
const FILES: &str = "files";

impl VectorStoresProvider for OpenAiFamilies {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, vector_stores::CreateRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStore>> {
        Box::pin(async move {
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

    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, vector_stores::SearchRequest>,
    ) -> UnaryResult<'a, vector_stores::SearchResponse> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&[STORES, store.expose(), "search"]).json(&call.request)?;
            Ok((self.json(&ctx, spec).await?, requested()))
        })
    }
}
