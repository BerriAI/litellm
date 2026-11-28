//! `FilesProvider` on the OpenAI wire: `POST /files` (multipart), `GET` and `DELETE /files/{id}`,
//! `GET /files/{id}/content`.

use litellm_infra_providers_core::form::read_parts;
use litellm_infra_providers_core::services::wire::file_fields;
use litellm_ports::provider::{
    Created, DeleteOutcome, DeploymentView, FilesProvider, ProviderFuture, ProviderResourceRef,
    ResolvedCredentials, Upload,
};
use litellm_protocol::files;

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec, created};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_ports::provider::{Call, UpstreamError};

const FILE_FIELD: &str = "file";

impl FilesProvider for OpenAiFamilies {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { fields, files } = call.request;
            let parts = read_parts(files, &[FILE_FIELD], MAX_UPLOAD_BYTES).await?;
            if parts.len() != 1 {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            let spec = self.multipart(&["files"], &file_fields(&fields)?, &parts)?;
            let file: files::File = self.json(&ctx, spec).await?;
            Ok(created(&file.id.clone(), file))
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move {
            self.json(&Ctx::bare(d, c), Spec::get(&["files", file.expose()]))
                .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(&Ctx::bare(d, c), &["files", file.expose()])
                .await
        })
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<
        'a,
        futures_util::stream::BoxStream<'static, Result<bytes::Bytes, UpstreamError>>,
    > {
        Box::pin(async move {
            self.download(
                &Ctx::bare(d, c),
                Spec::get(&["files", file.expose(), "content"]),
            )
            .await
        })
    }
}
