//! `FilesProvider` on the OpenAI wire: `POST /files` (multipart), `GET` and `DELETE /files/{id}`,
//! `GET /files/{id}/content`.

use litellm_infra_providers_core::form::read_parts;
use litellm_ports::provider::{
    Created, DeleteOutcome, DeploymentView, FilesProvider, ProviderFuture, ProviderResourceRef,
    ResolvedCredentials, Upload,
};
use litellm_protocol::files;
use serde_json::{Map, Value};

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec, created};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_ports::provider::{Call, UpstreamError};

const FILE_FIELD: &str = "file";

/// The text fields of a file upload; `expires_after` is sent as its two bracketed fields.
fn text_fields(request: &files::CreateRequest) -> Result<Value, UpstreamError> {
    let Value::Object(mut fields) =
        serde_json::to_value(request).map_err(|_| refused(UpstreamErrorClass::Server))?
    else {
        return Err(refused(UpstreamErrorClass::Server));
    };
    if let Some(Value::Object(expiry)) = fields.remove("expires_after") {
        let bracketed: Map<String, Value> = expiry
            .into_iter()
            .map(|(name, value)| (format!("expires_after[{name}]"), value))
            .collect();
        fields.extend(bracketed);
    }
    Ok(Value::Object(fields))
}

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
            let spec = self.multipart(&["files"], &text_fields(&fields)?, &parts)?;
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
