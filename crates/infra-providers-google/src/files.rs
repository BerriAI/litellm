//! `FilesProvider` for Vertex AI (design §7.4.2 E-P5T22-5): a file is a Cloud Storage object
//! `litellm/files/{id}` in the deployment's bucket. The gateway only ever names objects it
//! generated, so an address the client wrote never reaches the upstream. The output and error
//! files of a batch are the virtual files of `batches`, which are read through the translation
//! and cannot be uploaded to.

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, FilesProvider, ProviderFuture,
    ProviderResourceRef, ResolvedCredentials, Upload, UpstreamError,
};
use litellm_protocol::{Extra, Nullable, files};

use crate::batches::{FILES, View};
use crate::gcs::{MAX_OBJECT_BYTES, bucket_of, is_object};
use crate::vertex::VertexAdapter;
use crate::{Attempt, refused};

const PURPOSES: [&str; 2] = ["batch", "fine-tune"];
const UPLOAD_FIELD: &str = "file";

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn not_found() -> UpstreamError {
    UpstreamError {
        status: Some(404),
        ..refused(UpstreamErrorClass::NotFound)
    }
}

/// The object of a gateway file: a Cloud Storage object under `litellm/files/`.
pub(crate) fn object_of(object: &str) -> Result<&str, UpstreamError> {
    if object.starts_with(FILES) && is_object(object) {
        Ok(object)
    } else {
        Err(bad_request())
    }
}

fn file_view(id: &str, bytes: Option<u64>, filename: Option<String>) -> files::File {
    files::File {
        id: id.to_owned(),
        object: Some("file".to_owned()),
        bytes,
        filename,
        purpose: None,
        status: Some("processed".to_owned()),
        expires_at: Nullable::Absent,
        extra: Extra::default(),
    }
}

impl FilesProvider for VertexAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(self.create_file(call))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(self.get_file(d, c, file))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.delete_file(d, c, file))
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(self.file_content(d, c, file))
    }
}

impl VertexAdapter {
    async fn create_file(
        &self,
        call: Call<'_, Upload<files::CreateRequest>>,
    ) -> Result<Created<files::File>, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        bucket_of(d)?;
        let attempt = Attempt::of(&call);
        let Upload { fields, files } = call.request;
        if !PURPOSES.contains(&fields.purpose.as_str())
            || fields.expires_after.is_some()
            || !fields.extra.is_empty()
        {
            return Err(bad_request());
        }
        let Ok([part]) = <[_; 1]>::try_from(files) else {
            return Err(bad_request());
        };
        if part.field != UPLOAD_FIELD {
            return Err(bad_request());
        }
        let mut body = part.body;
        let mut data = Vec::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|_| refused(UpstreamErrorClass::Connection))?;
            if data.len().saturating_add(chunk.len()) > MAX_OBJECT_BYTES {
                return Err(bad_request());
            }
            data.extend_from_slice(&chunk);
        }
        let id = self.sender.deps.ids.ulid().to_string().to_lowercase();
        let object = format!("{FILES}{id}");
        let size = self
            .put_object(&attempt, &object, Bytes::from(data))
            .await?;
        let mut view = file_view(&id, Some(size), part.filename);
        view.purpose = Some(fields.purpose);
        Ok(Created {
            reference: ProviderResourceRef::new(object),
            view,
        })
    }

    async fn get_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<files::File, UpstreamError> {
        self.pinned(d.base_url)?;
        if let Some(view) = View::of(file.expose()) {
            return Ok(file_view(view.id(), None, None));
        }
        let object = object_of(file.expose())?;
        let attempt = Attempt::bare(d, credentials);
        let size = self
            .object_size(&attempt, object)
            .await?
            .ok_or_else(not_found)?;
        let id = object.rsplit('/').next().unwrap_or(object);
        Ok(file_view(id, Some(size), None))
    }

    async fn delete_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        self.pinned(d.base_url)?;
        match View::of(file.expose()) {
            Some(View::Output(id)) => {
                self.remove_batch_output(d, credentials, id).await?;
                return Ok(DeleteOutcome::Deleted);
            }
            Some(View::Errors(_)) => return Ok(DeleteOutcome::AlreadyGone),
            None => {}
        }
        let object = object_of(file.expose())?;
        self.delete_object(&Attempt::bare(d, credentials), object)
            .await
    }

    async fn file_content(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        self.pinned(d.base_url)?;
        let data = match View::of(file.expose()) {
            Some(view) => self.batch_file(d, credentials, &view).await?,
            None => {
                let object = object_of(file.expose())?;
                self.get_object(&Attempt::bare(d, credentials), object)
                    .await?
            }
        };
        Ok(stream::once(std::future::ready(Ok(data))).boxed())
    }
}
