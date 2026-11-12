//! `FilesProvider` for the Gemini API (design §7.4.2 E-P5T22-8): a file is a Files API resource
//! `files/{token}`. The Files API cannot return an uploaded file, so the gateway translates the
//! OpenAI batch lines while the upload is still in hand and stores the Gemini lines. The only
//! file a client can read back is a file the service generated (a batch result), through the
//! translation of `gemini_batches`. No address a client or the upstream wrote is ever followed
//! with the API key, except the resumable upload address, which must be on the deployment's own
//! host and under the Files API upload path.

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderValue, Method};
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, FilesProvider, ProviderFuture,
    ProviderResourceRef, ResolvedCredentials, Upload, UpstreamError,
};
use litellm_protocol::{Extra, Nullable, files};
use serde::Deserialize;
use serde_json::json;
use url::Url;

use crate::gemini::GeminiAdapter;
use crate::gemini_batches::{View, translate_input};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, refused};

pub(crate) const FILES: &str = "files/";
pub(crate) const ERRORS: &str = "batch-error/";
const PURPOSE: &str = "batch";
const UPLOAD_FIELD: &str = "file";
const BATCH_MIME: &str = "application/jsonl";
const UPLOAD_PATHS: [&str; 2] = ["/upload/v1beta/files", "/resumable/upload/v1beta/files"];
const UPLOAD_URL_HEADER: &str = "x-goog-upload-url";
const GENERATED: &str = "GENERATED";
const MAX_TOKEN_BYTES: usize = 40;
pub(crate) const MAX_DOWNLOAD_BYTES: usize = 4 * MAX_RESPONSE_BYTES;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The id of a Files API resource name: lowercase letters, digits and `-`, at most 40.
pub(crate) fn is_token(token: &str, max: usize) -> bool {
    (1..=max).contains(&token.len())
        && token
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

pub(crate) fn file_token(name: &str) -> Option<&str> {
    name.strip_prefix(FILES)
        .filter(|token| is_token(token, MAX_TOKEN_BYTES))
}

fn resource_of(reference: &ProviderResourceRef) -> Result<Resource<'_>, UpstreamError> {
    let text = reference.expose();
    if let Some(token) = file_token(text) {
        return Ok(Resource::File(token));
    }
    text.strip_prefix(ERRORS)
        .filter(|token| is_token(token, MAX_TOKEN_BYTES))
        .map(Resource::Errors)
        .ok_or_else(bad_request)
}

enum Resource<'a> {
    File(&'a str),
    Errors(&'a str),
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

#[derive(Deserialize)]
struct Uploaded {
    file: FileWire,
}

#[derive(Deserialize)]
struct FileWire {
    name: Option<String>,
    #[serde(rename = "sizeBytes")]
    size: Option<String>,
    #[serde(rename = "displayName")]
    display: Option<String>,
    source: Option<String>,
    state: Option<String>,
}

impl FileWire {
    fn token(&self) -> Result<&str, UpstreamError> {
        self.name
            .as_deref()
            .and_then(file_token)
            .ok_or_else(malformed)
    }

    fn bytes(&self) -> Result<Option<u64>, UpstreamError> {
        self.size
            .as_deref()
            .map(|size| size.parse().map_err(|_| malformed()))
            .transpose()
    }

    fn status(&self) -> Result<&'static str, UpstreamError> {
        match self.state.as_deref() {
            None | Some("ACTIVE") => Ok("processed"),
            Some("PROCESSING") => Ok("uploaded"),
            Some("FAILED") => Ok("error"),
            Some(_) => Err(malformed()),
        }
    }
}

/// The resumable upload address the upstream named: on the deployment's own host and under an
/// upload path of the Files API, with no credentials, fragment or other host in it.
fn upload_target(base: &Url, location: &str) -> Result<Url, UpstreamError> {
    let url = base.join(location).map_err(|_| malformed())?;
    let on_base = url.scheme() == base.scheme()
        && url.host_str() == base.host_str()
        && url.port_or_known_default() == base.port_or_known_default()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none();
    let root = base.path().trim_end_matches('/');
    let on_path = UPLOAD_PATHS
        .iter()
        .any(|path| url.path() == format!("{root}{path}"));
    if on_base && on_path {
        Ok(url)
    } else {
        tracing::error!("gemini_upload_address_is_outside_the_deployment_host");
        Err(malformed())
    }
}

impl FilesProvider for GeminiAdapter {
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

impl GeminiAdapter {
    async fn create_file(
        &self,
        call: Call<'_, Upload<files::CreateRequest>>,
    ) -> Result<Created<files::File>, UpstreamError> {
        let d = call.deployment;
        let attempt = Attempt::of(&call);
        let Upload { fields, files } = call.request;
        if fields.purpose != PURPOSE || fields.expires_after.is_some() || !fields.extra.is_empty() {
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
            if data.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                return Err(bad_request());
            }
            data.extend_from_slice(&chunk);
        }
        let translated = translate_input(&data, d)?;
        let length = HeaderValue::from(translated.len());
        let address = self.start_upload(&attempt, &length).await?;
        let uploaded = self.finish_upload(&attempt, &address, translated).await?;
        let token = uploaded.token()?.to_owned();
        let mut view = file_view(&token, uploaded.bytes()?, part.filename);
        view.purpose = Some(fields.purpose);
        view.status = Some(uploaded.status()?.to_owned());
        Ok(Created {
            reference: ProviderResourceRef::new(format!("{FILES}{token}")),
            view,
        })
    }

    async fn start_upload(
        &self,
        attempt: &Attempt<'_>,
        length: &HeaderValue,
    ) -> Result<Url, UpstreamError> {
        let base = attempt.deployment.base_url;
        let url = endpoint(base, UPLOAD_PATHS[0], None);
        let name = format!(
            "litellm-{}",
            self.sender.deps.ids.ulid().to_string().to_lowercase()
        );
        let body = serde_json::to_vec(&json!({"file": {"displayName": name}}))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let headers = [
            (
                "x-goog-upload-protocol",
                HeaderValue::from_static("resumable"),
            ),
            ("x-goog-upload-command", HeaderValue::from_static("start")),
            ("x-goog-upload-header-content-length", length.clone()),
            (
                "x-goog-upload-header-content-type",
                HeaderValue::from_static(BATCH_MIME),
            ),
        ];
        let out = self.sender.request_with(
            attempt,
            Method::POST,
            &url,
            Bytes::from(body),
            Some(JSON),
            JSON,
            &headers,
        )?;
        let (headers, _) = self
            .sender
            .exchange_with_headers(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let location = headers
            .get(UPLOAD_URL_HEADER)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(malformed)?;
        upload_target(base, location)
    }

    async fn finish_upload(
        &self,
        attempt: &Attempt<'_>,
        address: &Url,
        data: Bytes,
    ) -> Result<FileWire, UpstreamError> {
        let headers = [
            ("x-goog-upload-offset", HeaderValue::from_static("0")),
            (
                "x-goog-upload-command",
                HeaderValue::from_static("upload, finalize"),
            ),
        ];
        let out =
            self.sender
                .request_with(attempt, Method::POST, address, data, None, JSON, &headers)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let uploaded: Uploaded = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        Ok(uploaded.file)
    }

    async fn fetch_file(
        &self,
        attempt: &Attempt<'_>,
        token: &str,
    ) -> Result<FileWire, UpstreamError> {
        let url = endpoint(
            attempt.deployment.base_url,
            &format!("/v1beta/{FILES}{token}"),
            None,
        );
        let out = self
            .sender
            .request(attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let wire: FileWire = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        if wire.token()? != token {
            return Err(malformed());
        }
        Ok(wire)
    }

    pub(crate) async fn download(
        &self,
        attempt: &Attempt<'_>,
        token: &str,
    ) -> Result<Bytes, UpstreamError> {
        let url = endpoint(
            attempt.deployment.base_url,
            &format!("/download/v1beta/{FILES}{token}:download"),
            Some("alt=media"),
        );
        let out = self
            .sender
            .request(attempt, Method::GET, &url, Bytes::new(), None, "*/*")?;
        self.sender.exchange(out, attempt, MAX_DOWNLOAD_BYTES).await
    }

    async fn get_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<files::File, UpstreamError> {
        let token = match resource_of(file)? {
            Resource::Errors(token) => return Ok(file_view(token, None, None)),
            Resource::File(token) => token,
        };
        let wire = self
            .fetch_file(&Attempt::bare(d, credentials), token)
            .await?;
        let mut view = file_view(token, wire.bytes()?, wire.display.clone());
        view.status = Some(wire.status()?.to_owned());
        Ok(view)
    }

    async fn delete_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let Resource::File(token) = resource_of(file)? else {
            return Ok(DeleteOutcome::AlreadyGone);
        };
        let attempt = Attempt::bare(d, credentials);
        let url = endpoint(d.base_url, &format!("/v1beta/{FILES}{token}"), None);
        let out = self
            .sender
            .request(&attempt, Method::DELETE, &url, Bytes::new(), None, JSON)?;
        match self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
        {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    async fn file_content(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let data = match resource_of(file)? {
            Resource::Errors(token) => self.batch_file(&attempt, token, &View::Errors).await?,
            Resource::File(token) => {
                let wire = self.fetch_file(&attempt, token).await?;
                if wire.source.as_deref() != Some(GENERATED) {
                    return Err(bad_request());
                }
                self.batch_file(&attempt, token, &View::Output).await?
            }
        };
        Ok(stream::once(std::future::ready(Ok(data))).boxed())
    }
}
