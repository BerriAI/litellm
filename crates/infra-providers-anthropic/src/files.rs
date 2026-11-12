//! `FilesProvider` on Anthropic's Files API (design §7.4.2 E-P5T23-2): `POST /v1/files`
//! (multipart, one `file` part, optional `expires_in_seconds`), `GET` and `DELETE
//! /v1/files/{id}`, and `GET /v1/files/{id}/content` for the files the service generated.
//! Anthropic scopes a file to the workspace of the key, so whose file an id is stays the
//! gateway's decision: this adapter only ever puts an id it has checked into a path.

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::{body_of, refused};
use litellm_infra_providers_core::form::{Form, read_parts};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, FilesProvider, ProviderFuture,
    ProviderResourceRef, ResolvedCredentials, Upload, UpstreamError,
};
use litellm_protocol::{Extra, Nullable, files};
use serde::Deserialize;
use serde_json::Value;

use crate::skills::{Attempt, MAX_UPLOAD_BYTES, SkillsAdapter};

const COLLECTION: &str = "files";
const PURPOSES: [&str; 2] = ["user_data", "vision"];
const UPLOAD_FIELD: &str = "file";
const ID_PREFIX: &str = "file_";
const MAX_ID_BYTES: usize = 64;
const MIN_EXPIRY_SECONDS: u64 = 3_600;
const MAX_EXPIRY_SECONDS: u64 = 7_776_000;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn malformed() -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(UpstreamErrorClass::Server)
    }
}

fn id_of(reference: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    let id = reference.expose();
    let plain = id.len() <= MAX_ID_BYTES
        && id.starts_with(ID_PREFIX)
        && id.len() > ID_PREFIX.len()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    if plain { Ok(id) } else { Err(bad_request()) }
}

/// The `expires_after` of an OpenAI upload as Anthropic's `expires_in_seconds`.
fn expiry_seconds(expires_after: &Value) -> Result<u64, UpstreamError> {
    let fields = expires_after.as_object().ok_or_else(bad_request)?;
    let anchored = fields.get("anchor").and_then(Value::as_str) == Some("created_at");
    let seconds = fields
        .get("seconds")
        .and_then(Value::as_u64)
        .filter(|seconds| (MIN_EXPIRY_SECONDS..=MAX_EXPIRY_SECONDS).contains(seconds));
    match (fields.len(), anchored, seconds) {
        (2, true, Some(seconds)) => Ok(seconds),
        _ => Err(bad_request()),
    }
}

#[derive(Deserialize)]
struct Wire {
    id: String,
    filename: Option<String>,
    size_bytes: Option<u64>,
    expires_at: Option<String>,
}

impl Wire {
    fn into_view(self, purpose: Option<String>) -> Result<files::File, UpstreamError> {
        let expires_at = match self.expires_at {
            None => Nullable::Null,
            Some(text) => {
                let at: jiff::Timestamp = text.parse().map_err(|_| malformed())?;
                Nullable::Value(u64::try_from(at.as_second()).map_err(|_| malformed())?)
            }
        };
        Ok(files::File {
            id: self.id,
            object: Some("file".to_owned()),
            bytes: self.size_bytes,
            filename: self.filename,
            purpose,
            status: Some("processed".to_owned()),
            expires_at,
            extra: Extra::default(),
        })
    }
}

impl FilesProvider for SkillsAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            let attempt = Attempt {
                route: PodRoute::of(&call),
                timeouts: call.timeouts,
                budget: call.request_budget,
            };
            let (d, credentials) = (call.deployment, call.credentials);
            let Upload { fields, files } = call.request;
            if !PURPOSES.contains(&fields.purpose.as_str()) || !fields.extra.is_empty() {
                return Err(bad_request());
            }
            let expiry = fields
                .expires_after
                .as_ref()
                .map(expiry_seconds)
                .transpose()?;
            let mut parts = read_parts(files, &[UPLOAD_FIELD], MAX_UPLOAD_BYTES).await?;
            let count = parts.len();
            let (Some(part), 1) = (parts.first_mut(), count) else {
                return Err(bad_request());
            };
            UPLOAD_FIELD.clone_into(&mut part.field);
            let boundary = format!("litellm-{}", self.deps.ids.ulid());
            let mut form = Form::new(&boundary);
            if let Some(seconds) = expiry {
                form = form.text("expires_in_seconds", &seconds.to_string());
            }
            let payload = form.file(part).finish()?;
            let wire: Wire = self
                .exchange(
                    d,
                    credentials,
                    Method::POST,
                    &[COLLECTION],
                    Some(payload),
                    attempt,
                )
                .await?;
            Ok(Created {
                reference: ProviderResourceRef::new(&wire.id),
                view: wire.into_view(Some(fields.purpose))?,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move {
            let id = id_of(file)?;
            let wire: Wire = self
                .exchange(d, c, Method::GET, &[COLLECTION, id], None, Attempt::bare())
                .await?;
            if wire.id != id {
                return Err(malformed());
            }
            wire.into_view(None)
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            let id = id_of(file)?;
            let deleted: Result<serde::de::IgnoredAny, UpstreamError> = self
                .exchange(
                    d,
                    c,
                    Method::DELETE,
                    &[COLLECTION, id],
                    None,
                    Attempt::bare(),
                )
                .await;
            match deleted {
                Ok(_) => Ok(DeleteOutcome::Deleted),
                Err(err) if err.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
                Err(err) => Err(err),
            }
        })
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            let id = id_of(file)?;
            let attempt = Attempt::bare();
            let (transport, request) = self.request(
                d,
                c,
                Method::GET,
                &[COLLECTION, id, "content"],
                None,
                attempt.route,
            )?;
            let (_, body) = body_of(
                &transport,
                request,
                &attempt.timeouts,
                attempt.budget,
                self.deps.clock.now(),
                &[],
            )
            .await?;
            Ok(stream::once(std::future::ready(Ok(body))).boxed())
        })
    }
}
