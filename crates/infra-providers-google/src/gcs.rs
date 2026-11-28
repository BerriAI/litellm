//! The Cloud Storage objects of a Vertex AI deployment (design §7.4.2 E-P5T22-5). Vertex batch
//! and tuning jobs read and write `gs://` objects, so the gateway keeps its files in one bucket the
//! deployment names (`gcs_bucket`), under the `litellm/` prefix it alone chooses. An object name
//! is always built here from a generated id and every name a caller or the upstream hands back is
//! checked against the same grammar before it reaches a URL, so a client-supplied `gs://` address
//! never leaves the gateway and a name outside the prefix is refused. The JSON API goes to
//! `storage.googleapis.com` for a Google Vertex AI endpoint and to the deployment's own base URL
//! for an endpoint the platform overrode, and the access token goes nowhere else.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{DeleteOutcome, DeploymentView, UpstreamError};
use serde::Deserialize;
use url::Url;

use crate::vertex::{VertexAdapter, is_google_endpoint};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, misconfigured, refused};

/// Deployment parameter: the bucket that holds the gateway's files for this deployment.
pub const PARAM_BUCKET: &str = "gcs_bucket";
pub(crate) const PREFIX: &str = "litellm/";
const STORAGE_HOST: &str = "https://storage.googleapis.com";
const OBJECT_STREAM: &str = "application/octet-stream";
const MAX_NAME_BYTES: usize = 512;
const LIST_PAGE: &str = "1000";
const MAX_LIST_PAGES: usize = 100;
pub(crate) const MAX_OBJECT_BYTES: usize = MAX_RESPONSE_BYTES;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn is_bucket(name: &str) -> bool {
    let edge = |b: Option<&u8>| b.is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    (3..=63).contains(&name.len())
        && edge(name.as_bytes().first())
        && edge(name.as_bytes().last())
        && name.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.')
        })
}

/// An object name under `litellm/` made of non-empty segments of letters, digits, `.`, `_`, `-`,
/// `:` and `+` (the output directory Vertex AI creates is named after a timestamp), none of them
/// `.` or `..`.
pub(crate) fn is_object(name: &str) -> bool {
    name.len() <= MAX_NAME_BYTES
        && name.starts_with(PREFIX)
        && name.split('/').all(|segment| {
            !segment.is_empty()
                && segment != "."
                && segment != ".."
                && segment.bytes().all(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'+')
                })
        })
}

pub(crate) fn bucket_of<'a>(d: &'a DeploymentView<'_>) -> Result<&'a str, UpstreamError> {
    d.provider_params
        .get(PARAM_BUCKET)
        .map(String::as_str)
        .filter(|name| is_bucket(name))
        .ok_or_else(|| misconfigured("vertex_gcs_bucket"))
}

pub(crate) fn uri(bucket: &str, object: &str) -> String {
    format!("gs://{bucket}/{object}")
}

fn storage_base(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    if is_google_endpoint(d.base_url) {
        Url::parse(STORAGE_HOST).map_err(|_| misconfigured("vertex_storage_host"))
    } else {
        Ok(d.base_url.clone())
    }
}

fn endpoint(d: &DeploymentView<'_>, path: &str) -> Result<Url, UpstreamError> {
    Ok(crate::endpoint(&storage_base(d)?, path, None))
}

fn object_path(bucket: &str, object: &str) -> String {
    let encoded: String = object
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(b).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect();
    format!("/storage/v1/b/{bucket}/o/{encoded}")
}

pub fn object_url(d: &DeploymentView<'_>, object: &str, media: bool) -> Result<Url, UpstreamError> {
    let mut url = endpoint(d, &object_path(bucket_of(d)?, object))?;
    url.set_query(media.then_some("alt=media"));
    Ok(url)
}

fn upload_url(d: &DeploymentView<'_>, object: &str) -> Result<Url, UpstreamError> {
    let mut url = endpoint(d, &format!("/upload/storage/v1/b/{}/o", bucket_of(d)?))?;
    url.query_pairs_mut()
        .append_pair("uploadType", "media")
        .append_pair("name", object);
    Ok(url)
}

fn list_url(
    d: &DeploymentView<'_>,
    prefix: &str,
    page_token: Option<&str>,
) -> Result<Url, UpstreamError> {
    let mut url = endpoint(d, &format!("/storage/v1/b/{}/o", bucket_of(d)?))?;
    {
        let mut query = url.query_pairs_mut();
        query
            .append_pair("prefix", prefix)
            .append_pair("maxResults", LIST_PAGE);
        if let Some(token) = page_token {
            query.append_pair("pageToken", token);
        }
    }
    Ok(url)
}

#[derive(Deserialize)]
struct Stored {
    size: Option<String>,
}

#[derive(Deserialize)]
struct Listing {
    #[serde(default)]
    items: Vec<Listed>,
    #[serde(rename = "nextPageToken")]
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct Listed {
    name: String,
}

impl VertexAdapter {
    pub(crate) async fn put_object(
        &self,
        attempt: &Attempt<'_>,
        object: &str,
        data: Bytes,
    ) -> Result<u64, UpstreamError> {
        if !is_object(object) {
            return Err(bad_request());
        }
        let url = upload_url(attempt.deployment, object)?;
        let out =
            self.sender
                .request(attempt, Method::POST, &url, data, Some(OBJECT_STREAM), JSON)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let stored: Stored = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        stored
            .size
            .and_then(|size| size.parse().ok())
            .ok_or_else(malformed)
    }

    pub(crate) async fn get_object(
        &self,
        attempt: &Attempt<'_>,
        object: &str,
    ) -> Result<Bytes, UpstreamError> {
        if !is_object(object) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, object, true)?;
        let out = self.sender.request(
            attempt,
            Method::GET,
            &url,
            Bytes::new(),
            None,
            OBJECT_STREAM,
        )?;
        self.sender.exchange(out, attempt, MAX_OBJECT_BYTES).await
    }

    /// The size of an object; `None` when the bucket has no such object.
    pub(crate) async fn object_size(
        &self,
        attempt: &Attempt<'_>,
        object: &str,
    ) -> Result<Option<u64>, UpstreamError> {
        if !is_object(object) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, object, false)?;
        let out = self
            .sender
            .request(attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        match self.sender.exchange(out, attempt, MAX_RESPONSE_BYTES).await {
            Ok(bytes) => {
                let stored: Stored = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
                Ok(Some(
                    stored
                        .size
                        .and_then(|size| size.parse().ok())
                        .ok_or_else(malformed)?,
                ))
            }
            Err(error) if error.status == Some(404) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(crate) async fn delete_object(
        &self,
        attempt: &Attempt<'_>,
        object: &str,
    ) -> Result<DeleteOutcome, UpstreamError> {
        if !is_object(object) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, object, false)?;
        let out = self
            .sender
            .request(attempt, Method::DELETE, &url, Bytes::new(), None, JSON)?;
        match self.sender.exchange(out, attempt, MAX_RESPONSE_BYTES).await {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    /// The names of the objects under `prefix`, in the order the bucket lists them.
    pub(crate) async fn list_objects(
        &self,
        attempt: &Attempt<'_>,
        prefix: &str,
    ) -> Result<Vec<String>, UpstreamError> {
        if !prefix.starts_with(PREFIX)
            || !prefix.ends_with('/')
            || !is_object(prefix.trim_end_matches('/'))
        {
            return Err(bad_request());
        }
        let mut names = Vec::new();
        let mut token: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let url = list_url(attempt.deployment, prefix, token.as_deref())?;
            let out = self
                .sender
                .request(attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
            let bytes = self
                .sender
                .exchange(out, attempt, MAX_RESPONSE_BYTES)
                .await?;
            let page: Listing = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
            for item in page.items {
                if !is_object(&item.name) || !item.name.starts_with(prefix) {
                    return Err(malformed());
                }
                names.push(item.name);
            }
            match page.next_page_token {
                Some(next) if !next.is_empty() => token = Some(next),
                _ => return Ok(names),
            }
        }
        Err(malformed())
    }
}

/// The non-empty lines of a JSONL object, without their line endings.
pub(crate) fn lines(raw: &[u8]) -> impl Iterator<Item = &[u8]> {
    raw.split(|b| *b == b'\n')
        .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
        .filter(|line| !line.is_empty())
}
