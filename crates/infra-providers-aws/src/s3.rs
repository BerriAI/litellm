//! The S3 objects of a Bedrock deployment (design §7.4.2 E-P5T21-6). Bedrock batch inference
//! reads and writes `s3://` objects, so the gateway keeps its files in one bucket the deployment
//! names (`s3_bucket_name`), under the `litellm/` prefix it alone chooses. An object name is always
//! built here from a generated id and every name a caller or the upstream hands back is checked
//! against the same grammar before it reaches a URL, so a client-supplied `s3://` address never
//! leaves the gateway and a name outside the prefix is refused. Every S3 request is signed with
//! SigV4 service `s3` under the deployment's own AWS identity: a bearer key, no credentials, or a
//! credential of another kind is refused, and no host credentials are borrowed.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_cloud_auth::aws::encode_s3_key;
use litellm_ports::provider::{DeleteOutcome, DeploymentView, ResolvedCredentials, UpstreamError};
use url::Url;

use crate::transport::{Attempt, Host, Wire, encode_segment, region_of};
use crate::{BedrockAdapter, MAX_RESPONSE_BYTES, malformed, refused};

/// Deployment parameter: the bucket that holds the gateway's files for this deployment. It is read
/// only from the deployment's own parameters (configuration or the stored deployment), never from
/// the environment or a request.
pub const PARAM_S3_BUCKET: &str = "s3_bucket_name";
pub(crate) const PREFIX: &str = "litellm/";
const S3_SERVICE: &str = "s3";
const OBJECT_STREAM: &str = "application/octet-stream";
const ANY: &str = "*/*";
const MAX_NAME_BYTES: usize = 512;
const MAX_LIST_PAGES: usize = 100;
pub(crate) const MAX_OBJECT_BYTES: usize = MAX_RESPONSE_BYTES;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn misconfigured(what: &'static str) -> UpstreamError {
    tracing::error!(what, "bedrock_deployment_misconfigured");
    refused(UpstreamErrorClass::Server)
}

/// 3 to 63 lowercase letters, digits and `-`, beginning and ending with a letter or digit. A `.`
/// is refused because the virtual-hosted TLS name does not cover a bucket with one.
pub(crate) fn is_bucket(name: &str) -> bool {
    let edge = |b: Option<&u8>| b.is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    (3..=63).contains(&name.len())
        && edge(name.as_bytes().first())
        && edge(name.as_bytes().last())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// An object name under `litellm/` made of non-empty segments of letters, digits, `.`, `_`, `-`,
/// `:` and `+`, none of them `.` or `..`.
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
        .get(PARAM_S3_BUCKET)
        .map(String::as_str)
        .filter(|name| is_bucket(name))
        .ok_or_else(|| misconfigured("bedrock_s3_bucket_name"))
}

pub(crate) fn uri(bucket: &str, object: &str) -> String {
    format!("s3://{bucket}/{object}")
}

/// The URL of an object (or, with an empty `key`, of the bucket): the virtual-hosted address of
/// the region for an official Bedrock runtime endpoint, the path-style address on the base URL
/// for an endpoint the platform overrode.
pub fn object_url(
    d: &DeploymentView<'_>,
    key: &str,
    query: Option<&str>,
) -> Result<String, UpstreamError> {
    let bucket = bucket_of(d)?;
    let encoded = encode_s3_key(key);
    let official = d
        .base_url
        .host_str()
        .and_then(|name| Host::BedrockRuntime.region_of(name))
        .is_some();
    let mut text = if official {
        let region = region_of(d, "").ok_or_else(|| misconfigured("bedrock_region_unresolved"))?;
        let domain = if region.starts_with("cn-") {
            "amazonaws.com.cn"
        } else {
            "amazonaws.com"
        };
        format!("https://{bucket}.s3.{region}.{domain}/{encoded}")
    } else {
        format!(
            "{}/{bucket}/{encoded}",
            d.base_url.as_str().trim_end_matches('/')
        )
    };
    if let Some(query) = query {
        text.push('?');
        text.push_str(query);
    }
    Url::parse(&text)
        .map(|_| text)
        .map_err(|_| misconfigured("bedrock_s3_url"))
}

/// The credential every S3 and batch control-plane request needs: an AWS identity.
pub(crate) fn require_sigv4(credentials: &ResolvedCredentials) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::AwsSigV4(_) => Ok(()),
        _ => {
            tracing::error!("bedrock_s3_needs_an_aws_identity");
            Err(refused(UpstreamErrorClass::Auth))
        }
    }
}

/// The text between `<tag>` and `</tag>` of every occurrence, in order. The listing is flat
/// machine-generated XML, so no general parser is needed; a value with an entity or a nested tag
/// is refused by the caller.
fn tag_values<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
    let mut values = Vec::new();
    let mut rest = xml;
    while let Some((_, after)) = rest.split_once(open.as_str()) {
        let Some((value, tail)) = after.split_once(close.as_str()) else {
            break;
        };
        values.push(value);
        rest = tail;
    }
    values
}

struct Page {
    keys: Vec<String>,
    next: Option<String>,
}

fn plain(value: &str) -> bool {
    !value.contains(['<', '&', '>'])
}

fn page_of(body: &[u8]) -> Result<Page, UpstreamError> {
    let xml = std::str::from_utf8(body).map_err(|_| malformed())?;
    let keys: Vec<String> = tag_values(xml, "Key")
        .into_iter()
        .map(|key| {
            if plain(key) && is_object(key) {
                Ok(key.to_owned())
            } else {
                Err(malformed())
            }
        })
        .collect::<Result<_, _>>()?;
    let truncated = match tag_values(xml, "IsTruncated").as_slice() {
        [] => false,
        ["true"] => true,
        ["false"] => false,
        _ => return Err(malformed()),
    };
    let next = match tag_values(xml, "NextContinuationToken").as_slice() {
        [token] if plain(token) && !token.is_empty() => Some((*token).to_owned()),
        [] => None,
        _ => return Err(malformed()),
    };
    if truncated && next.is_none() {
        return Err(malformed());
    }
    Ok(Page {
        keys,
        next: next.filter(|_| truncated),
    })
}

impl BedrockAdapter {
    async fn s3_call(
        &self,
        attempt: &Attempt<'_>,
        method: Method,
        url: &str,
        body: Bytes,
        content_type: Option<&'static str>,
    ) -> Result<crate::transport::Outbound, UpstreamError> {
        require_sigv4(attempt.credentials)?;
        let wire = Wire {
            method,
            content_type,
            accept: ANY,
            target: None,
            extra_headers: Vec::new(),
        };
        self.outbound_wire(attempt, url, S3_SERVICE, "", body, wire)
            .await
    }

    pub(crate) async fn put_object(
        &self,
        attempt: &Attempt<'_>,
        key: &str,
        data: Bytes,
    ) -> Result<u64, UpstreamError> {
        if !is_object(key) {
            return Err(bad_request());
        }
        let size = u64::try_from(data.len()).unwrap_or(u64::MAX);
        let url = object_url(attempt.deployment, key, None)?;
        let out = self
            .s3_call(attempt, Method::PUT, &url, data, Some(OBJECT_STREAM))
            .await?;
        self.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
        Ok(size)
    }

    pub(crate) async fn get_object(
        &self,
        attempt: &Attempt<'_>,
        key: &str,
    ) -> Result<Bytes, UpstreamError> {
        if !is_object(key) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, key, None)?;
        let out = self
            .s3_call(attempt, Method::GET, &url, Bytes::new(), None)
            .await?;
        self.exchange(out, attempt, MAX_OBJECT_BYTES).await
    }

    /// The size of an object, `None` when it does not exist.
    pub(crate) async fn object_size(
        &self,
        attempt: &Attempt<'_>,
        key: &str,
    ) -> Result<Option<u64>, UpstreamError> {
        if !is_object(key) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, key, None)?;
        let out = self
            .s3_call(attempt, Method::HEAD, &url, Bytes::new(), None)
            .await?;
        match self
            .exchange_with_headers(out, attempt, MAX_RESPONSE_BYTES)
            .await
        {
            Ok((headers, _)) => headers
                .get(http::header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse().ok())
                .map(Some)
                .ok_or_else(malformed),
            Err(error) if error.status == Some(404) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(crate) async fn delete_object(
        &self,
        attempt: &Attempt<'_>,
        key: &str,
    ) -> Result<DeleteOutcome, UpstreamError> {
        if !is_object(key) {
            return Err(bad_request());
        }
        let url = object_url(attempt.deployment, key, None)?;
        let out = self
            .s3_call(attempt, Method::DELETE, &url, Bytes::new(), None)
            .await?;
        match self.exchange(out, attempt, MAX_RESPONSE_BYTES).await {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    /// Every object name under `prefix` (ListObjectsV2, at most 100 pages).
    pub(crate) async fn list_objects(
        &self,
        attempt: &Attempt<'_>,
        prefix: &str,
    ) -> Result<Vec<String>, UpstreamError> {
        if !is_object(prefix.strip_suffix('/').unwrap_or(prefix)) {
            return Err(bad_request());
        }
        let mut names = Vec::new();
        let mut token: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let mut query = format!("list-type=2&prefix={}", encode_segment(prefix));
            if let Some(token) = &token {
                query.push_str("&continuation-token=");
                query.push_str(&encode_segment(token));
            }
            let url = object_url(attempt.deployment, "", Some(&query))?;
            let out = self
                .s3_call(attempt, Method::GET, &url, Bytes::new(), None)
                .await?;
            let body = self.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
            let page = page_of(&body)?;
            names.extend(page.keys);
            match page.next {
                Some(next) => token = Some(next),
                None => return Ok(names),
            }
        }
        Err(malformed())
    }
}
