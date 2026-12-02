//! The S3 backend: path-style `PUT`, `GET` and `DELETE` of one object per entry, signed with
//! SigV4 through the credential chain of `infra-cloud-auth` (`AwsAuth`). Nothing unsigned is sent.

use std::sync::Arc;
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::{HeaderName, Method, Request};
use litellm_infra_cloud_auth::aws::{AwsAuth, encode_s3_key};
use litellm_ports::cache::CacheError;
use litellm_ports::clock::Clock;
use litellm_ports::egress::Egress;
use url::Url;

use crate::object::{
    Backend, ListPage, MetaNames, ObjectCache, ObjectLimits, credential_error, elements,
    first_element, listing_text, query_encode, sha256_hex,
};

const SERVICE: &str = "s3";
const CONTENT_SHA256: HeaderName = HeaderName::from_static("x-amz-content-sha256");
const STORED_AT_MS: HeaderName = HeaderName::from_static("x-amz-meta-stored-at-ms");
const TTL_S: HeaderName = HeaderName::from_static("x-amz-meta-ttl-s");

/// Where the bucket is: the service endpoint (an origin, no path), the region it is signed for and
/// the bucket. All three come from the bootstrap configuration.
#[derive(Clone)]
pub struct S3Config {
    pub endpoint: Url,
    pub region: String,
    pub bucket: String,
}

pub struct S3Backend {
    cfg: S3Config,
    auth: Arc<AwsAuth>,
    clock: Arc<dyn Clock>,
}

/// [`litellm_ports::cache::CacheStore`] on S3.
pub type S3CacheStore = ObjectCache<S3Backend>;

impl S3CacheStore {
    pub fn new(
        cfg: S3Config,
        auth: Arc<AwsAuth>,
        egress: Arc<dyn Egress>,
        clock: Arc<dyn Clock>,
        limits: ObjectLimits,
    ) -> S3CacheStore {
        ObjectCache::with_backend(
            S3Backend {
                cfg,
                auth,
                clock: Arc::clone(&clock),
            },
            egress,
            clock,
            limits,
        )
    }
}

impl S3Backend {
    fn base(&self) -> String {
        format!(
            "{}/{}",
            self.cfg.endpoint.origin().ascii_serialization(),
            self.cfg.bucket
        )
    }

    /// The request to `uri`, carrying its payload hash and signed; nothing unsigned is returned.
    async fn signed(
        &self,
        method: Method,
        uri: String,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> Result<Request<Bytes>, CacheError> {
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header(CONTENT_SHA256, sha256_hex(&body));
        for (name, value) in headers {
            builder = builder.header(name, value);
        }
        let mut request = builder
            .body(body)
            .map_err(|_| CacheError::Backend("the request is not valid".to_owned()))?;
        self.auth
            .sign(
                &mut request,
                SERVICE,
                &self.cfg.region,
                SystemTime::from(self.clock.now()),
            )
            .await
            .map_err(|error| credential_error(&error))?;
        Ok(request)
    }
}

impl Backend for S3Backend {
    fn meta(&self) -> MetaNames {
        MetaNames {
            stored_at_ms: STORED_AT_MS,
            ttl_s: TTL_S,
        }
    }

    fn list<'a>(
        &'a self,
        prefix: &'a str,
        marker: Option<&'a str>,
        page_size: usize,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        let mut query = format!(
            "list-type=2&max-keys={page_size}&prefix={}",
            query_encode(prefix)
        );
        if let Some(token) = marker {
            query.push_str(&format!("&continuation-token={}", query_encode(token)));
        }
        let uri = format!("{}?{query}", self.base());
        Box::pin(self.signed(Method::GET, uri, Vec::new(), Bytes::new()))
    }

    fn parse_page(&self, body: &[u8]) -> Result<ListPage, CacheError> {
        let text = listing_text(body)?;
        let truncated = first_element(text, "IsTruncated").as_deref() == Some("true");
        let next = first_element(text, "NextContinuationToken").filter(|_| truncated);
        if truncated && next.is_none() {
            return Err(CacheError::Corrupt);
        }
        Ok(ListPage {
            names: elements(text, "Key"),
            next,
        })
    }

    fn request<'a>(
        &'a self,
        method: Method,
        name: &'a str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        let uri = format!("{}/{}", self.base(), encode_s3_key(name));
        Box::pin(self.signed(method, uri, headers, body))
    }
}
