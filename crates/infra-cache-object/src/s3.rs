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

use crate::object::{Backend, MetaNames, ObjectCache, credential_error, sha256_hex};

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
        max_object_bytes: usize,
    ) -> S3CacheStore {
        ObjectCache::with_backend(
            S3Backend {
                cfg,
                auth,
                clock: Arc::clone(&clock),
            },
            egress,
            clock,
            max_object_bytes,
        )
    }
}

impl Backend for S3Backend {
    fn meta(&self) -> MetaNames {
        MetaNames {
            stored_at_ms: STORED_AT_MS,
            ttl_s: TTL_S,
        }
    }

    fn request<'a>(
        &'a self,
        method: Method,
        name: &'a str,
        headers: Vec<(HeaderName, String)>,
        body: Bytes,
    ) -> BoxFuture<'a, Result<Request<Bytes>, CacheError>> {
        Box::pin(async move {
            let uri = format!(
                "{}/{}/{}",
                self.cfg.endpoint.origin().ascii_serialization(),
                self.cfg.bucket,
                encode_s3_key(name)
            );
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
        })
    }
}
