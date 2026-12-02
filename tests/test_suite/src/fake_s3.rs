//! A local object store that speaks the object REST of S3, Google Cloud Storage and Azure Blob
//! (`PUT`, `GET`, `DELETE` of `/<bucket>/<object>`), for the cache store tests. It keeps objects
//! and their `x-*` metadata headers, records every request, can require a SigV4 signature or a
//! bearer token, and can be told to answer a status. It checks the request construction and the
//! credential scheme only; it simulates no vendor behavior beyond the wire shape.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Request, StatusCode, Uri, header};
use axum::response::Response;
use bytes::Bytes;
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_ports::egress::{Egress, EgressProvider};
use url::Url;

use crate::SupportError;
use crate::http_fixture::StaticResolver;
use crate::sigv4::{self, SigV4Credentials, SignedRequest};

/// What the server demands of every request.
#[derive(Debug, Clone)]
pub enum Auth {
    None,
    SigV4(SigV4Credentials),
    /// `Authorization: Bearer <token>`.
    Bearer(String),
}

#[derive(Debug, Clone)]
pub struct Received {
    pub method: Method,
    /// The path with its query string.
    pub uri: String,
    pub headers: HeaderMap,
    pub body: Bytes,
}

struct Shared {
    auth: Auth,
    objects: Mutex<HashMap<String, (Bytes, HeaderMap)>>,
    received: Mutex<Vec<Received>>,
    status: Mutex<Option<u16>>,
}

pub struct FakeObjectStore {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

/// The S3 flavor of the fake.
pub type FakeS3 = FakeObjectStore;

impl FakeObjectStore {
    pub async fn start(auth: Auth) -> Result<Self, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            auth,
            objects: Mutex::new(HashMap::new()),
            received: Mutex::new(Vec::new()),
            status: Mutex::new(None),
        });
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake object store stopped: {err}");
            }
        });
        Ok(Self { addr, shared, task })
    }

    pub fn endpoint(&self) -> Url {
        Url::parse(&format!("http://{}/", self.addr)).unwrap_or_else(|_| unreachable_url())
    }

    /// Answers this status to every request until `answer_ok`.
    pub fn answer_status(&self, status: u16) {
        *self
            .shared
            .status
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(status);
    }

    pub fn answer_ok(&self) {
        *self
            .shared
            .status
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    pub fn received(&self) -> Vec<Received> {
        self.shared
            .received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The stored object paths (`/<bucket>/<object>`).
    pub fn paths(&self) -> Vec<String> {
        let mut paths: Vec<String> = self
            .shared
            .objects
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .cloned()
            .collect();
        paths.sort();
        paths
    }

    /// Plants an object as if an earlier run had stored it.
    pub fn plant(&self, path: &str, body: &[u8], headers: &[(&str, &str)]) {
        let mut map = HeaderMap::new();
        for (name, value) in headers {
            if let (Ok(name), Ok(value)) = (
                axum::http::HeaderName::from_bytes(name.as_bytes()),
                axum::http::HeaderValue::from_str(value),
            ) {
                map.insert(name, value);
            }
        }
        self.shared
            .objects
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_owned(), (Bytes::copy_from_slice(body), map));
    }
}

impl Drop for FakeObjectStore {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn unreachable_url() -> Url {
    Url::parse("http://127.0.0.1/").unwrap_or_else(|_| unreachable_url())
}

fn status(code: u16) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() =
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    response
}

fn authorized(auth: &Auth, received: &Received) -> bool {
    match auth {
        Auth::None => true,
        Auth::Bearer(token) => {
            received
                .headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                == Some(format!("Bearer {token}").as_str())
        }
        Auth::SigV4(credentials) => sigv4::verify(
            credentials,
            &SignedRequest {
                method: received.method.as_str(),
                uri: &received.uri,
                headers: &received.headers,
                body: &received.body,
            },
        )
        .is_ok(),
    }
}

async fn handle(State(shared): State<Arc<Shared>>, request: Request<Body>) -> Response {
    let (parts, body) = request.into_parts();
    let body = axum::body::to_bytes(body, 8 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let uri: &Uri = &parts.uri;
    let received = Received {
        method: parts.method.clone(),
        uri: uri
            .path_and_query()
            .map_or_else(|| uri.path().to_owned(), |pq| pq.as_str().to_owned()),
        headers: parts.headers.clone(),
        body,
    };
    shared
        .received
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(received.clone());
    if !authorized(&shared.auth, &received) {
        return status(403);
    }
    let forced = *shared.status.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(code) = forced {
        return status(code);
    }
    let path = uri.path().to_owned();
    let mut objects = shared
        .objects
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match parts.method {
        Method::PUT => {
            let meta: HeaderMap = received
                .headers
                .iter()
                .filter(|(name, _)| {
                    name.as_str().starts_with("x-")
                        && !name.as_str().starts_with("x-amz-content")
                        && !name.as_str().starts_with("x-amz-date")
                })
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect();
            objects.insert(path, (received.body, meta));
            status(200)
        }
        Method::GET if path.trim_matches('/').split('/').count() == 1 => {
            listing(&objects, &path, &received.uri)
        }
        Method::GET => match objects.get(&path) {
            Some((body, meta)) => {
                let mut response = Response::new(Body::from(body.clone()));
                *response.headers_mut() = meta.clone();
                response
            }
            None => status(404),
        },
        Method::DELETE => {
            objects.remove(&path);
            status(204)
        }
        _ => status(405),
    }
}

/// An egress to `endpoint` as the production factory builds it for a gateway-wide destination,
/// with loopback allowed.
pub fn egress_to(endpoint: &Url) -> Result<Arc<dyn Egress>, SupportError> {
    let clients =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(StaticResolver::default()))?;
    let factory =
        EgressFactory::new(
            Arc::new(clients),
            EgressConfig {
                allow_private: vec!["127.0.0.0/8".parse().map_err(|_| {
                    SupportError::Fixture("loopback range does not parse".to_owned())
                })?],
                request_timeout: Duration::from_secs(10),
            },
        );
    factory
        .egress_for(&IntegrationScope::Global, endpoint, None)
        .map_err(|error| SupportError::Fixture(format!("egress refused: {error}")))
}

/// The query of `uri` as decoded name and value pairs.
fn query_pairs(uri: &str) -> HashMap<String, String> {
    let Some((_, query)) = uri.split_once('?') else {
        return HashMap::new();
    };
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(name, value)| (name.to_owned(), percent_decode(value)))
        .collect()
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        let decoded = (byte == b'%')
            .then(|| bytes.get(index + 1..index + 3))
            .flatten()
            .and_then(|pair| std::str::from_utf8(pair).ok())
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match decoded {
            Some(value) => {
                out.push(value);
                index += 3;
            }
            None => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The listing of the bucket at `path`: S3 (`list-type=2`), Azure (`comp=list`) or the GCS XML
/// API, by the query it carries. A page ends after `max` names and its token is the last name
/// listed; the next request resumes after the name it is given.
fn listing(objects: &HashMap<String, (Bytes, HeaderMap)>, path: &str, uri: &str) -> Response {
    let query = query_pairs(uri);
    let bucket = format!("{}/", path.trim_end_matches('/'));
    let prefix = query.get("prefix").cloned().unwrap_or_default();
    let max: usize = ["max-keys", "maxresults"]
        .iter()
        .find_map(|name| query.get(*name)?.parse().ok())
        .unwrap_or(1000);
    let after = ["continuation-token", "marker"]
        .iter()
        .find_map(|name| query.get(*name).cloned());
    let mut names: Vec<String> = objects
        .keys()
        .filter_map(|key| key.strip_prefix(&bucket))
        .filter(|name| name.starts_with(&prefix))
        .filter(|name| after.as_deref().is_none_or(|after| *name > after))
        .map(str::to_owned)
        .collect();
    names.sort();
    let truncated = names.len() > max;
    names.truncate(max);
    let next = names.last().cloned().filter(|_| truncated);
    let body = if query.contains_key("comp") {
        let blobs: String = names
            .iter()
            .map(|name| format!("<Blob><Name>{name}</Name></Blob>"))
            .collect();
        format!(
            "<EnumerationResults><Blobs>{blobs}</Blobs><NextMarker>{}</NextMarker></EnumerationResults>",
            next.unwrap_or_default()
        )
    } else {
        let contents: String = names
            .iter()
            .map(|name| format!("<Contents><Key>{name}</Key></Contents>"))
            .collect();
        let token = if query.contains_key("list-type") {
            "NextContinuationToken"
        } else {
            "NextMarker"
        };
        let next = next
            .map(|next| format!("<{token}>{next}</{token}>"))
            .unwrap_or_default();
        format!(
            "<ListBucketResult><IsTruncated>{truncated}</IsTruncated>{next}{contents}</ListBucketResult>"
        )
    };
    Response::new(Body::from(body))
}
