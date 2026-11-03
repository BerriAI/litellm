//! Have I Been Pwned range lookup (k-anonymity): only the first five hex digits of the password's
//! SHA-1 leave the process; the suffix is matched locally.

use bytes::Bytes;
use litellm_infra_http::{HttpClients, PoolKey, TlsProfile, UrlPolicy};
use litellm_ports::identity::{BreachedPasswords, IdpError};
use litellm_util::secret::SecretValue;
use sha1::{Digest, Sha1};
use url::Url;

const RANGE_URL: &str = "https://api.pwnedpasswords.com/range/";
const PREFIX_LEN: usize = 5;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// [`BreachedPasswords`] over the public range API, through the shared outbound client.
#[derive(Clone)]
pub struct HibpClient {
    http: HttpClients,
    range_url: String,
    policy: UrlPolicy,
}

impl HibpClient {
    pub fn new(http: &HttpClients) -> HibpClient {
        HibpClient::with_endpoint(http, RANGE_URL, UrlPolicy::public_only())
    }

    /// A client for a range endpoint at `range_url` (the five-digit prefix is appended to it),
    /// reaching only what `policy` allows.
    pub fn with_endpoint(
        http: &HttpClients,
        range_url: impl Into<String>,
        policy: UrlPolicy,
    ) -> HibpClient {
        HibpClient {
            http: http.clone(),
            range_url: range_url.into(),
            policy,
        }
    }

    async fn range(&self, prefix: &str) -> Result<Bytes, IdpError> {
        let url = format!("{}{prefix}", self.range_url);
        let origin = Url::parse(&url)
            .ok()
            .and_then(|parsed| PoolKey::origin_of(&parsed))
            .ok_or(IdpError::Unavailable)?;
        let client = self
            .http
            .client(
                PoolKey {
                    purpose: "hibp".to_owned(),
                    origin,
                    tls: TlsProfile::Default,
                    credential: None,
                },
                self.policy.clone(),
            )
            .map_err(|_| IdpError::Unavailable)?;
        let request = http::Request::builder()
            .method(http::Method::GET)
            .uri(url)
            .header("add-padding", "true")
            .body(Bytes::new())
            .map_err(|_| IdpError::Unavailable)?;
        let response = client
            .send(request)
            .await
            .map_err(|_| IdpError::Unavailable)?;
        if !response.status.is_success() {
            return Err(IdpError::Unavailable);
        }
        response
            .bytes_limited(MAX_BODY_BYTES)
            .await
            .map_err(|_| IdpError::Unavailable)
    }
}

/// Upper-case hex SHA-1 of `pw`, split into the five-digit prefix and the rest.
fn sha1_split(pw: &SecretValue) -> (String, String) {
    let digest = hex::encode_upper(Sha1::digest(pw.expose().as_bytes()));
    let (prefix, suffix) = digest.split_at(PREFIX_LEN);
    (prefix.to_owned(), suffix.to_owned())
}

/// Whether the range response lists `suffix` with a positive count; padding rows count 0.
fn lists(body: &[u8], suffix: &str) -> bool {
    String::from_utf8_lossy(body).lines().any(|line| {
        line.trim().split_once(':').is_some_and(|(found, count)| {
            found.eq_ignore_ascii_case(suffix) && count.trim().parse::<u64>().is_ok_and(|n| n > 0)
        })
    })
}

impl BreachedPasswords for HibpClient {
    async fn is_breached(&self, pw: &SecretValue) -> Result<bool, IdpError> {
        let (prefix, suffix) = sha1_split(pw);
        let body = self.range(&prefix).await?;
        Ok(lists(&body, &suffix))
    }
}
