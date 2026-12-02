use std::net::IpAddr;
use std::time::Duration;

use reqwest::Certificate;
use reqwest::redirect::Policy;
use url::{Host, Url};

use crate::auth::Auth;
use crate::error::ClientError;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_REDIRECTS: usize = 5;
const PEM_CERT_END: &str = "-----END CERTIFICATE-----";

/// Whether `url` names this machine by a literal: `127.0.0.0/8`, `::1` or the name `localhost`.
/// No DNS answer is consulted, because an answer can change between the check and the connect.
pub fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
        Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
        None => false,
    }
}

/// The one rule on which base URLs a client accepts: `https` anywhere, `http` only to loopback.
pub fn check_base_url(url: &Url) -> Result<(), ClientError> {
    let host = url
        .host_str()
        .ok_or_else(|| ClientError::InvalidBaseUrl("the url has no host".into()))?;
    match url.scheme() {
        "https" => Ok(()),
        "http" if is_loopback(url) => Ok(()),
        _ => Err(ClientError::InsecureTransport {
            host: host.to_owned(),
        }),
    }
}

pub struct ClientBuilder {
    base_url: Url,
    auth: Auth,
    ca_pems: Vec<Vec<u8>>,
    user_agent: String,
    timeout: Duration,
}

/// A gateway client. It is cheap to clone: the connection pool is shared.
#[derive(Debug, Clone)]
pub struct Client {
    pub(crate) http: reqwest::Client,
    pub(crate) base: Url,
    pub(crate) auth: Auth,
}

impl ClientBuilder {
    pub fn new(base_url: Url) -> ClientBuilder {
        ClientBuilder {
            base_url,
            auth: Auth::None,
            ca_pems: Vec::new(),
            user_agent: format!("litellm-client/{}", env!("CARGO_PKG_VERSION")),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    #[must_use]
    pub fn auth(mut self, auth: Auth) -> Self {
        self.auth = auth;
        self
    }

    /// Adds trust for the certificates in `pem`. The system roots stay trusted; a bundle can only
    /// widen trust by the CA the caller names, never switch verification off.
    #[must_use]
    pub fn ca_bundle_pem(mut self, pem: Vec<u8>) -> Self {
        self.ca_pems.push(pem);
        self
    }

    #[must_use]
    pub fn user_agent(mut self, user_agent: &str) -> Self {
        user_agent.clone_into(&mut self.user_agent);
        self
    }

    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn build(self) -> Result<Client, ClientError> {
        check_base_url(&self.base_url)?;
        let mut builder = reqwest::Client::builder()
            .user_agent(self.user_agent)
            .timeout(self.timeout)
            .redirect(same_origin_redirects());
        for pem in &self.ca_pems {
            for certificate in certificates(pem)? {
                builder = builder.add_root_certificate(certificate);
            }
        }
        let http = builder
            .build()
            .map_err(|e| ClientError::Transport(crate::request::describe(&e)))?;
        Ok(Client {
            http,
            base: self.base_url,
            auth: self.auth,
        })
    }
}

/// A redirect to another origin stops the chain, so the credential is never sent to a host the
/// caller did not name.
fn same_origin_redirects() -> Policy {
    Policy::custom(|attempt| {
        let same_origin = attempt
            .previous()
            .last()
            .is_some_and(|previous| previous.origin() == attempt.url().origin());
        if same_origin && attempt.previous().len() < MAX_REDIRECTS {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

fn certificates(pem: &[u8]) -> Result<Vec<Certificate>, ClientError> {
    let text = std::str::from_utf8(pem).map_err(|_| ClientError::InvalidCaBundle)?;
    let found: Vec<Certificate> = text
        .split_inclusive(PEM_CERT_END)
        .filter(|block| block.contains(PEM_CERT_END))
        .map(|block| Certificate::from_pem(block.trim().as_bytes()))
        .collect::<Result<_, _>>()
        .map_err(|_| ClientError::InvalidCaBundle)?;
    if found.is_empty() {
        return Err(ClientError::InvalidCaBundle);
    }
    Ok(found)
}
