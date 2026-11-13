//! OCI API key request signing (HTTP Signature, `rsa-sha256`, version 1): `(request-target)`,
//! `date` and `host` are signed for every request, and `x-content-sha256`, `content-length` and
//! `content-type` too for a request with a body (POST, PUT, PATCH).

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::header::{CONTENT_LENGTH, CONTENT_TYPE, DATE, HOST};
use http::{HeaderName, HeaderValue, Method};
use litellm_ports::provider::{OciSigner, SigningError};
use litellm_util::secret::SecretValue;
use rsa::RsaPrivateKey;
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs1v15::SigningKey;
use rsa::pkcs8::DecodePrivateKey;
use rsa::rand_core::OsRng;
use rsa::signature::{RandomizedSigner, SignatureEncoding};
use sha2::{Digest, Sha256};

use crate::CloudAuthError;

const X_CONTENT_SHA256: HeaderName = HeaderName::from_static("x-content-sha256");
const DEFAULT_CONTENT_TYPE: &str = "application/json";
const HTTP_DATE: &str = "%a, %d %b %Y %H:%M:%S GMT";

pub struct OciAuth {
    key_id: String,
    key: SigningKey<Sha256>,
}

impl std::fmt::Debug for OciAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OciAuth")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

impl OciAuth {
    /// `private_key` is an unencrypted PKCS#8 or PKCS#1 RSA key in PEM. A key that does not
    /// parse is refused without echoing any of it.
    pub fn new(
        tenancy: &str,
        user: &str,
        fingerprint: &str,
        private_key: &SecretValue,
    ) -> Result<OciAuth, CloudAuthError> {
        let pem = private_key.expose();
        let key = RsaPrivateKey::from_pkcs8_pem(pem)
            .or_else(|_| RsaPrivateKey::from_pkcs1_pem(pem))
            .map_err(|_| {
                CloudAuthError::Credentials("the oci private key is not an RSA PEM key".to_owned())
            })?;
        if tenancy.is_empty() || user.is_empty() || fingerprint.is_empty() {
            return Err(CloudAuthError::Credentials(
                "the oci tenancy, user and fingerprint are required".to_owned(),
            ));
        }
        Ok(OciAuth {
            key_id: format!("{tenancy}/{user}/{fingerprint}"),
            key: SigningKey::new(key),
        })
    }
}

fn failed(message: &str) -> SigningError {
    SigningError(message.to_owned())
}

fn value(text: &str) -> Result<HeaderValue, SigningError> {
    HeaderValue::from_str(text).map_err(|_| failed("a header value cannot be signed"))
}

fn host_of(request: &http::Request<Bytes>) -> Result<String, SigningError> {
    let uri = request.uri();
    let host = uri
        .host()
        .ok_or_else(|| failed("the request has no host"))?;
    let default_port = match uri.scheme_str() {
        Some("https") => Some(443),
        Some("http") => Some(80),
        _ => None,
    };
    Ok(match uri.port_u16() {
        Some(port) if Some(port) != default_port => format!("{host}:{port}"),
        _ => host.to_owned(),
    })
}

fn ensure(
    request: &mut http::Request<Bytes>,
    name: HeaderName,
    make: impl FnOnce() -> Result<String, SigningError>,
) -> Result<String, SigningError> {
    if let Some(existing) = request.headers().get(&name) {
        return existing
            .to_str()
            .map(str::to_owned)
            .map_err(|_| failed("a header value cannot be signed"));
    }
    let text = make()?;
    request.headers_mut().insert(name, value(&text)?);
    Ok(text)
}

impl OciSigner for OciAuth {
    fn sign(&self, request: &mut http::Request<Bytes>) -> Result<(), SigningError> {
        let derived_host = host_of(request);
        let host = ensure(request, HOST, || derived_host)?;
        let date = ensure(request, DATE, || {
            Ok(jiff::Timestamp::now().strftime(HTTP_DATE).to_string())
        })?;
        let target = format!(
            "{} {}",
            request.method().as_str().to_ascii_lowercase(),
            request
                .uri()
                .path_and_query()
                .map_or("/", http::uri::PathAndQuery::as_str)
        );
        let mut names = vec!["(request-target)", "date", "host"];
        let mut lines = vec![
            format!("(request-target): {target}"),
            format!("date: {date}"),
            format!("host: {host}"),
        ];
        if matches!(
            *request.method(),
            Method::POST | Method::PUT | Method::PATCH
        ) {
            let digest = STANDARD.encode(Sha256::digest(request.body()));
            let length = request.body().len().to_string();
            let sha = ensure(request, X_CONTENT_SHA256, || Ok(digest))?;
            let len = ensure(request, CONTENT_LENGTH, || Ok(length))?;
            let kind = ensure(
                request,
                CONTENT_TYPE,
                || Ok(DEFAULT_CONTENT_TYPE.to_owned()),
            )?;
            names.extend(["x-content-sha256", "content-length", "content-type"]);
            lines.extend([
                format!("x-content-sha256: {sha}"),
                format!("content-length: {len}"),
                format!("content-type: {kind}"),
            ]);
        }
        let signature = self
            .key
            .sign_with_rng(&mut OsRng, lines.join("\n").as_bytes());
        let mut authorization = value(&format!(
            "Signature version=\"1\",keyId=\"{}\",algorithm=\"rsa-sha256\",headers=\"{}\",signature=\"{}\"",
            self.key_id,
            names.join(" "),
            STANDARD.encode(signature.to_bytes())
        ))?;
        authorization.set_sensitive(true);
        request
            .headers_mut()
            .insert(http::header::AUTHORIZATION, authorization);
        Ok(())
    }
}
