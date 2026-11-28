//! mTLS for the runner (design §8.10.13, OD-11): a private CA signs the gateway workload
//! certificates, and the certificate's SAN must be on the configured list. Both conditions hold
//! before a request is even read.

use std::sync::Arc;

use der::Decode;
use rustls::RootCertStore;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use x509_cert::Certificate;
use x509_cert::ext::pkix::SubjectAltName;
use x509_cert::ext::pkix::name::GeneralName;

use crate::config::TlsConfig;

const SAN_OID: der::asn1::ObjectIdentifier = der::asn1::ObjectIdentifier::new_unwrap("2.5.29.17");

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TlsError {
    #[error("cannot read `{0}`")]
    Read(String),
    #[error("`{0}` holds no usable PEM item")]
    Pem(String),
    #[error("the TLS configuration was refused: {0}")]
    Config(String),
}

fn read(path: &std::path::Path) -> Result<Vec<u8>, TlsError> {
    std::fs::read(path).map_err(|_| TlsError::Read(path.display().to_string()))
}

fn certs(path: &std::path::Path) -> Result<Vec<CertificateDer<'static>>, TlsError> {
    let bytes = read(path)?;
    let found: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&bytes)
        .collect::<Result<_, _>>()
        .map_err(|_| TlsError::Pem(path.display().to_string()))?;
    if found.is_empty() {
        return Err(TlsError::Pem(path.display().to_string()));
    }
    Ok(found)
}

pub fn server_config(cfg: &TlsConfig) -> Result<Arc<rustls::ServerConfig>, TlsError> {
    let chain = certs(&cfg.server_cert_path)?;
    let key_bytes = read(&cfg.server_key_path)?;
    let key = PrivateKeyDer::from_pem_slice(&key_bytes)
        .map_err(|_| TlsError::Pem(cfg.server_key_path.display().to_string()))?;
    let mut roots = RootCertStore::empty();
    for ca in certs(&cfg.client_ca_path)? {
        roots.add(ca).map_err(|e| TlsError::Config(e.to_string()))?;
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
        .build()
        .map_err(|e| TlsError::Config(e.to_string()))?;
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| TlsError::Config(e.to_string()))?
        .with_client_cert_verifier(verifier)
        .with_single_cert(chain, key)
        .map_err(|e| TlsError::Config(e.to_string()))?;
    Ok(Arc::new(config))
}

/// The DNS, URI and e-mail SAN entries of a certificate, as text.
pub fn certificate_sans(cert_der: &[u8]) -> Vec<String> {
    let Ok(cert) = Certificate::from_der(cert_der) else {
        return Vec::new();
    };
    let extensions = cert.tbs_certificate.extensions.unwrap_or_default();
    extensions
        .iter()
        .filter(|ext| ext.extn_id == SAN_OID)
        .filter_map(|ext| SubjectAltName::from_der(ext.extn_value.as_bytes()).ok())
        .flat_map(|names| names.0)
        .filter_map(|name| match name {
            GeneralName::DnsName(dns) => Some(dns.as_str().to_owned()),
            GeneralName::UniformResourceIdentifier(uri) => Some(uri.as_str().to_owned()),
            GeneralName::Rfc822Name(mail) => Some(mail.as_str().to_owned()),
            _ => None,
        })
        .collect()
}

/// True when the leaf certificate carries one of `allowed` verbatim (exact match, no wildcards).
pub fn peer_allowed(peer_chain: Option<&[CertificateDer<'_>]>, allowed: &[String]) -> bool {
    peer_chain
        .and_then(<[CertificateDer<'_>]>::first)
        .is_some_and(|leaf| {
            certificate_sans(leaf.as_ref())
                .iter()
                .any(|san| allowed.contains(san))
        })
}
