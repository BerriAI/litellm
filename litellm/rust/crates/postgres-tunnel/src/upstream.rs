//! The connection from the tunnel to the database.

use std::{io, sync::Arc, time::Duration};

use litellm_secret_value::SecretValue;
use rustls::{
    ClientConfig, RootCertStore,
    crypto::aws_lc_rs,
    pki_types::{CertificateDer, ServerName, pem::PemObject},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};
use tokio_rustls::TlsConnector;

use crate::Error;

const CONNECT_WAIT: Duration = Duration::from_secs(10);
const TLS_REQUEST: [u8; 8] = [0, 0, 0, 8, 4, 210, 22, 47];

#[derive(Clone, Debug)]
pub struct Target {
    pub host: String,
    pub port: u16,
    pub database: String,
    pub encryption: Encryption,
}

#[derive(Clone, Debug)]
pub enum Encryption {
    /// The database's certificate has to be valid for its host, and signed by this authority or, without one, by one
    /// this machine trusts.
    Verified { authority_pem: Option<String> },
    /// For a database on a trusted network. The password itself is still never sent.
    Off,
}

#[derive(Clone, Debug)]
pub struct Login {
    pub username: String,
    pub password: SecretValue,
}

pub trait Stream: AsyncRead + AsyncWrite + Send + Unpin {}
impl<S: AsyncRead + AsyncWrite + Send + Unpin> Stream for S {}

impl Target {
    pub async fn connect(&self) -> Result<Box<dyn Stream>, Error> {
        timeout(CONNECT_WAIT, self.connect_unbounded())
            .await
            .map_err(|_| Error::TimedOut)?
    }

    async fn connect_unbounded(&self) -> Result<Box<dyn Stream>, Error> {
        let mut plain = TcpStream::connect((self.host.as_str(), self.port))
            .await
            .map_err(Error::Unreachable)?;
        plain.set_nodelay(true).map_err(Error::Unreachable)?;
        let Encryption::Verified { authority_pem } = &self.encryption else {
            return Ok(Box::new(plain));
        };
        let config = tls_config(authority_pem.as_deref()).map_err(Error::TlsSettings)?;
        let name = ServerName::try_from(self.host.clone())
            .map_err(|error| Error::Unreachable(io::Error::other(error)))?;
        plain
            .write_all(&TLS_REQUEST)
            .await
            .map_err(Error::Unreachable)?;
        if plain.read_u8().await.map_err(Error::Unreachable)? != b'S' {
            return Err(Error::NoTls);
        }
        let encrypted = TlsConnector::from(Arc::new(config))
            .connect(name, plain)
            .await
            .map_err(Error::Unreachable)?;
        Ok(Box::new(encrypted))
    }
}

fn tls_config(authority_pem: Option<&str>) -> Result<ClientConfig, rustls::Error> {
    let mut roots = RootCertStore::empty();
    match authority_pem {
        Some(pem) => {
            for certificate in CertificateDer::pem_slice_iter(pem.as_bytes()) {
                let certificate =
                    certificate.map_err(|error| rustls::Error::General(error.to_string()))?;
                roots.add(certificate)?;
            }
        }
        None => {
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        }
    }
    if roots.is_empty() {
        return Err(rustls::Error::General(
            "no certificate authority".to_owned(),
        ));
    }
    let provider = Arc::new(aws_lc_rs::default_provider());
    Ok(ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth())
}
