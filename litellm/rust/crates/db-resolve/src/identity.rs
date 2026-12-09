//! Prisma's client certificate: `sslidentity` names a PKCS#12 file that `sslpassword` opens, handed to the
//! pool as PEM.

use std::{iter, sync::Arc};

use litellm_db::ClientIdentity;
use litellm_secret_value::SecretValue;
use p12_keystore::Pkcs12Archive;
use pem::{EncodeConfig, LineEnding, Pem};
use rustls::{
    crypto::aws_lc_rs::sign::any_supported_type,
    pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer},
    sign::{CertifiedKey, SigningKey},
};

use crate::{
    Error,
    error::IdentityProblem,
    location::Location,
    query::{Key, SslModeText},
};

/// The client identity a url names, read whenever its `sslmode` is not `disable`, so a server that refuses
/// TLS still fails on a file that cannot be read.
pub(crate) async fn read(location: &Location) -> Result<Option<ClientIdentity>, Error> {
    let query = &location.query;
    let Some(path) = query.get(Key::Sslidentity) else {
        return Ok(None);
    };
    if query.get(Key::Sslmode).and_then(|mode| mode.parse().ok()) == Some(SslModeText::Disable) {
        return Ok(None);
    }
    let refused = |problem| Error::ClientIdentity {
        setting: format!("{} ?{}", location.source, Key::Sslidentity),
        problem,
    };
    let bundle = tokio::fs::read(path)
        .await
        .map_err(|error| refused(IdentityProblem::Read(error)))?;
    let archive =
        Pkcs12Archive::from_pkcs12(&bundle, query.get(Key::Sslpassword).unwrap_or_default())
            .map_err(|error| refused(IdentityProblem::Pkcs12(error)))?;
    identity(archive)
        .map(Some)
        .ok_or_else(|| refused(IdentityProblem::Incomplete))
}

/// OpenSSL's pick: the first key, the first certificate that key signs for, then every other certificate in
/// file order as the chain.
fn identity(archive: Pkcs12Archive) -> Option<ClientIdentity> {
    let key = archive.keys.into_iter().next()?.key;
    let signer = any_supported_type(&PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        key.as_der(),
    )))
    .ok()?;
    let certs: Vec<CertificateDer<'static>> = archive
        .certs
        .into_iter()
        .map(|bag| CertificateDer::from(bag.cert.as_der().to_vec()))
        .collect();
    let position = certs.iter().position(|cert| certifies(cert, &signer))?;
    let (before, rest) = certs.split_at(position);
    let (leaf, after) = rest.split_first()?;
    Some(ClientIdentity {
        cert_pem: iter::once(leaf)
            .chain(before)
            .chain(after)
            .map(|cert| pem("CERTIFICATE", cert))
            .collect(),
        key_pem: SecretValue::new(pem("PRIVATE KEY", key.as_der())),
    })
}

fn certifies(cert: &CertificateDer<'static>, signer: &Arc<dyn SigningKey>) -> bool {
    CertifiedKey::new(vec![cert.clone()], Arc::clone(signer))
        .keys_match()
        .is_ok()
}

fn pem(tag: &str, der: &[u8]) -> String {
    pem::encode_config(
        &Pem::new(tag, der),
        EncodeConfig::new().set_line_ending(LineEnding::LF),
    )
}
