//! How a url's query asks for TLS, in either the libpq or the quaint dialect.

use crate::{
    source::{Key, Query, SslModeText},
    tls::{CaFile, Requested, Roots, SslAccept, Tls, Verify},
};

/// The `sslrootcert` that tells libpq to trust the system's roots.
pub(crate) const SYSTEM_ROOTS: &str = "system";

impl Requested {
    pub(crate) fn read(query: &Query) -> Self {
        let libpq_identity = query.libpq_identity();
        let quaint_cert = query.get(Key::Sslcert).filter(|_| !libpq_identity);
        let libpq_root = query.get(Key::Sslrootcert);
        let system = quaint_cert.is_none() && libpq_root == Some(SYSTEM_ROOTS);
        let mode = match query.ssl_mode() {
            SslModeText::Disable => SslModeText::Disable,
            _ if system => SslModeText::VerifyFull,
            mode => mode,
        };
        let libpq_verifies =
            matches!(mode, SslModeText::VerifyCa | SslModeText::VerifyFull) || libpq_root.is_some();
        let strict = (libpq_identity && libpq_verifies)
            || query.last(Key::Sslaccept).map_or(libpq_verifies, |accept| {
                accept.parse() != Ok(SslAccept::AcceptInvalidCerts)
            });
        let verify = strict.then(|| {
            match quaint_cert
                .or(libpq_root.filter(|_| !system))
                .map(|path| CaFile(path.into()))
            {
                Some(file) if mode == SslModeText::VerifyCa => Verify::Chain(file),
                Some(file) => Verify::ChainAndHost(Roots::File(file)),
                None => Verify::ChainAndHost(Roots::System),
            }
        });
        match (mode, verify) {
            (SslModeText::Disable, _) => Self::Tls(Tls::Off),
            (SslModeText::Prefer, Some(verify)) => Self::QuaintVerifyIfOffered(verify),
            (SslModeText::Prefer | SslModeText::Unknown, None) => Self::Tls(Tls::IfOffered),
            (_, verify) => Self::Tls(Tls::Required(verify)),
        }
    }
}
