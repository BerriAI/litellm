//! How a url's query asks for TLS, in either the libpq or the quaint dialect.

use crate::{
    source::{Key, Query, SslModeText},
    tls::{CaFile, Check, Requested, Roots, SslAccept, Tls, Verify},
};

impl Requested {
    pub(crate) fn read(query: &Query) -> Self {
        let mode = query.ssl_mode();
        let libpq_check = match mode {
            SslModeText::VerifyCa => Some(Check::Chain),
            SslModeText::VerifyFull => Some(Check::ChainAndHost),
            SslModeText::Disable
            | SslModeText::Prefer
            | SslModeText::Require
            | SslModeText::Unknown => None,
        };
        let libpq_root_cert = query.get(Key::Sslrootcert);
        let strict = query.get(Key::Sslaccept).map_or(
            libpq_check.is_some() || libpq_root_cert.is_some(),
            |accept| accept.parse() == Ok(SslAccept::Strict),
        );
        let verify = strict.then(|| Verify {
            check: libpq_check.unwrap_or(Check::ChainAndHost),
            roots: query
                .get(Key::Sslcert)
                .or(libpq_root_cert)
                .map_or(Roots::System, |path| Roots::File(CaFile(path.into()))),
        });
        match (mode, verify) {
            (SslModeText::Disable, _) => Self::Tls(Tls::Off),
            (SslModeText::Prefer, Some(verify)) => Self::QuaintVerifyIfOffered(verify),
            (SslModeText::Prefer | SslModeText::Unknown, None) => Self::Tls(Tls::IfOffered),
            (_, verify) => Self::Tls(Tls::Required(verify)),
        }
    }
}
