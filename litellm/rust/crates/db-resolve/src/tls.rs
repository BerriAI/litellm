use std::path::PathBuf;

use litellm_db::SslMode;

use crate::params::{Params, SslModeText};

pub(crate) const STRICT: &str = "strict";

/// What a url asks of the server's certificate, read the same way from libpq's spelling and from Prisma's.
pub(crate) struct Tls<'a> {
    pub mode: SslModeText,
    pub strict: bool,
    pub root_cert: Option<&'a str>,
}

impl<'a> Tls<'a> {
    pub(crate) fn read(params: &'a Params) -> Self {
        let libpq = params.verifies_in_libpq();
        Self {
            mode: params.ssl_mode(),
            strict: params
                .sslaccept
                .as_deref()
                .map_or(libpq, |accept| accept == STRICT),
            root_cert: params.sslcert.as_deref().or(params.sslrootcert.as_deref()),
        }
    }

    pub(crate) fn needs_probe(&self) -> bool {
        self.mode == SslModeText::Prefer && self.strict
    }

    pub(crate) fn ssl(&self, tls_offered: bool) -> (SslMode, Option<PathBuf>) {
        if self.mode == SslModeText::Disable || (self.needs_probe() && !tls_offered) {
            return (SslMode::Disable, None);
        }
        if self.strict {
            let verified = match self.mode {
                SslModeText::VerifyCa => SslMode::VerifyCa,
                _ => SslMode::VerifyFull,
            };
            return (verified, self.root_cert.map(PathBuf::from));
        }
        match self.mode {
            SslModeText::Require | SslModeText::VerifyCa | SslModeText::VerifyFull => {
                (SslMode::Require, None)
            }
            SslModeText::Disable | SslModeText::Prefer | SslModeText::Unknown => {
                (SslMode::Prefer, None)
            }
        }
    }
}
