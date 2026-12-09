//! TLS settings in one form whichever dialect a url spells them in, settled against the server where a
//! consumer cannot say "verify if offered", and the pool's TLS mode they give.

use std::path::PathBuf;

use litellm_db::SslMode;

use crate::query::{Key, Query, SslModeText};

/// How quaint checks the server's certificate, as `sslaccept` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum SslAccept {
    Strict,
    AcceptInvalidCerts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum When {
    IfOffered,
    Required,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Chain,
    ChainAndHost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verify {
    pub check: Check,
    pub root_cert: Option<PathBuf>,
}

/// What a url asks of TLS, whichever dialect spelled it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tls {
    Off,
    On { when: When, verify: Option<Verify> },
}

/// TLS a consumer without a verify-if-offered mode can take: verification only ever comes with required TLS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SettledTls {
    Off,
    IfOffered,
    Required(Option<Verify>),
}

/// Where a connection goes. The pool reads `?host=` as a Unix socket path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Server {
    Tcp { host: String, port: u16 },
    Socket(PathBuf),
}

/// `Tls` on its way to `SettledTls`. `Ask` names the one server whose answer settles it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Settling {
    Settled(SettledTls),
    Ask {
        host: String,
        port: u16,
        pending: Pending,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pending(Verify);

impl Pending {
    pub(crate) fn answer(self, tls_offered: bool) -> SettledTls {
        match tls_offered {
            true => SettledTls::Required(Some(self.0)),
            false => SettledTls::Off,
        }
    }
}

impl Tls {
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
            root_cert: query
                .get(Key::Sslcert)
                .or(libpq_root_cert)
                .map(PathBuf::from),
        });
        match when(mode, verify.is_some()) {
            None => Self::Off,
            Some(when) => Self::On { when, verify },
        }
    }

    /// A socket is never asked and settles as if the server offered TLS.
    pub(crate) fn settling(self, server: Server) -> Settling {
        match (self, server) {
            (Self::Off, _) => Settling::Settled(SettledTls::Off),
            (
                Self::On {
                    when: When::Required,
                    verify,
                },
                _,
            ) => Settling::Settled(SettledTls::Required(verify)),
            (
                Self::On {
                    when: When::IfOffered,
                    verify: None,
                },
                _,
            ) => Settling::Settled(SettledTls::IfOffered),
            (
                Self::On {
                    when: When::IfOffered,
                    verify: Some(verify),
                },
                Server::Socket(_),
            ) => Settling::Settled(Pending(verify).answer(true)),
            (
                Self::On {
                    when: When::IfOffered,
                    verify: Some(verify),
                },
                Server::Tcp { host, port },
            ) => Settling::Ask {
                host,
                port,
                pending: Pending(verify),
            },
        }
    }
}

impl SettledTls {
    pub(crate) fn ssl(self) -> (SslMode, Option<PathBuf>) {
        match self {
            Self::Off => (SslMode::Disable, None),
            Self::IfOffered => (SslMode::Prefer, None),
            Self::Required(None) => (SslMode::Require, None),
            Self::Required(Some(Verify { check, root_cert })) => (check.into(), root_cert),
        }
    }
}

fn when(mode: SslModeText, verified: bool) -> Option<When> {
    match mode {
        SslModeText::Disable => None,
        SslModeText::Prefer => Some(When::IfOffered),
        SslModeText::Require | SslModeText::VerifyCa | SslModeText::VerifyFull => {
            Some(When::Required)
        }
        SslModeText::Unknown if verified => Some(When::Required),
        SslModeText::Unknown => Some(When::IfOffered),
    }
}

impl From<Check> for SslMode {
    fn from(check: Check) -> Self {
        match check {
            Check::Chain => Self::VerifyCa,
            Check::ChainAndHost => Self::VerifyFull,
        }
    }
}
