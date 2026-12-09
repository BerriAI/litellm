//! Both URL dialects request the same TLS modes, except that quaint can verify only if TLS is offered.
//! Settle that request once at startup before projecting the pool's options.

use std::path::PathBuf;

use litellm_db::SslMode;

use crate::query::{Key, Query, SslModeText};

/// How quaint checks the server's certificate, as `sslaccept` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum SslAccept {
    Strict,
    AcceptInvalidCerts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Chain,
    ChainAndHost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CaFile(pub(crate) PathBuf);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Roots {
    System,
    File(CaFile),
}

impl Roots {
    fn file(self) -> Option<PathBuf> {
        match self {
            Self::System => None,
            Self::File(CaFile(path)) => Some(path),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verify {
    pub check: Check,
    pub roots: Roots,
}

/// TLS that sqlx, libpq, and PgBouncer can express.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tls {
    Off,
    IfOffered,
    Required(Option<Verify>),
}

/// What a URL asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Requested {
    Tls(Tls),
    /// quaint's `sslmode=prefer&sslaccept=strict` and a bare `sslrootcert`. Only Prisma's legacy
    /// engine can connect this way, so `probe::settle` asks the server.
    /// TODO: read as required TLS once Prisma is gone, then delete this variant and the probe.
    QuaintVerifyIfOffered(Verify),
}

/// Where a connection goes. The pool reads `?host=` as a Unix socket path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Server {
    Tcp { host: String, port: u16 },
    Socket(PathBuf),
}

/// An `Ask` names the one TCP server whose answer settles this request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Settling {
    Settled(Tls),
    Ask {
        host: String,
        port: u16,
        pending: Pending,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pending(Verify);

impl Pending {
    pub(crate) fn answer(self, tls_offered: bool) -> Tls {
        match tls_offered {
            true => Tls::Required(Some(self.0)),
            false => Tls::Off,
        }
    }
}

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
        let strict = query.last(Key::Sslaccept).map_or(
            libpq_check.is_some() || libpq_root_cert.is_some(),
            |accept| accept.parse() != Ok(SslAccept::AcceptInvalidCerts),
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

    pub(crate) fn settling(self, server: Server) -> Settling {
        match self {
            Self::Tls(tls) => Settling::Settled(tls),
            Self::QuaintVerifyIfOffered(verify) => match server {
                Server::Socket(_) => Settling::Settled(Tls::Required(Some(verify))),
                Server::Tcp { host, port } => Settling::Ask {
                    host,
                    port,
                    pending: Pending(verify),
                },
            },
        }
    }
}

impl Tls {
    pub(crate) fn ssl(self) -> (SslMode, Option<PathBuf>) {
        match self {
            Self::Off => (SslMode::Disable, None),
            Self::IfOffered => (SslMode::Prefer, None),
            Self::Required(None) => (SslMode::Require, None),
            Self::Required(Some(Verify { check, roots })) => (check.into(), roots.file()),
        }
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
