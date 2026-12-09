//! The TLS a url asks for, in either dialect. Only quaint can ask to verify only if TLS is offered, so that
//! request is settled once at startup.
//!
//! ```text
//! query -- Requested::read --> Requested
//!   Tls(tls) ----------------------------------------------> Settled(tls)
//!   QuaintVerifyIfOffered(verify)
//!     on a Unix socket ------------------------------------> Settled(Required(verify))
//!     over TCP -- Settling::Ask --> probe::settle sends an SSLRequest
//!       the server offers TLS or does not answer ----------> Settled(Required(verify))
//!       the server refuses TLS ----------------------------> Settled(Off)
//! Settled -- ssl --> the mode and CA file the pool connects with
//! ```

use std::path::PathBuf;

use litellm_db::SslMode;

/// How quaint checks the server's certificate, as `sslaccept` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum SslAccept {
    Strict,
    AcceptInvalidCerts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CertificateVerifyMode {
    ChainOnly,
    ChainAndHost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CaFile(pub(crate) PathBuf);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RootsOfTrust {
    System,
    File(CaFile),
}

impl RootsOfTrust {
    fn file(self) -> Option<PathBuf> {
        match self {
            Self::System => None,
            Self::File(CaFile(path)) => Some(path),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verify {
    pub mode: CertificateVerifyMode,
    pub roots: RootsOfTrust,
}

/// A TLS choice that needs no answer from the server first.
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

/// The TLS a connection uses, with nothing left to ask the server. Only `Requested::settling` and
/// `Pending::answer` make one, so the compiler rejects connecting with a request that still waits on an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Settled(Tls);

/// Exists only because of `Requested::QuaintVerifyIfOffered`, the one request that needs an answer first. An
/// `Ask` names the TCP server to get it from.
/// TODO: delete with that variant once Prisma is gone.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Settling {
    Settled(Settled),
    Ask {
        host: String,
        port: u16,
        pending: Pending,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pending(Verify);

/// How a server answered an SSLRequest. `Silent` covers a server that could not be reached or did not
/// answer in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SslResponse {
    Offers,
    Refuses,
    Silent,
}

impl Pending {
    /// A silent server counts as offering TLS, so the url fails closed on verified TLS.
    pub(crate) fn answer(self, response: SslResponse) -> Settled {
        match response {
            SslResponse::Offers | SslResponse::Silent => Settled(Tls::Required(Some(self.0))),
            SslResponse::Refuses => Settled(Tls::Off),
        }
    }
}

impl Requested {
    pub(crate) fn settling(self, server: Server) -> Settling {
        match self {
            Self::Tls(tls) => Settling::Settled(Settled(tls)),
            Self::QuaintVerifyIfOffered(verify) => match server {
                Server::Socket(_) => Settling::Settled(Settled(Tls::Required(Some(verify)))),
                Server::Tcp { host, port } => Settling::Ask {
                    host,
                    port,
                    pending: Pending(verify),
                },
            },
        }
    }
}

impl Settled {
    pub(crate) fn ssl(self) -> (SslMode, Option<PathBuf>) {
        match self.0 {
            Tls::Off => (SslMode::Disable, None),
            Tls::IfOffered => (SslMode::Prefer, None),
            Tls::Required(None) => (SslMode::Require, None),
            Tls::Required(Some(Verify { mode, roots })) => (mode.into(), roots.file()),
        }
    }
}

impl From<CertificateVerifyMode> for SslMode {
    fn from(mode: CertificateVerifyMode) -> Self {
        match mode {
            CertificateVerifyMode::ChainOnly => Self::VerifyCa,
            CertificateVerifyMode::ChainAndHost => Self::VerifyFull,
        }
    }
}
