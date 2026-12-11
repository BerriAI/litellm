//! Both URL dialects request the same TLS modes, except that quaint can verify only if TLS is offered.
//! Settle that request once at startup before projecting the pool's options.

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

/// TLS a connection uses once any answer it waited on is in. Only `Requested::settling` and
/// `Pending::answer` make one, so nothing projects a request that still waits on the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settled(Tls);

/// An `Ask` names the one TCP server whose answer settles this request.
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
pub(crate) enum Reply {
    Offers,
    Refuses,
    Silent,
}

impl Pending {
    /// A silent server counts as offering TLS, so the url fails closed on verified TLS.
    pub(crate) fn answer(self, reply: Reply) -> Settled {
        match reply {
            Reply::Offers | Reply::Silent => Settled(Tls::Required(Some(self.0))),
            Reply::Refuses => Settled(Tls::Off),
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
        self.0.ssl()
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
