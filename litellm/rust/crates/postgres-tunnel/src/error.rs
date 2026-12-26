use std::io;

/// Why a client did not get a working connection, or lost the one it had.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the client did not open a Postgres connection")]
    Opening(#[source] io::Error),
    #[error("the database could not be reached")]
    Unreachable(#[source] io::Error),
    #[error("the database did not answer in time")]
    TimedOut,
    #[error("the database offers no TLS")]
    NoTls,
    #[error("the TLS settings for the database are not usable")]
    TlsSettings(#[source] rustls::Error),
    #[error("the database refused the login, {code}")]
    Refused { code: String },
    #[error("the database asks for a kind of login that is not supported")]
    UnsupportedLogin,
    #[error("the connection was lost")]
    Lost(#[source] io::Error),
}

/// A short name for each failure, for a log and for the client.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
pub enum Kind {
    #[strum(serialize = "invalid_opening")]
    Opening,
    #[strum(serialize = "unreachable")]
    Unreachable,
    #[strum(serialize = "timeout")]
    TimedOut,
    #[strum(serialize = "tls_failed")]
    Tls,
    #[strum(serialize = "login_refused")]
    Login,
    #[strum(serialize = "connection_lost")]
    Lost,
}

impl Error {
    pub fn kind(&self) -> Kind {
        match self {
            Self::Opening(_) => Kind::Opening,
            Self::Unreachable(_) => Kind::Unreachable,
            Self::TimedOut => Kind::TimedOut,
            Self::NoTls | Self::TlsSettings(_) => Kind::Tls,
            Self::Refused { .. } | Self::UnsupportedLogin => Kind::Login,
            Self::Lost(_) => Kind::Lost,
        }
    }
}
