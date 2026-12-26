use crate::Setting;

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("{setting} is not a URL the database pool can read")]
    Url { setting: Setting },
    #[error("the database URL for migrations names a server libpq cannot read")]
    LibpqServer,
    #[error("{setting} uses unsupported scheme '{scheme}', the database must be PostgreSQL")]
    Scheme { setting: Setting, scheme: String },
    #[error("{setting} must name a host and a user")]
    Incomplete { setting: Setting },
    #[error("invalid database setting {setting}: expected {expected}")]
    Invalid { setting: String, expected: Expected },
    #[error("unsupported sslmode {0} on DATABASE_URL")]
    PgBouncerMode(String),
    #[error(
        "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres"
    )]
    PgBouncerCaFile,
    #[error("{variable} asks for a minted database token, which the Rust gateway cannot mint yet")]
    TokenAuth { variable: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::Display)]
pub enum Expected {
    #[strum(serialize = "a positive integer")]
    PositiveInteger,
    #[strum(serialize = "a non-negative integer")]
    NonNegativeInteger,
    #[strum(serialize = "a number of seconds")]
    Seconds,
    #[strum(serialize = "a boolean")]
    Boolean,
    #[strum(serialize = "a port number")]
    Port,
    #[strum(serialize = "one host and an optional port number")]
    Server,
}
