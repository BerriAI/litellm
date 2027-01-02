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

/// Why the in-container PgBouncer cannot serve a database URL.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PgBouncerRefusal {
    #[error("unsupported sslmode {0} on DATABASE_URL")]
    Mode(String),
    #[error(
        "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres"
    )]
    CaFile,
    #[error(
        "DATABASE_URL must carry a host, user and database name for the in-container PgBouncer"
    )]
    Incomplete,
    #[error(
        "DATABASE_URL must name one host and an optional port number for the in-container PgBouncer"
    )]
    Server,
    #[error(
        "the database user cannot be named 'litellm_pgbouncer': that is the user the workers log in to the in-container PgBouncer as, and PgBouncer keeps one password per user"
    )]
    PoolUser,
    #[error("client certificates (sslidentity) are not supported with the in-container PgBouncer")]
    ClientIdentity,
    #[error("cannot translate the DATABASE_URL options {0} into PgBouncer settings")]
    Options(String),
}
