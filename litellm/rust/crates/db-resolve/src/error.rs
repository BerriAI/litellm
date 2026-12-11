use crate::Setting;

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "{setting} specifies a libpq client certificate or private key that this consumer cannot load"
    )]
    LibpqIdentity { setting: Setting },
    #[error("{setting} is not a URL the database pool can read")]
    Url { setting: Setting },
    #[error("{setting} uses unsupported scheme '{scheme}', the database must be PostgreSQL")]
    Scheme { setting: Setting, scheme: String },
    #[error("{setting} must name a host and a user")]
    Incomplete { setting: Setting },
    #[error("invalid database setting {setting}: expected {expected}")]
    Invalid { setting: String, expected: Expected },
    #[error("{variable} asks for a minted database token, which the Rust gateway cannot mint yet")]
    TokenAuth { variable: &'static str },
    #[error(
        "{setting} asks for channel_binding=require, which the Rust database pool cannot honor, so the url is \
         refused. Prisma honors channel_binding and refuses a server that will not bind the channel. The Rust pool \
         is built on sqlx, which has no channel binding yet, and earlier releases connected it without binding, \
         silently dropping the protection the url asks for. To connect, remove channel_binding=require or set \
         channel_binding=prefer. To still stop a server that is not your database from reading the login, use \
         sslmode=verify-full with sslrootcert and remove any sslaccept=accept_invalid_certs, so the server's \
         certificate is checked. That checks the server but does not bind the channel"
    )]
    ChannelBinding { setting: Setting },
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
    #[strum(
        serialize = "one host or one socket directory, since the pool connects to a single server"
    )]
    OneHost,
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
        "the database user cannot be named 'litellm_pgbouncer': that is the user the workers log in to the in-container PgBouncer as, and PgBouncer keeps one password per user"
    )]
    PoolUser,
    #[error(
        "client certificates (sslidentity, or a libpq sslcert) are not supported with the in-container PgBouncer"
    )]
    ClientIdentity,
    #[error(
        "DATABASE_URL asks for channel_binding=require, which the in-container PgBouncer cannot pass through to Postgres"
    )]
    ChannelBinding,
    #[error("cannot translate the DATABASE_URL options {0} into PgBouncer settings")]
    Options(String),
}
