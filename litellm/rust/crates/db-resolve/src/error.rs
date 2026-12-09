#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "{setting} specifies a libpq client certificate or private key that this consumer cannot load"
    )]
    LibpqIdentity { setting: &'static str },
    #[error("{setting} is not a URL the database pool can read")]
    Url { setting: &'static str },
    #[error("{setting} uses unsupported scheme '{scheme}', the database must be PostgreSQL")]
    Scheme {
        setting: &'static str,
        scheme: String,
    },
    #[error("{setting} must name a host and a user")]
    Incomplete { setting: &'static str },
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
    ChannelBinding { setting: &'static str },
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
