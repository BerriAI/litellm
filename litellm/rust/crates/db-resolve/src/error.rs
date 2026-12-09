use crate::query::Key;

#[derive(Debug, thiserror::Error)]
pub enum Error {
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
    #[error("{setting} {problem}")]
    ClientIdentity {
        setting: String,
        problem: IdentityProblem,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum IdentityProblem {
    #[error("cannot be read: {0}")]
    Read(std::io::Error),
    #[error("is not a PKCS#12 file that ?{password} opens: {0}", password = Key::Sslpassword)]
    Pkcs12(p12_keystore::error::Error),
    #[error("must hold a client certificate and its private key")]
    Incomplete,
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
