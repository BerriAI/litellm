//! The upstream TLS settings written to PgBouncer's ini file.

use std::{fmt, path::Path};

use litellm_python_compat::repr::str_repr;

use crate::{
    DatabaseUrl, Error,
    source::Key,
    tls::{CaFile, SslAccept},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::Display)]
#[strum(serialize_all = "kebab-case")]
enum Mode {
    Disable,
    Allow,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
}

/// PgBouncer can only verify a server against a CA file.
#[derive(Debug)]
pub struct ConnectOptions {
    mode: Mode,
    ca_file: Option<CaFile>,
}

impl ConnectOptions {
    fn new(mode: Mode, ca_file: Option<CaFile>) -> Result<Self, Error> {
        if matches!(mode, Mode::VerifyCa | Mode::VerifyFull) && ca_file.is_none() {
            return Err(Error::PgBouncerCaFile);
        }
        Ok(Self { mode, ca_file })
    }

    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_file.as_ref().map(|file| file.0.as_path())
    }

    /// PgBouncer reads the runtime copy after dropping privileges.
    pub fn with_runtime_ca(mut self, copy: &Path) -> Self {
        self.ca_file = self.ca_file.map(|_| CaFile(copy.into()));
        self
    }
}

/// PgBouncer's own reading of a url's TLS, which is not the shared one: it reads the last `sslmode`, `sslcert`
/// and `sslaccept` as written, takes only `sslcert` as the CA, writes the CA line even without verification,
/// passes `allow` through, and refuses a mode it does not know.
impl TryFrom<&DatabaseUrl> for ConnectOptions {
    type Error = Error;

    fn try_from(url: &DatabaseUrl) -> Result<Self, Error> {
        let text = url.query.last(Key::Sslmode).unwrap_or("prefer");
        let mode = text
            .parse()
            .map_err(|_| Error::PgBouncerMode(str_repr(text)))?;
        let strict = url
            .query
            .last(Key::Sslaccept)
            .is_some_and(|accept| accept.parse() == Ok(SslAccept::Strict));
        let mode = match mode {
            Mode::VerifyCa | Mode::VerifyFull => Mode::VerifyFull,
            Mode::Require if strict => Mode::VerifyFull,
            other => other,
        };
        let ca_file = url
            .query
            .last(Key::Sslcert)
            .filter(|cert| !cert.is_empty())
            .map(|cert| CaFile(cert.into()));
        Self::new(mode, ca_file)
    }
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "server_tls_sslmode = {}", self.mode)?;
        if let Some(ca) = self.ca_source() {
            write!(f, "\nserver_tls_ca_file = {}", ca.display())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::ConnectOptions;
    use crate::{DatabaseUrl, Setting};

    fn ini(query: &str) -> String {
        let url = DatabaseUrl::parse(Setting::DatabaseUrl, &format!("postgresql://u@db/x{query}"))
            .unwrap();
        ConnectOptions::try_from(&url)
            .map_or_else(|error| error.to_string(), |options| options.to_string())
    }

    #[rstest]
    #[case::no_tls_keys("", "server_tls_sslmode = prefer")]
    #[case::allow_is_passed_through("?sslmode=allow", "server_tls_sslmode = allow")]
    #[case::a_ca_without_verification_is_still_written(
        "?sslmode=require&sslcert=/ca.pem",
        "server_tls_sslmode = require\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::strict_require_verifies(
        "?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "server_tls_sslmode = verify-full\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::verify_ca_verifies_the_host_too(
        "?sslmode=verify-ca&sslcert=/ca.pem",
        "server_tls_sslmode = verify-full\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::only_sslcert_names_the_ca(
        "?sslmode=verify-full&sslrootcert=/ca.pem",
        "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres"
    )]
    #[case::the_last_mode_wins("?sslmode=require&sslmode=disable", "server_tls_sslmode = disable")]
    #[case::an_empty_mode_is_refused("?sslmode=", "unsupported sslmode '' on DATABASE_URL")]
    #[case::an_unknown_mode_is_refused(
        "?sslmode=VERIFY-FULL",
        "unsupported sslmode 'VERIFY-FULL' on DATABASE_URL"
    )]
    fn pgbouncer_reads_a_urls_tls_its_own_way(#[case] query: &str, #[case] expected: &str) {
        assert_eq!(ini(query), expected);
    }
}
