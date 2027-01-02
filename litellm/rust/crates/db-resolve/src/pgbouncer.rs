//! The TLS PgBouncer connects to Postgres with.

use std::path::Path;

use litellm_python_compat::repr::str_repr;

use crate::{
    Error, Setting,
    source::{Key, Query, WrittenUrl},
    tls::{CaFile, SslAccept},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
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
pub struct ServerTls {
    mode: Mode,
    ca_file: Option<CaFile>,
}

impl ServerTls {
    fn new(mode: Mode, ca_file: Option<CaFile>) -> Result<Self, Error> {
        if matches!(mode, Mode::VerifyCa | Mode::VerifyFull) && ca_file.is_none() {
            return Err(Error::PgBouncerCaFile);
        }
        Ok(Self { mode, ca_file })
    }

    pub fn sslmode(&self) -> &'static str {
        self.mode.into()
    }

    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_file.as_ref().map(|file| file.0.as_path())
    }
}

/// The server TLS for the url `DATABASE_URL` holds, whatever server it names.
pub fn server_tls(url: &str) -> Result<ServerTls, Error> {
    let url = WrittenUrl::cut(url).ok_or(Error::Url {
        setting: Setting::DatabaseUrl,
    })?;
    ServerTls::try_from(&Query::parse(url.query()))
}

/// PgBouncer's own reading of a url's TLS, which is not the shared one: it reads the last `sslmode`, `sslcert`
/// and `sslaccept` as written, takes only `sslcert` as the CA, writes the CA line even without verification,
/// passes `allow` through, and refuses a mode it does not know.
impl TryFrom<&Query> for ServerTls {
    type Error = Error;

    fn try_from(query: &Query) -> Result<Self, Error> {
        let text = query.last(Key::Sslmode).unwrap_or("prefer");
        let mode = text
            .parse()
            .map_err(|_| Error::PgBouncerMode(str_repr(text)))?;
        let strict = query
            .last(Key::Sslaccept)
            .is_some_and(|accept| accept.parse() == Ok(SslAccept::Strict));
        let mode = match mode {
            Mode::VerifyCa | Mode::VerifyFull => Mode::VerifyFull,
            Mode::Require if strict => Mode::VerifyFull,
            other => other,
        };
        let ca_file = query
            .last(Key::Sslcert)
            .filter(|cert| !cert.is_empty())
            .map(|cert| CaFile(cert.into()));
        Self::new(mode, ca_file)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{ServerTls, server_tls};
    use crate::{Error, source::Query};

    type Expected = Result<(&'static str, Option<&'static str>), &'static str>;

    const NO_CA: &str = "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres";

    fn assert_reads(read: Result<ServerTls, Error>, expected: Expected) {
        let read = read.map_err(|error| error.to_string());
        let read = read
            .as_ref()
            .map(|tls| {
                (
                    tls.sslmode(),
                    tls.ca_source().and_then(|path| path.to_str()),
                )
            })
            .map_err(String::as_str);

        assert_eq!(read, expected);
    }

    #[rstest]
    fn a_server_the_pool_cannot_read_still_gets_its_tls(
        #[values("[fe80::1%25eth0]", "a, b")] server: &str,
    ) {
        assert_reads(
            server_tls(&format!(
                "postgresql://u@{server}/x?sslmode=verify-full&sslcert=/ca.pem"
            )),
            Ok(("verify-full", Some("/ca.pem"))),
        );
    }

    #[rstest]
    #[case::no_tls_keys("", Ok(("prefer", None)))]
    #[case::allow_is_passed_through("sslmode=allow", Ok(("allow", None)))]
    #[case::a_ca_without_verification_is_still_written("sslmode=require&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::strict_require_verifies("sslmode=require&sslcert=/ca.pem&sslaccept=strict", Ok(("verify-full", Some("/ca.pem"))))]
    #[case::strict_verifies_only_under_require("sslmode=prefer&sslcert=/ca.pem&sslaccept=strict", Ok(("prefer", Some("/ca.pem"))))]
    #[case::verify_ca_verifies_the_host_too("sslmode=verify-ca&sslcert=/ca.pem", Ok(("verify-full", Some("/ca.pem"))))]
    #[case::only_sslcert_names_the_ca("sslmode=verify-full&sslrootcert=/ca.pem", Err(NO_CA))]
    #[case::the_last_mode_wins("sslmode=require&sslmode=disable", Ok(("disable", None)))]
    #[case::an_empty_mode_is_refused("sslmode=", Err("unsupported sslmode '' on DATABASE_URL"))]
    #[case::an_unknown_mode_is_refused(
        "sslmode=VERIFY-FULL",
        Err("unsupported sslmode 'VERIFY-FULL' on DATABASE_URL")
    )]
    #[case::an_unknown_accept_mode_does_not_verify("sslmode=require&sslaccept=yes&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::accepting_any_certificate_is_not_strict("sslmode=require&sslaccept=accept_invalid_certs&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::strict_alone_still_prefers("sslaccept=strict&sslcert=/ca.pem", Ok(("prefer", Some("/ca.pem"))))]
    #[case::verify_ca_needs_a_ca("sslmode=verify-ca", Err(NO_CA))]
    #[case::the_last_ca_wins("sslcert=/a.pem&sslcert=/b.pem", Ok(("prefer", Some("/b.pem"))))]
    #[case::a_last_empty_ca_names_none("sslcert=/a.pem&sslcert=", Ok(("prefer", None)))]
    fn pgbouncer_reads_a_urls_tls_its_own_way(#[case] query: &str, #[case] expected: Expected) {
        assert_reads(ServerTls::try_from(&Query::parse(query)), expected);
    }
}
