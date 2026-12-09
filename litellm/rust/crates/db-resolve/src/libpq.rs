//! The url a libpq client such as psycopg connects with, for a url in either format. libpq reads `sslcert`
//! as a client certificate where quaint reads it as the CA, and refuses quaint's own keys, so its TLS keys
//! are written again from the TLS the url settles on.

use std::fmt;

use litellm_db::SslMode;

use crate::{
    render,
    source::{Authority, DatabaseUrl, Key, SYSTEM_ROOTS, SslModeText},
    tls::Settled,
};

/// The TLS keys libpq reads, written from the `Settled` TLS a url means so that a libpq client verifies what
/// quaint and the Rust pool verify.
#[derive(Debug, Default)]
struct LibpqTls {
    sslrootcert: Option<String>,
    sslmode: Option<String>,
}

impl LibpqTls {
    /// `written` is the url's own `sslmode`, kept when the url asks only for TLS if the server offers it.
    fn of(tls: Settled, written: Option<&str>) -> Self {
        let (mode, root) = tls.ssl();
        let root = root.map(|path| path.to_string_lossy().into_owned());
        let named = |mode: SslModeText| Some(<&str>::from(mode).to_owned());
        let (sslmode, sslrootcert) = match mode {
            SslMode::Prefer => (written.map(str::to_owned), None),
            SslMode::Disable => (named(SslModeText::Disable), None),
            SslMode::Require => (named(SslModeText::Require), None),
            SslMode::VerifyCa => (named(SslModeText::VerifyCa), root),
            SslMode::VerifyFull => (
                named(SslModeText::VerifyFull),
                root.or_else(|| Some(SYSTEM_ROOTS.to_owned())),
            ),
        };
        Self {
            sslrootcert,
            sslmode,
        }
    }
}

/// What libpq connects with, rendered as its url by `Display`.
#[derive(Debug)]
pub struct ConnectOptions {
    authority: Authority,
    pairs: Vec<(Key, String)>,
    tls: LibpqTls,
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pairs = self
            .pairs
            .iter()
            .map(|(key, value)| (*key, value.as_str()))
            .chain(
                self.tls
                    .sslrootcert
                    .as_deref()
                    .map(|path| (Key::Sslrootcert, path)),
            )
            .chain(self.tls.sslmode.as_deref().map(|mode| (Key::Sslmode, mode)))
            .map(|(key, value)| (<&'static str>::from(key), value));
        render::write_url(formatter, &self.authority, pairs)
    }
}

/// Whether `text` is a url at all. libpq also reads `key=value` connection strings, which carry no scheme and
/// which a libpq client reads as written.
pub fn is_url(text: &str) -> bool {
    !matches!(
        url::Url::parse(text),
        Err(url::ParseError::RelativeUrlWithoutBase)
    )
}

/// The url's nonempty pairs that libpq reads, with its trust keys written again from `tls`, the TLS the url
/// settled on, so psycopg verifies what quaint and the Rust pool verify. libpq has no verify-if-offered
/// mode, so such a url settles on the answer of the server its host names. A url whose `sslcert` is libpq's
/// client certificate keeps it, and keeps its trust keys as written when they already say what it settled on.
pub fn connect_options(url: &DatabaseUrl, tls: Settled) -> ConnectOptions {
    let query = &url.query;
    let identity = query.libpq_identity();
    let written = query.get(Key::Sslmode);
    let projected = LibpqTls::of(tls, written);
    let already_written = identity
        && projected.sslmode.as_deref() == written
        && projected.sslrootcert.as_deref() == query.get(Key::Sslrootcert);
    let pairs = query
        .pairs()
        .filter(|(_, value)| !value.is_empty())
        .filter_map(|(name, value)| Some((name.parse::<Key>().ok()?, value.to_owned())))
        .filter(|(key, _)| key.class().read_by_libpq())
        .filter(|(key, _)| {
            already_written || !key.names_server_trust() || (*key == Key::Sslcert && identity)
        })
        .collect();
    ConnectOptions {
        authority: url.authority.clone(),
        pairs,
        tls: match already_written {
            true => LibpqTls::default(),
            false => projected,
        },
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::connect_options;
    use crate::{
        DatabaseUrl, Setting,
        tls::{Reply, Settling},
    };

    fn answered(url: &str, reply: Reply) -> String {
        let parsed = DatabaseUrl::parse(Setting::DatabaseUrl, url).unwrap();
        let settled = match parsed.tls.clone().settling(parsed.server()) {
            Settling::Settled(settled) => settled,
            Settling::Ask { pending, .. } => pending.answer(reply),
        };
        connect_options(&parsed, settled).to_string()
    }

    fn libpq_url(url: &str) -> String {
        answered(url, Reply::Offers)
    }

    #[rstest]
    #[case::quaint_keys_dropped_and_libpq_keys_kept(
        "postgresql://u@pooler:6543/db?schema=tenant&pgbouncer=true&connection_limit=5&connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000",
        "postgresql://u@pooler:6543/db?connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000"
    )]
    #[case::unknown_keys_dropped(
        "postgresql://u@writer/db?made_up=1&connect_timeout=3",
        "postgresql://u@writer/db?connect_timeout=3"
    )]
    #[case::libpq_only_tls_options_kept(
        "postgresql://u@writer/db?sslcrl=/crl.pem&connect_timeout=3",
        "postgresql://u@writer/db?sslcrl=%2Fcrl.pem&connect_timeout=3"
    )]
    #[case::repeated_keys_keep_their_order(
        "postgresql://u@writer/db?application_name=a&connect_timeout=3&application_name=b",
        "postgresql://u@writer/db?application_name=a&connect_timeout=3&application_name=b"
    )]
    #[case::socket_host(
        "postgresql://u@localhost/db?host=/run/postgresql&sslmode=disable",
        "postgresql://u@localhost/db?host=%2Frun%2Fpostgresql&sslmode=disable"
    )]
    #[case::tcp_host(
        "postgresql://u@ignored:5433/db?host=10.0.0.1",
        "postgresql://u@ignored:5433/db?host=10.0.0.1"
    )]
    #[case::a_space_is_encoded_and_a_plus_is_kept(
        "postgresql://u@writer/db?application_name=a+b&options=-c%20x%3D1",
        "postgresql://u@writer/db?application_name=a%20b&options=-c%20x%3D1"
    )]
    #[case::an_unverified_mode_is_passed_on_as_written(
        "postgresql://u@writer/db?sslmode=allow",
        "postgresql://u@writer/db?sslmode=allow"
    )]
    #[case::empty_values_are_dropped(
        "postgresql://u@writer/db?connect_timeout=&application_name=billing",
        "postgresql://u@writer/db?application_name=billing"
    )]
    #[case::a_ca_without_verification_leaves_libpq_its_defaults(
        "postgresql://u@writer/db?sslcert=/ca.pem",
        "postgresql://u@writer/db"
    )]
    #[case::strict_becomes_verify_full_with_the_ca_as_root(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::an_accept_mode_neither_dialect_knows_verifies_as_prisma_does(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=yes",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::the_last_accept_mode_wins(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=accept_invalid_certs&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::disable_stays_off(
        "postgresql://u@writer/db?sslmode=disable&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslmode=disable"
    )]
    #[case::prefer_with_verification_becomes_verify_full(
        "postgresql://u@writer/db?sslmode=prefer&sslaccept=strict&sslcert=/ca.pem",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::the_quaint_ca_wins_over_a_root_cert_as_it_does_for_prisma(
        "postgresql://u@writer/db?sslmode=require&sslrootcert=/ca.pem&sslcert=/pinned.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fpinned.pem&sslmode=verify-full"
    )]
    #[case::the_quaint_ca_prisma_loads_is_the_one_root(
        "postgresql://u@writer/db?sslcert=/a.pem&sslcert=/b.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fb.pem&sslmode=verify-full"
    )]
    #[case::a_libpq_root_under_a_mode_that_does_not_verify_checks_like_prisma(
        "postgresql://u@writer/db?sslmode=require&sslrootcert=/ca.pem",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::verify_ca_keeps_its_chain_only_check(
        "postgresql://u@writer/db?sslmode=verify-ca&sslrootcert=/ca.pem",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-ca"
    )]
    #[case::verification_without_a_file_trusts_the_system_roots(
        "postgresql://u@writer/db?sslmode=verify-full",
        "postgresql://u@writer/db?sslrootcert=system&sslmode=verify-full"
    )]
    #[case::a_root_the_operator_told_prisma_not_to_check_checks_nothing(
        "postgresql://u@writer/db?sslmode=require&sslrootcert=/ca.pem&sslaccept=accept_invalid_certs",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_query_left_empty_is_dropped(
        "postgresql://u@writer/db?schema=x",
        "postgresql://u@writer/db"
    )]
    #[case::a_fragment_is_dropped_since_libpq_reads_it_into_the_database_name(
        "postgresql://u@writer/db?sslmode=require#frag",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_query(
        "postgresql://u@writer/db?sslmode=require\n",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_trailing_space_is_not_part_of_the_value(
        "postgresql://u@writer/db?sslmode=require ",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_mixed_case_scheme_is_lowercased_for_psycopg(
        "PostgreSQL://u@writer/db?sslmode=require",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::an_upper_case_scheme_with_a_user_is_lowercased_for_psycopg(
        "POSTGRES://u@writer/db?connect_timeout=3",
        "postgres://u@writer/db?connect_timeout=3"
    )]
    #[case::an_empty_query_is_dropped("postgresql://u@writer/db?", "postgresql://u@writer/db")]
    #[case::a_client_certificate_without_a_key_uses_libpqs_default_key(
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=/ca&sslcert=/client&sslsni=1",
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=%2Fca&sslcert=%2Fclient&sslsni=1"
    )]
    #[case::a_client_certificate_does_not_weaken_require_with_a_root(
        "postgresql://u@writer/db?sslmode=require&sslrootcert=/ca&sslcert=/client&sslsni=1",
        "postgresql://u@writer/db?sslcert=%2Fclient&sslsni=1&sslrootcert=%2Fca&sslmode=verify-full"
    )]
    #[case::an_explicit_libpq_identity_preserves_host_verification(
        "postgresql://u@writer/db?sslmode=verify-full&sslkey=client.key&sslaccept=accept_invalid_certs",
        "postgresql://u@writer/db?sslkey=client.key&sslrootcert=system&sslmode=verify-full"
    )]
    #[case::a_client_certificate_url_is_left_to_libpq(
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=/ca.pem&sslcert=/client.crt&sslkey=/client.key",
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=%2Fca.pem&sslcert=%2Fclient.crt&sslkey=%2Fclient.key"
    )]
    #[case::a_bracketed_ipv6_host_is_kept(
        "postgresql://writer@[::1]:5433/db?connect_timeout=3",
        "postgresql://writer@[::1]:5433/db?connect_timeout=3"
    )]
    fn a_quaint_url_becomes_the_url_libpq_reads(#[case] url: &str, #[case] expected: &str) {
        assert_eq!(libpq_url(url), expected);
    }

    #[rstest]
    fn credentials_are_reencoded_for_libpq() {
        let url = |password: &str| {
            let userinfo = ["u", password].join(":");
            format!("postgresql://{userinfo}@writer:5433/litellm")
        };

        assert_eq!(
            libpq_url(&url(&["wr ong", "'p%zw"].concat())),
            url(&["wr%20ong", "%27p%25zw"].concat())
        );
    }

    #[rstest]
    #[case::offers(Reply::Offers, "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full")]
    #[case::refuses(Reply::Refuses, "postgresql://u@writer/db?sslmode=disable")]
    fn a_check_only_if_tls_is_offered_follows_the_servers_answer(
        #[case] reply: Reply,
        #[case] expected: &str,
    ) {
        assert_eq!(
            answered(
                "postgresql://u@writer/db?sslmode=prefer&sslaccept=strict&sslcert=/ca.pem",
                reply
            ),
            expected
        );
    }
}
