//! The url a libpq client such as psycopg connects with, for the url quaint connects with. libpq reads
//! `sslcert` as a client certificate where quaint reads it as the CA, and refuses quaint's own keys.

use std::fmt;

use crate::{
    render,
    source::{Authority, DatabaseUrl, Key, SslModeText},
    tls::{Requested, Tls},
};

/// The CA libpq verifies against and the mode it verifies in, when the url carries a quaint CA in `sslcert`.
#[derive(Debug, Default)]
struct LibpqTls {
    root_certs: Vec<String>,
    mode: Option<String>,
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
                    .root_certs
                    .iter()
                    .map(|path| (Key::Sslrootcert, path.as_str())),
            )
            .chain(self.tls.mode.as_deref().map(|mode| (Key::Sslmode, mode)))
            .map(|(key, value)| (<&'static str>::from(key), value));
        render::write_url(formatter, &self.authority, pairs)
    }
}

/// The url's nonempty pairs that libpq reads. A url that carries a quaint CA in `sslcert` and no `sslkey`
/// has it moved back to `sslrootcert` when the url verifies, and dropped when it does not. quaint verifies
/// chain and hostname, which libpq does only in `verify-full`, so that is the mode a verifying url gets.
/// A url that carries `sslkey` already speaks libpq's client certificate dialect and keeps its TLS keys.
pub fn connect_options(url: &DatabaseUrl) -> ConnectOptions {
    let pairs: Vec<(Key, String)> = url
        .query
        .pairs()
        .filter(|(_, value)| !value.is_empty())
        .filter_map(|(name, value)| Some((name.parse::<Key>().ok()?, value.to_owned())))
        .filter(|(key, _)| key.class().read_by_libpq())
        .collect();
    let has = |wanted: Key| pairs.iter().any(|(key, _)| *key == wanted);
    if !has(Key::Sslcert) || has(Key::Sslkey) {
        return ConnectOptions {
            authority: url.authority.clone(),
            pairs,
            tls: LibpqTls::default(),
        };
    }
    let verifies = matches!(
        url.tls,
        Requested::Tls(Tls::Required(Some(_))) | Requested::QuaintVerifyIfOffered(_)
    );
    let tls = match verifies {
        true => LibpqTls {
            root_certs: pairs
                .iter()
                .filter(|(key, _)| *key == Key::Sslcert && !has(Key::Sslrootcert))
                .map(|(_, path)| path.clone())
                .collect(),
            mode: Some(<&str>::from(SslModeText::VerifyFull).to_owned()),
        },
        false => LibpqTls {
            root_certs: Vec::new(),
            mode: pairs
                .iter()
                .find(|(key, _)| *key == Key::Sslmode)
                .map(|(_, mode)| mode.clone()),
        },
    };
    ConnectOptions {
        authority: url.authority.clone(),
        pairs: pairs
            .into_iter()
            .filter(|(key, _)| !matches!(key, Key::Sslcert | Key::Sslmode))
            .collect(),
        tls,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::connect_options;

    fn libpq_url(url: &str) -> String {
        let parsed = crate::DatabaseUrl::parse(crate::Setting::DatabaseUrl, url).unwrap();
        connect_options(&parsed).to_string()
    }

    #[rstest]
    #[case::quaint_keys_dropped_and_libpq_keys_kept(
        "postgresql://u@pooler:6543/db?schema=tenant&pgbouncer=true&connection_limit=5&connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000",
        "postgresql://u@pooler:6543/db?connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000"
    )]
    #[case::unknown_keys_dropped(
        "postgresql://u@writer/db?sslcrl=/crl.pem&connect_timeout=3",
        "postgresql://u@writer/db?connect_timeout=3"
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
    #[case::an_explicit_root_cert_wins_over_the_quaint_ca(
        "postgresql://u@writer/db?sslmode=require&sslrootcert=/ca.pem&sslcert=/pinned.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::every_quaint_ca_becomes_a_root_cert(
        "postgresql://u@writer/db?sslcert=/a.pem&sslcert=/b.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fa.pem&sslrootcert=%2Fb.pem&sslmode=verify-full"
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
}
