//! The url a libpq client such as psycopg connects with, for the url quaint connects with. libpq reads
//! `sslcert` as a client certificate where quaint reads it as the CA, and refuses quaint's own keys.

use litellm_secret_value::SecretValue;

use crate::{
    Error,
    source::{HostPort, Key, Query, SslModeText, WrittenUrl},
    tls::SslAccept,
};

/// The url libpq connects with for `text`, or `None` for `key=value` keywords, which libpq reads as written.
/// The servers, the database and the fragment stay as the operator wrote them, because libpq reads forms the
/// `url` crate refuses: several hosts, a list of ports, an IPv6 zone, a socket with no host, and a raw `#` in the
/// password. A server `HostPort::read` cannot read is refused here, because libpq's own error for it can print
/// the whole url, password included.
// FIXME: libpq reads a fragment into the last value, and prints a port it cannot read, which may be a password
// cut at a raw `/`
pub fn rewrite(text: &str) -> Result<Option<SecretValue>, Error> {
    let Some(url) = WrittenUrl::cut(text) else {
        return Ok(None);
    };
    if url
        .server()
        .split(',')
        .any(|server| HostPort::read(server).is_none())
    {
        return Err(Error::LibpqServer);
    }
    let encoded = url.clone().with_userinfo_encoded();
    if url.query().is_empty() && encoded == url {
        return Ok(Some(SecretValue::new(url.to_string())));
    }
    let query = libpq_query(&Query::parse(url.query()));
    Ok(Some(SecretValue::new(
        encoded.with_query(&query).to_string(),
    )))
}

/// The pairs libpq reads that are not empty. A url that carries a quaint CA in `sslcert` and no `sslkey` has it
/// moved back to `sslrootcert` when quaint verifies, and dropped when it does not. quaint checks chain and
/// hostname, which libpq does only in `verify-full`, so that is the mode a verifying url gets. A url that
/// carries `sslkey` already speaks libpq's client certificate dialect and keeps its TLS keys.
fn libpq_query(query: &Query) -> Query {
    let pairs: Vec<(Key, String)> = query
        .pairs()
        .filter(|(_, value)| !value.is_empty())
        .filter_map(|(name, value)| Some((name.parse::<Key>().ok()?, value.to_owned())))
        .collect();
    let first = |wanted: Key| {
        pairs
            .iter()
            .find(|(key, _)| *key == wanted)
            .map(|(_, value)| value.as_str())
    };
    let read = pairs.iter().filter(|(key, _)| key.read_by_libpq());
    if first(Key::Sslcert).is_none() || first(Key::Sslkey).is_some() {
        return read.cloned().collect();
    }
    let disabled: &'static str = SslModeText::Disable.into();
    let mode = first(Key::Sslmode);
    let verifies = mode != Some(disabled)
        && first(Key::Sslaccept)
            .is_some_and(|accept| accept.parse() != Ok(SslAccept::AcceptInvalidCerts));
    let root_certs = pairs
        .iter()
        .filter(|(key, _)| verifies && *key == Key::Sslcert && first(Key::Sslrootcert).is_none())
        .map(|(_, path)| (Key::Sslrootcert, path.clone()));
    let mode = match verifies {
        true => Some(SslModeText::VerifyFull.into()),
        false => mode,
    };
    read.filter(|(key, _)| !matches!(key, Key::Sslcert | Key::Sslmode))
        .cloned()
        .chain(root_certs)
        .chain(mode.map(|mode| (Key::Sslmode, mode.to_owned())))
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::rewrite;

    fn libpq_url(url: &str) -> String {
        rewrite(url).unwrap().unwrap().expose().to_owned()
    }

    #[rstest]
    #[case::quaint_keys_dropped_and_libpq_keys_kept(
        "postgresql://u@pooler:6543/db?schema=tenant&pgbouncer=true&connection_limit=5&connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000",
        "postgresql://u@pooler:6543/db?connect_timeout=3&options=-c%20statement_timeout%3D5000"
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
    #[case::the_first_accept_mode_wins(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=strict&sslaccept=accept_invalid_certs",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::the_first_mode_wins(
        "postgresql://u@writer/db?sslmode=require&sslmode=disable&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::verification_without_a_ca_stays_with_quaint(
        "postgresql://u@writer/db?sslmode=require&sslaccept=strict",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::the_pools_verify_ca_marker_is_dropped(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=strict&libpq_sslmode=verify-ca",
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
    #[case::a_user_without_a_password_is_encoded(
        "postgresql://a%zz@writer/db",
        "postgresql://a%25zz@writer/db"
    )]
    #[case::an_encoded_user_without_a_password(
        "postgresql://role%40corp@writer/db",
        "postgresql://role%40corp@writer/db"
    )]
    #[case::an_empty_tls_key_is_unset(
        "postgresql://u@writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=strict&sslkey=&sslrootcert=",
        "postgresql://u@writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::a_query_left_empty_is_dropped(
        "postgresql://u@writer/db?schema=x",
        "postgresql://u@writer/db"
    )]
    #[case::a_fragment_stays_as_written(
        "postgresql://u@writer/db?schema=x#frag",
        "postgresql://u@writer/db#frag"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_query(
        "postgresql://u@writer/db?sslmode=require\n",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_trailing_space_is_part_of_the_value(
        "postgresql://u@writer/db?sslmode=require ",
        "postgresql://u@writer/db?sslmode=require%20"
    )]
    #[case::an_empty_fragment_is_dropped(
        "postgresql://u@writer/db?sslmode=verify-full#",
        "postgresql://u@writer/db?sslmode=verify-full"
    )]
    #[case::every_key_it_knows(
        "postgresql://u@writer/db?host=h&sslmode=require&sslcert=c&sslkey=k&sslrootcert=r&sslpassword=p&application_name=a&connect_timeout=1&client_encoding=e&options=o&service=s&gssencmode=g&krbsrvname=n&target_session_attrs=any&channel_binding=require&requirepeer=q&sslaccept=strict&libpq_sslmode=verify-ca&sslidentity=i&schema=s&connection_limit=1&pool_timeout=1&socket_timeout=1&max_idle_connection_lifetime=60&statement_cache_size=0&pgbouncer=true",
        "postgresql://u@writer/db?host=h&sslmode=require&sslcert=c&sslkey=k&sslrootcert=r&sslpassword=p&application_name=a&connect_timeout=1&client_encoding=e&options=o&service=s&gssencmode=g&krbsrvname=n&target_session_attrs=any"
    )]
    #[case::a_tab_in_the_host_and_a_line_break_in_the_query_are_dropped(
        "postgresql://u@wri\tter/db?connect_\ntimeout=3",
        "postgresql://u@writer/db?connect_timeout=3"
    )]
    #[case::a_mixed_case_scheme_is_lowercased_for_psycopg(
        "PostgreSQL://u@writer/db?sslmode=require",
        "postgresql://u@writer/db?sslmode=require"
    )]
    #[case::a_verified_ca_keeps_the_other_keys_libpq_reads(
        "postgresql://u@writer/db?host=10.0.0.1&connect_timeout=3&options=-c%20a%3D1&sslidentity=/client.p12&sslpassword=p&sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://u@writer/db?host=10.0.0.1&connect_timeout=3&options=-c%20a%3D1&sslpassword=p&sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::a_client_certificate_url_is_left_to_libpq(
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=/ca.pem&sslcert=/client.crt&sslkey=/client.key",
        "postgresql://u@writer/db?sslmode=verify-full&sslrootcert=%2Fca.pem&sslcert=%2Fclient.crt&sslkey=%2Fclient.key"
    )]
    #[case::a_bracketed_ipv6_host_is_kept(
        "postgresql://writer@[::1]:5433/db?connect_timeout=3",
        "postgresql://writer@[::1]:5433/db?connect_timeout=3"
    )]
    #[case::several_hosts_keep_their_ports(
        "postgresql://u@a:5433,b:5434/db?target_session_attrs=read-write&connection_limit=5",
        "postgresql://u@a:5433,b:5434/db?target_session_attrs=read-write"
    )]
    #[case::an_ipv6_zone_is_kept(
        "postgresql://u@[fe80::1%25eth0]:5433/db?connection_limit=5",
        "postgresql://u@[fe80::1%25eth0]:5433/db"
    )]
    #[case::a_socket_path_in_the_host_keeps_its_case(
        "postgresql://u@%2FRun%2Fpg/db?connection_limit=5",
        "postgresql://u@%2FRun%2Fpg/db"
    )]
    #[case::a_user_and_a_socket_with_no_host(
        "postgresql://u@/db?host=/run/pg&connection_limit=5",
        "postgresql://u@/db?host=%2Frun%2Fpg"
    )]
    #[case::the_database_as_written(
        "postgresql://u@DB/my%24db$x?connection_limit=5",
        "postgresql://u@DB/my%24db$x"
    )]
    #[case::no_database("postgresql://u:@db?connection_limit=5", "postgresql://u:@db")]
    #[case::no_user_and_no_host(
        "postgresql:///db?host=/run/pg&requirepeer=postgres",
        "postgresql:///db?host=%2Frun%2Fpg"
    )]
    #[case::no_user(
        "postgresql://writer/db?connection_limit=5&sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    fn a_quaint_url_becomes_the_url_libpq_reads(#[case] url: &str, #[case] expected: &str) {
        assert_eq!(libpq_url(url), expected);
    }

    #[rstest]
    fn credentials_are_reencoded_for_libpq() {
        let url = |user: &str, password: &str| {
            let userinfo = [user, password].join(":");
            format!("postgresql://{userinfo}@writer:5433/litellm")
        };

        assert_eq!(
            libpq_url(&url("a%zz", &["wr on+g", "'p%zw"].concat())),
            url("a%25zz", &["wr%20on%2Bg", "%27p%25zw"].concat())
        );
        assert_eq!(libpq_url(&url("u", "a:b")), url("u", "a%3Ab"));
        assert_eq!(
            libpq_url(&url("App%20", "a%2541+")),
            url("App%20", "a%2541%2B")
        );
    }

    #[rstest]
    #[case::an_encoded_digit("u@db:54%33/x")]
    #[case::a_plus_sign("u@db:+5433/x")]
    #[case::an_encoded_list("u@a%2Cb:5433%2C5434/x")]
    #[case::a_space("u@db: /x")]
    #[case::not_a_number("u@db:port/x")]
    #[case::one_of_several("u@a:5433,[::1]:port/x")]
    #[case::an_address_after_ipv6("u@[v1.a]/x")]
    #[case::a_name_in_brackets_after_an_address("u@[::1]:5,[db]:6/x")]
    #[case::a_bracket_in_the_port_of_an_address("u@[::1]:54]33/x")]
    fn the_servers_stay_as_written(#[case] rest: &str) {
        let url = format!("postgresql://{rest}");

        assert_eq!(libpq_url(&url), url);
    }

    #[rstest]
    fn a_url_with_no_query_keeps_its_bare_delimiters(
        #[values(
            &["postgresql://u@writer/db?"],
            &["postgresql://u@writer/db#"],
            &["postgresql://u:pa", "?#ss@writer/db"]
        )]
        parts: &[&str],
    ) {
        assert_eq!(libpq_url(&parts.concat()), parts.concat());
    }

    #[rstest]
    #[case::an_empty_fragment("#", "")]
    #[case::an_empty_query("?", "")]
    #[case::an_empty_query_and_fragment("?#", "")]
    #[case::a_fragment_after_an_empty_query("?#f", "#f")]
    fn a_login_encoded_again_drops_the_bare_delimiters(#[case] tail: &str, #[case] kept: &str) {
        let url = |password: &str, tail: &str| {
            let userinfo = ["u", password].join(":");
            format!("postgresql://{userinfo}@writer/db{tail}")
        };

        assert_eq!(libpq_url(&url("p!", tail)), url("p%21", kept));
    }

    #[rstest]
    #[case::before_a_query("", "")]
    #[case::after_a_query_with_a_key_libpq_does_not_read("?connection_limit=5", "")]
    #[case::after_a_query_libpq_reads("?connect_timeout=3", "?connect_timeout=3")]
    fn a_password_with_a_raw_hash_reaches_libpq_whole(#[case] query: &str, #[case] kept: &str) {
        let url = |query: &str| ["postgresql://u:pa", query, "#ss@db:5433/x"].concat();

        assert_eq!(libpq_url(&url(query)), url(kept));
    }

    #[rstest]
    #[case::an_open_bracket("[::1")]
    #[case::empty_brackets("[]")]
    #[case::text_after_the_brackets("[::1]junk")]
    #[case::one_of_several("a:5433,[::1")]
    #[case::the_first_of_several("[::1,b:5")]
    #[case::a_full_width_at_sign_after_an_address("[::1]:1\u{ff20}db")]
    #[case::a_bracket_in_the_port("db:54[33")]
    #[case::a_full_width_at_sign_after_a_port("db:1\u{ff20}db")]
    #[case::a_full_width_at_sign_after_a_name("a:1,db\u{ff20}db")]
    fn a_malformed_server_is_refused_without_the_url(#[case] server: &str) {
        let refused = rewrite(&format!("postgresql://u@{server}/x"))
            .map(|_| ())
            .unwrap_err();

        assert_eq!(
            refused.to_string(),
            "the database URL for migrations names a server libpq cannot read"
        );
    }

    #[test]
    fn keywords_are_left_to_libpq() {
        assert!(rewrite("host=db sslmode=require").unwrap().is_none());
    }
}
