//! The url quaint connects with, for a url that spells TLS in libpq's format. quaint is the connector inside
//! Prisma's Rust engines, so its format is what the Prisma client and CLI read. It reads only
//! `sslmode=disable|prefer|require`, takes its CA from `sslcert` and verifies only under `sslaccept=strict`,
//! so it drops libpq's `sslrootcert` and reads `verify-ca` and `verify-full` as `prefer`.

use std::fmt;

use crate::{
    Error,
    endpoint::{Rule, fold, setting},
    render,
    source::{Authority, DatabaseUrl, Key, Query, SslModeText},
    tls::{Requested, Roots, SslAccept, Tls, Verify},
};

/// Prisma's pool settings a host sets on a url: pairs over or under what the url pins, and the server timeouts
/// `options` carries unless the url already sets them, in milliseconds. The url keeps its own TLS spelling.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overlay {
    pub pairs: Vec<(String, Rule<String>)>,
    pub session_timeouts: Vec<(&'static str, i64)>,
}

impl Overlay {
    pub fn apply(&self, url: &DatabaseUrl) -> DatabaseUrl {
        let query = self
            .pairs
            .iter()
            .fold(url.query.clone(), |query, (name, rule)| match rule {
                Rule::OverUrl(value) => query.over(name, value),
                Rule::UnderUrl(value) => query.under(name, value),
            });
        DatabaseUrl::from_fields(
            url.setting,
            url.authority.clone(),
            with_session_timeouts(query, &self.session_timeouts),
        )
    }
}

/// Postgres applies the last `-c` for a setting, so one the url pins in any spelling the backend accepts is
/// left alone rather than overridden.
fn with_session_timeouts(query: Query, timeouts: &[(&'static str, i64)]) -> Query {
    let pinned = query.get(Key::Options).unwrap_or_default().to_owned();
    let named: Vec<String> = shlex::split(&pinned)
        .map(|tokens| {
            fold(&tokens)
                .iter()
                .filter_map(|token| setting(token))
                .map(|(name, _)| name)
                .collect()
        })
        .unwrap_or_default();
    let added: Vec<String> = timeouts
        .iter()
        .filter(|(name, _)| !named.iter().any(|set| set == name))
        .map(|(name, milliseconds)| format!("-c {name}={milliseconds}"))
        .collect();
    if added.is_empty() {
        return query;
    }
    let options = std::iter::once(pinned)
        .filter(|pinned| !pinned.is_empty())
        .chain(added)
        .collect::<Vec<_>>()
        .join(" ");
    query.over(Key::Options.into(), &options)
}

/// A CA file the url names, and the server a host narrows it down against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootCert {
    pub path: String,
    pub host: String,
    pub port: u16,
}

/// The modes quaint reads from `sslmode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum SslMode {
    Disable,
    Prefer,
    Require,
}

/// The TLS keys quaint reads, written from the `Requested` a url means so that quaint verifies what the Rust
/// pool verifies.
#[derive(Clone, Debug, PartialEq, Eq)]
struct QuaintTls {
    sslmode: SslMode,
    sslaccept: Option<SslAccept>,
    sslcert: Option<String>,
}

impl From<&Requested> for QuaintTls {
    fn from(request: &Requested) -> Self {
        let (sslmode, verify) = match request {
            Requested::Tls(Tls::Off) => {
                return Self {
                    sslmode: SslMode::Disable,
                    sslaccept: None,
                    sslcert: None,
                };
            }
            Requested::Tls(Tls::IfOffered) => (SslMode::Prefer, None),
            Requested::Tls(Tls::Required(verify)) => (SslMode::Require, verify.as_ref()),
            Requested::QuaintVerifyIfOffered(verify) => (SslMode::Prefer, Some(verify)),
        };
        let sslcert = match verify {
            Some(Verify::Chain(file) | Verify::ChainAndHost(Roots::File(file))) => {
                Some(file.0.to_string_lossy().into_owned())
            }
            _ => None,
        };
        Self {
            sslmode,
            sslaccept: Some(if verify.is_some() {
                SslAccept::Strict
            } else {
                SslAccept::AcceptInvalidCerts
            }),
            sslcert,
        }
    }
}

impl QuaintTls {
    fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        [
            (Key::Sslmode, Some(<&'static str>::from(self.sslmode))),
            (Key::Sslcert, self.sslcert.as_deref()),
            (Key::Sslaccept, self.sslaccept.map(<&'static str>::from)),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((<&'static str>::from(key), value?)))
    }
}

/// What quaint connects with, rendered as its url by `Display`.
#[derive(Debug)]
pub struct ConnectOptions {
    authority: Authority,
    pairs: Vec<(String, String)>,
    tls: Option<QuaintTls>,
}

impl ConnectOptions {
    fn query_pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.pairs
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .chain(self.tls.iter().flat_map(|tls| tls.pairs()))
    }
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        render::write_url(formatter, &self.authority, self.query_pairs())
    }
}

/// The options before the host pins its CA. `root_cert` is the CA a host may narrow down before handing it to
/// quaint, which loads one certificate from `sslcert`.
#[derive(Debug)]
pub struct Unpinned {
    options: ConnectOptions,
    pub root_cert: Option<RootCert>,
}

impl Unpinned {
    /// `sslcert` as the host resolved `root_cert`.
    pub fn pin(self, sslcert: Option<String>) -> ConnectOptions {
        ConnectOptions {
            tls: self
                .options
                .tls
                .map(|tls| QuaintTls { sslcert, ..tls }),
            ..self.options
        }
    }
}

/// A url that asks libpq for no check quaint would skip keeps its pairs as written. Otherwise the keys that
/// name the server's trust are dropped and written again as `QuaintTls` from the TLS the url means. A
/// chain-only check also covers the hostname in quaint, which cannot check only the chain. Every other pair is
/// kept as it is. A libpq client certificate is refused, since quaint would read its `sslcert` as a CA.
pub fn connect_options(url: &DatabaseUrl) -> Result<Unpinned, Error> {
    url.check_identity()?;
    Ok(rewrite(url))
}

pub(crate) fn rewrite(url: &DatabaseUrl) -> Unpinned {
    let query = &url.query;
    let tls = spelled_for_libpq(query).then(|| QuaintTls::from(&url.tls));
    let root_cert = tls
        .as_ref()
        .and_then(|tls| tls.sslcert.clone())
        .map(|path| {
            let (host, port) = url.pin_target();
            RootCert { path, host, port }
        });
    let pairs = query
        .pairs()
        .filter(|(name, _)| tls.is_none() || !name.parse().is_ok_and(Key::names_server_trust))
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
    Unpinned {
        options: ConnectOptions {
            authority: url.authority.clone(),
            pairs,
            tls,
        },
        root_cert,
    }
}

/// Whether the url asks libpq for a check quaint would not make: a verifying mode or a root certificate.
fn spelled_for_libpq(query: &Query) -> bool {
    let verifying = matches!(
        query.ssl_mode(),
        SslModeText::VerifyCa | SslModeText::VerifyFull
    );
    verifying || query.get(Key::Sslrootcert).is_some()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use url::{Position, Url, form_urlencoded};

    use super::{Overlay, RootCert, Unpinned};
    use crate::{
        DatabaseUrl, Rule, Setting,
        source::Query,
        tls::{Requested, Roots, Tls, Verify},
    };

    fn connect_options(url: &str) -> Unpinned {
        super::connect_options(&DatabaseUrl::parse(Setting::DatabaseUrl, url).unwrap()).unwrap()
    }

    #[rstest]
    #[case::a_named_key("sslkey=/client.key&sslcert=/client.pem")]
    #[case::a_libpq_only_option("sslsni=1&sslcert=/client.pem")]
    fn a_libpq_client_certificate_cannot_be_written_as_a_quaint_ca(#[case] query: &str) {
        let url = DatabaseUrl::parse(Setting::DatabaseUrl, &format!("{BASE}?{query}")).unwrap();

        assert!(matches!(
            super::connect_options(&url),
            Err(crate::Error::LibpqIdentity { .. })
        ));
    }

    fn rendered(url: &str) -> String {
        let rewrite = connect_options(url);
        let sslcert = rewrite.root_cert.as_ref().map(|_| "/pinned.pem".to_owned());
        rewrite.pin(sslcert).to_string()
    }

    fn quaint_checks_the_host_too(tls: Requested) -> Requested {
        match tls {
            Requested::Tls(Tls::Required(Some(Verify::Chain(file)))) => {
                Requested::Tls(Tls::Required(Some(Verify::ChainAndHost(Roots::File(file)))))
            }
            other => other,
        }
    }

    const BASE: &str = "postgresql://u@db.example.com:6543/litellm";

    fn tls(url: &str) -> Requested {
        Requested::read(&Query::from_url(&Url::parse(url).unwrap()))
    }

    /// A url as quaint reads it: everything before the query and the decoded pairs in order.
    fn read(url: &str) -> (String, Vec<(String, String)>) {
        let url = Url::parse(url).unwrap();
        (
            url[..Position::AfterPath].to_owned(),
            url.query_pairs().into_owned().collect(),
        )
    }

    #[rstest]
    #[case::no_query("")]
    #[case::no_tls("?connection_limit=5")]
    #[case::quaint_strict("?sslmode=require&sslcert=/ca.pem&sslaccept=strict")]
    #[case::a_mode_spelled_in_another_case("?sslmode=VERIFY-FULL")]
    #[case::a_verifying_mode_a_later_mode_replaces("?sslmode=verify-full&sslmode=allow")]
    #[case::an_empty_root_cert("?sslmode=require&sslrootcert=")]
    fn a_url_that_asks_libpq_for_no_check_keeps_its_pairs(#[case] query: &str) {
        let url = format!("{BASE}{query}");

        assert_eq!(read(&rendered(&url)), read(&url));
    }

    #[rstest]
    #[case::verify_full_with_root_cert(
        "?schema=tenant&sslmode=verify-full&sslrootcert=/bundle.pem&connection_limit=5",
        "?schema=tenant&connection_limit=5&sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::verify_ca_checks_the_hostname_too(
        "?sslmode=verify-ca",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::root_cert_alone_verifies_if_tls_is_offered(
        "?sslrootcert=/bundle.pem",
        "?sslmode=prefer&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::the_last_root_cert_is_the_one_read(
        "?sslrootcert=/a.pem&sslrootcert=/b.pem",
        "?sslmode=prefer&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::the_system_roots_are_not_a_file(
        "?sslmode=verify-full&sslrootcert=system",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::the_system_roots_without_a_mode_require_tls(
        "?sslrootcert=system",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::the_system_roots_under_prefer_require_tls(
        "?sslmode=prefer&sslrootcert=system",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::a_pinned_accept_mode_wins_and_needs_no_ca(
        "?sslmode=verify-full&sslrootcert=/ignored.pem&sslcert=/operator.pem&sslaccept=accept_invalid_certs",
        "?sslmode=require&sslaccept=accept_invalid_certs"
    )]
    #[case::a_mode_neither_format_knows_requires_tls_to_verify(
        "?sslmode=allow&sslrootcert=/bundle.pem",
        "?sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::disabled_tls_carries_no_check(
        "?sslmode=disable&sslrootcert=/bundle.pem",
        "?sslmode=disable"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_mode(
        "?sslmode=verify-full\n",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::a_trailing_space_is_not_part_of_the_mode(
        "?sslmode=verify-full ",
        "?sslmode=require&sslaccept=strict"
    )]
    fn tls_is_written_again_in_the_keys_quaint_reads(#[case] query: &str, #[case] expected: &str) {
        assert_eq!(
            read(&rendered(&format!("{BASE}{query}"))),
            read(&format!("{BASE}{expected}"))
        );
    }

    #[rstest]
    #[case::libpq_dialect(
        "postgresql://u:p@DB.example.com:6543/litellm?sslmode=verify-full&sslrootcert=/ca.pem&schema=s",
        "postgresql://u:p@db.example.com:6543/litellm?schema=s&sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::quaint_dialect(
        "postgres://u:p@db/litellm?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgres://u:p@db/litellm?sslmode=require&sslcert=%2Fca.pem&sslaccept=strict"
    )]
    #[case::ipv6(
        "postgresql://u@[0:0:0:0:0:0:0:1]:5433/x?sslmode=verify-ca",
        "postgresql://u@[::1]:5433/x?sslmode=require&sslaccept=strict"
    )]
    #[case::socket_host(
        "postgresql://u@localhost/x?host=/run/postgresql&sslrootcert=/ca.pem",
        "postgresql://u@localhost/x?host=%2Frun%2Fpostgresql&sslmode=prefer&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::tcp_host(
        "postgresql://u@ignored:5433/x?host=10.0.0.1&sslmode=disable",
        "postgresql://u@ignored:5433/x?host=10.0.0.1&sslmode=disable"
    )]
    #[case::encoded_credentials(
        "postgresql://a%20b:p%2Bw%40x+y@db/x",
        "postgresql://a%20b:p%2Bw%40x%2By@db/x"
    )]
    #[case::unknown_keys_and_spaces(
        "postgresql://u@db/x?sslcrl=/crl.pem&options=-c+a%3Db&application_name=a b",
        "postgresql://u@db/x?sslcrl=%2Fcrl.pem&options=-c%20a%3Db&application_name=a%20b"
    )]
    #[case::repeated_keys(
        "postgresql://u@db/x?schema=a&schema=b&sslmode=verify-full&sslmode=verify-full",
        "postgresql://u@db/x?schema=a&schema=b&sslmode=require&sslaccept=strict"
    )]
    #[case::empty_values(
        "postgresql://u:@db/?schema=&sslmode=",
        "postgresql://u@db/?schema=&sslmode="
    )]
    #[case::the_fragment_is_dropped(
        "postgresql://u@db/x?sslmode=verify-full#writer",
        "postgresql://u@db/x?sslmode=require&sslaccept=strict"
    )]
    fn the_url_quaint_connects_with_is_written_in_one_spelling(
        #[case] url: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(rendered(url), expected);
    }

    #[rstest]
    #[case::a_named_port("postgresql://u@DB.Example.com:6543/x", "db.example.com", 6543)]
    #[case::no_port("postgresql://u@db/x", "db", 5432)]
    #[case::port_zero("postgresql://u@db:0/x", "db", 5432)]
    #[case::an_ipv6_address("postgresql://u@[0:0:0:0:0:0:0:1]:5433/x", "::1", 5433)]
    fn a_root_cert_is_pinned_against_the_urls_server(
        #[case] url: &str,
        #[case] host: &str,
        #[case] port: u16,
    ) {
        assert_eq!(
            connect_options(&format!("{url}?sslrootcert=/bundle.pem")).root_cert,
            Some(RootCert {
                path: "/bundle.pem".to_owned(),
                host: host.to_owned(),
                port,
            })
        );
    }

    #[rstest]
    #[case::a_tcp_host_parameter(
        "postgresql://u@db.invalid:6543/litellm?host=db.example.com&sslrootcert=/b.pem",
        "db.example.com",
        6543
    )]
    #[case::a_socket_directory_keeps_the_urls_host(
        "postgresql://u@db.example.com/litellm?host=/run/pg&sslrootcert=/b.pem",
        "db.example.com",
        5432
    )]
    fn a_root_cert_is_pinned_against_the_host_a_host_parameter_names(
        #[case] url: &str,
        #[case] host: &str,
        #[case] port: u16,
    ) {
        assert_eq!(
            connect_options(url).root_cert,
            Some(RootCert {
                path: "/b.pem".to_owned(),
                host: host.to_owned(),
                port,
            })
        );
    }

    #[test]
    fn the_ca_quaint_spells_wins() {
        assert_eq!(
            connect_options(&format!(
                "{BASE}?sslmode=verify-full&sslrootcert=/b.pem&sslcert=/operator.pem"
            ))
            .root_cert
            .map(|root| root.path),
            Some("/operator.pem".to_owned())
        );
    }

    #[rstest]
    #[case::no_check("?sslmode=verify-full&sslaccept=accept_invalid_certs")]
    #[case::the_system_roots("?sslmode=verify-full")]
    #[case::disabled_tls("?sslmode=disable&sslrootcert=/b.pem")]
    fn a_url_that_verifies_against_no_file_hands_the_host_no_root_cert(#[case] query: &str) {
        assert_eq!(connect_options(&format!("{BASE}{query}")).root_cert, None);
    }

    #[rstest]
    fn the_rewrite_reads_the_same_but_for_the_hostname_and_carries_only_keys_quaint_reads(
        #[values(
            None,
            Some("disable"),
            Some("allow"),
            Some("prefer"),
            Some("require"),
            Some("verify-ca"),
            Some("verify-full")
        )]
        sslmode: Option<&str>,
        #[values(None, Some("/root.pem"))] sslrootcert: Option<&str>,
        #[values(None, Some("strict"), Some("accept_invalid_certs"))] sslaccept: Option<&str>,
        #[values(None, Some("/operator.pem"))] sslcert: Option<&str>,
    ) {
        let original = format!(
            "{BASE}?{}",
            form_urlencoded::Serializer::new(String::new())
                .extend_pairs(
                    [
                        ("sslmode", sslmode),
                        ("sslrootcert", sslrootcert),
                        ("sslaccept", sslaccept),
                        ("sslcert", sslcert),
                    ]
                    .into_iter()
                    .filter_map(|(key, value)| value.map(|value| (key, value)))
                )
                .finish()
        );
        let rewrite = connect_options(&original);
        let sslcert = rewrite.root_cert.as_ref().map(|root| root.path.clone());
        let rendered = rewrite.pin(sslcert).to_string();

        assert_eq!(tls(&rendered), quaint_checks_the_host_too(tls(&original)));
        assert!(
            Url::parse(&rendered)
                .unwrap()
                .query_pairs()
                .all(|(key, value)| key != "sslrootcert"
                    && !(key == "sslmode" && value.starts_with("verify-"))),
            "{rendered}"
        );
    }

    fn pairs(rules: &[(&str, Rule<&str>)]) -> Overlay {
        Overlay {
            pairs: rules
                .iter()
                .map(|(name, rule)| {
                    let rule = match rule {
                        Rule::OverUrl(value) => Rule::OverUrl((*value).to_owned()),
                        Rule::UnderUrl(value) => Rule::UnderUrl((*value).to_owned()),
                    };
                    ((*name).to_owned(), rule)
                })
                .collect(),
            session_timeouts: Vec::new(),
        }
    }

    fn render(url: &str, overlay: &Overlay) -> String {
        overlay
            .apply(&DatabaseUrl::parse(Setting::DatabaseUrl, url).unwrap())
            .as_written()
            .to_string()
    }

    #[rstest]
    #[case::over_replaces_the_first_and_drops_the_rest(
        "?connection_limit=3&schema=s&connection_limit=4",
        &[("connection_limit", Rule::OverUrl("7"))],
        "?connection_limit=7&schema=s"
    )]
    #[case::over_appends_a_missing_key("?schema=s", &[("pool_timeout", Rule::OverUrl("30"))], "?schema=s&pool_timeout=30")]
    #[case::under_keeps_a_pinned_value(
        "?max_idle_connection_lifetime=5",
        &[("max_idle_connection_lifetime", Rule::UnderUrl("60"))],
        "?max_idle_connection_lifetime=5"
    )]
    #[case::under_keeps_a_pinned_empty_value("?pgbouncer=", &[("pgbouncer", Rule::UnderUrl("true"))], "?pgbouncer=")]
    #[case::under_appends_a_missing_key("", &[("pgbouncer", Rule::UnderUrl("true"))], "?pgbouncer=true")]
    #[case::rules_apply_in_order(
        "",
        &[("connection_limit", Rule::OverUrl("7")), ("connection_limit", Rule::UnderUrl("9"))],
        "?connection_limit=7"
    )]
    #[case::an_added_tls_key_keeps_the_urls_spelling(
        "?sslrootcert=/ca.pem",
        &[("sslmode", Rule::UnderUrl("verify-full"))],
        "?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    fn pairs_meet_the_url_by_their_rule(
        #[case] query: &str,
        #[case] rules: &[(&str, Rule<&str>)],
        #[case] expected: &str,
    ) {
        assert_eq!(
            render(&format!("{BASE}{query}"), &pairs(rules)),
            format!("{BASE}{expected}")
        );
    }

    #[rstest]
    #[case::none_pinned("", "?options=-c%20statement_timeout%3D1500%20-c%20lock_timeout%3D200")]
    #[case::kept_after_pinned_options(
        "?options=-c%20search_path%3Dllm",
        "?options=-c%20search_path%3Dllm%20-c%20statement_timeout%3D1500%20-c%20lock_timeout%3D200"
    )]
    #[case::a_spaced_pin_wins("?options=-c%20lock_timeout%3D9", "?options=-c%20lock_timeout%3D9%20-c%20statement_timeout%3D1500")]
    #[case::a_joined_pin_wins("?options=-clock_timeout%3D9", "?options=-clock_timeout%3D9%20-c%20statement_timeout%3D1500")]
    #[case::a_long_pin_wins("?options=--lock_timeout%3D9", "?options=--lock_timeout%3D9%20-c%20statement_timeout%3D1500")]
    #[case::every_one_pinned(
        "?options=-c%20statement_timeout%3D1%20-c%20lock_timeout%3D2",
        "?options=-c%20statement_timeout%3D1%20-c%20lock_timeout%3D2"
    )]
    fn session_timeouts_ride_in_options_unless_pinned(#[case] query: &str, #[case] expected: &str) {
        let overlay = Overlay {
            pairs: Vec::new(),
            session_timeouts: vec![("statement_timeout", 1500), ("lock_timeout", 200)],
        };
        assert_eq!(
            render(&format!("{BASE}{query}"), &overlay),
            format!("{BASE}{expected}")
        );
    }
}
