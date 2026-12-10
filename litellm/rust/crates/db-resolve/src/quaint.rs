//! The url quaint connects with, for a url that spells TLS in libpq's format. quaint is the connector inside
//! Prisma's Rust engines, so its format is what the Prisma client and CLI read. It reads only
//! `sslmode=disable|prefer|require`, takes its CA from `sslcert` and verifies only under `sslaccept=strict`,
//! so it drops libpq's `sslrootcert` and reads `verify-ca` and `verify-full` as `prefer`.

use std::fmt;

use crate::{
    endpoint::{Rule, fold, setting},
    render,
    source::{Authority, DEFAULT_PORT, DatabaseUrl, Key, Query, SslModeText},
    tls::{Requested, SslAccept, Tls},
};

/// What a host sets on the url Prisma connects with: pairs over or under what the url pins, and the server
/// timeouts `options` carries unless the url already sets them, in milliseconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overlay {
    pub pairs: Vec<(String, Rule<String>)>,
    pub session_timeouts: Vec<(&'static str, i64)>,
}

impl Overlay {
    fn apply(&self, url: &DatabaseUrl) -> DatabaseUrl {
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

/// What the rewrite adds after the url's own pairs: one `sslcert` per CA the host pinned, the `sslaccept`
/// quaint verifies under, and a `libpq_sslmode=verify-ca` per chain-only mode, which quaint discards and the
/// Rust pool reads.
#[derive(Debug, Default)]
struct QuaintTls {
    sslcerts: Vec<String>,
    accept: Option<SslAccept>,
    chain_only: usize,
}

/// What quaint connects with, rendered as its url by `Display`.
#[derive(Debug)]
pub struct ConnectOptions {
    authority: Authority,
    pairs: Vec<(String, String)>,
    tls: QuaintTls,
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let verify_ca: &'static str = SslModeText::VerifyCa.into();
        let added = self
            .tls
            .sslcerts
            .iter()
            .map(|path| (Key::Sslcert, path.as_str()))
            .chain(
                self.tls
                    .accept
                    .map(|accept| (Key::Sslaccept, accept.into())),
            )
            .chain(std::iter::repeat_n(
                (Key::LibpqSslmode, verify_ca),
                self.tls.chain_only,
            ))
            .map(|(key, value)| (<&'static str>::from(key), value));
        render::write_url(
            formatter,
            &self.authority,
            self.pairs
                .iter()
                .map(|(name, value)| (name.as_str(), value.as_str()))
                .chain(added),
        )
    }
}

/// The options before the host pins its CAs. `root_certs` are the CAs a host may narrow down before handing
/// them to quaint, which loads one certificate from `sslcert`.
#[derive(Debug)]
pub struct Unpinned {
    options: ConnectOptions,
    pub root_certs: Vec<RootCert>,
}

impl Unpinned {
    /// One `sslcert` per entry of `root_certs`, as the host resolved it.
    pub fn pin(self, sslcerts: Vec<String>) -> ConnectOptions {
        ConnectOptions {
            tls: QuaintTls {
                sslcerts,
                ..self.options.tls
            },
            ..self.options
        }
    }
}

/// A url that asks for no libpq verification keeps its pairs as written. Otherwise every `verify-*` mode
/// becomes `require`, every `sslrootcert` becomes an `sslcert` unless the url pins one, `sslaccept=strict` is
/// added unless the url pins an `sslaccept`, and each `sslmode=verify-ca` is kept as
/// `libpq_sslmode=verify-ca`. Every other pair is kept as it is. `overlay` applies first, so a TLS key it adds
/// is rewritten like one the url wrote.
pub fn connect_options(url: &DatabaseUrl, overlay: &Overlay) -> Unpinned {
    let url = &overlay.apply(url);
    let query = &url.query;
    let names = |key: Key| query.pairs().any(|(name, _)| name.parse() == Ok(key));
    let pairs = query
        .pairs()
        .map(|(name, value)| (name.to_owned(), value.to_owned()));
    if !query.pairs().any(|pair| libpq_check(pair).is_some()) && !names(Key::Sslrootcert) {
        return Unpinned {
            options: ConnectOptions {
                authority: url.authority.clone(),
                pairs: pairs.collect(),
                tls: QuaintTls::default(),
            },
            root_certs: Vec::new(),
        };
    }
    // The old writer rewrites every verifying pair, even an earlier duplicate overridden by disable.
    let (mode, accept) = match query.ssl_mode() {
        SslModeText::VerifyCa | SslModeText::VerifyFull => quaint_tls(&url.tls),
        _ => (SslModeText::Require, Some(SslAccept::Strict)),
    };
    let port = url
        .authority
        .port
        .filter(|port| *port != 0)
        .unwrap_or(DEFAULT_PORT);
    let root_certs = query
        .pairs()
        .filter(|(name, _)| name.parse() == Ok(Key::Sslrootcert) && !names(Key::Sslcert))
        .map(|(_, path)| RootCert {
            path: path.to_owned(),
            host: url.authority.host.clone(),
            port,
        })
        .collect();
    let kept = query
        .pairs()
        .filter(|(name, _)| name.parse() != Ok(Key::Sslrootcert))
        .map(|(name, value)| match libpq_check((name, value)) {
            Some(_) => (name.to_owned(), <&str>::from(mode).to_owned()),
            None => (name.to_owned(), value.to_owned()),
        })
        .collect();
    Unpinned {
        options: ConnectOptions {
            authority: url.authority.clone(),
            pairs: kept,
            tls: QuaintTls {
                sslcerts: Vec::new(),
                accept: accept.filter(|_| !names(Key::Sslaccept)),
                chain_only: query
                    .pairs()
                    .filter(|pair| libpq_check(*pair) == Some(SslModeText::VerifyCa))
                    .count(),
            },
        },
        root_certs,
    }
}

/// Quaint verifies either always or only if the server offers TLS. Chain-only verification narrows to a
/// hostname check because quaint cannot check only the chain.
fn quaint_tls(requested: &Requested) -> (SslModeText, Option<SslAccept>) {
    match requested {
        Requested::Tls(Tls::Off) => (SslModeText::Disable, None),
        Requested::Tls(Tls::IfOffered) => {
            (SslModeText::Prefer, Some(SslAccept::AcceptInvalidCerts))
        }
        Requested::Tls(Tls::Required(None)) => {
            (SslModeText::Require, Some(SslAccept::AcceptInvalidCerts))
        }
        Requested::Tls(Tls::Required(Some(_))) => (SslModeText::Require, Some(SslAccept::Strict)),
        Requested::QuaintVerifyIfOffered(_) => (SslModeText::Prefer, Some(SslAccept::Strict)),
    }
}

/// The verifying mode an `sslmode` pair spells, which only libpq reads as one.
fn libpq_check((name, value): (&str, &str)) -> Option<SslModeText> {
    let mode = (name.parse() == Ok(Key::Sslmode))
        .then(|| value.parse().ok())
        .flatten()?;
    matches!(mode, SslModeText::VerifyCa | SslModeText::VerifyFull).then_some(mode)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use url::{Position, Url, form_urlencoded};

    use super::{Overlay, RootCert, Unpinned};
    use crate::{DatabaseUrl, Rule, Setting, source::Query, tls::Requested};

    fn connect_options(url: &str) -> Unpinned {
        overlaid(url, &Overlay::default())
    }

    fn overlaid(url: &str, overlay: &Overlay) -> Unpinned {
        super::connect_options(&DatabaseUrl::parse(Setting::DatabaseUrl, url).unwrap(), overlay)
    }

    fn rendered(url: &str) -> String {
        let rewrite = connect_options(url);
        let sslcerts = vec!["/pinned.pem".to_owned(); rewrite.root_certs.len()];
        rewrite.pin(sslcerts).to_string()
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
    #[case::already_rewritten_verify_ca(
        "?sslmode=require&sslaccept=strict&sslcert=/ca.pem&libpq_sslmode=verify-ca"
    )]
    #[case::a_mode_spelled_in_another_case("?sslmode=VERIFY-FULL")]
    fn a_url_quaint_already_reads_keeps_its_pairs(#[case] query: &str) {
        let url = format!("{BASE}{query}");

        assert_eq!(read(&rendered(&url)), read(&url));
    }

    #[rstest]
    #[case::verify_full_with_root_cert(
        "?schema=tenant&sslmode=verify-full&sslrootcert=/bundle.pem&connection_limit=5",
        "?schema=tenant&sslmode=require&connection_limit=5&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::verify_ca_keeps_chain_only_for_the_native_pool(
        "?sslmode=verify-ca",
        "?sslmode=require&sslaccept=strict&libpq_sslmode=verify-ca"
    )]
    #[case::root_cert_alone_verifies(
        "?sslrootcert=/bundle.pem",
        "?sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::pinned_quaint_keys_win(
        "?sslmode=verify-full&sslrootcert=/ignored.pem&sslcert=/operator.pem&sslaccept=accept_invalid_certs",
        "?sslmode=require&sslcert=%2Foperator.pem&sslaccept=accept_invalid_certs"
    )]
    #[case::an_operator_marker_is_kept(
        "?sslrootcert=/bundle.pem&libpq_sslmode=verify-full",
        "?libpq_sslmode=verify-full&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_mode(
        "?sslmode=verify-full\n",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::every_repeated_mode_is_rewritten(
        "?sslmode=verify-full&sslmode=allow",
        "?sslmode=require&sslmode=allow&sslaccept=strict"
    )]
    #[case::every_verify_ca_gets_a_marker(
        "?sslmode=verify-ca&sslmode=verify-ca",
        "?sslmode=require&sslmode=require&sslaccept=strict&libpq_sslmode=verify-ca&libpq_sslmode=verify-ca"
    )]
    #[case::every_root_cert_becomes_a_cert(
        "?sslrootcert=/a.pem&sslrootcert=/b.pem",
        "?sslcert=%2Fpinned.pem&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::an_empty_root_cert_still_verifies(
        "?sslmode=require&sslrootcert=",
        "?sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    fn libpq_tls_is_rewritten_into_quaint_keys(#[case] query: &str, #[case] expected: &str) {
        assert_eq!(
            read(&rendered(&format!("{BASE}{query}"))),
            read(&format!("{BASE}{expected}"))
        );
    }

    #[rstest]
    #[case::libpq_dialect(
        "postgresql://u:p@DB.example.com:6543/litellm?sslmode=verify-full&sslrootcert=/ca.pem&schema=s",
        "postgresql://u:p@db.example.com:6543/litellm?sslmode=require&schema=s&sslcert=%2Fpinned.pem&sslaccept=strict"
    )]
    #[case::quaint_dialect(
        "postgres://u:p@db/litellm?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgres://u:p@db/litellm?sslmode=require&sslcert=%2Fca.pem&sslaccept=strict"
    )]
    #[case::ipv6(
        "postgresql://u@[0:0:0:0:0:0:0:1]:5433/x?sslmode=verify-ca",
        "postgresql://u@[::1]:5433/x?sslmode=require&sslaccept=strict&libpq_sslmode=verify-ca"
    )]
    #[case::socket_host(
        "postgresql://u@localhost/x?host=/run/postgresql&sslrootcert=/ca.pem",
        "postgresql://u@localhost/x?host=%2Frun%2Fpostgresql&sslcert=%2Fpinned.pem&sslaccept=strict"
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
        "postgresql://u@db/x?schema=a&schema=b&sslmode=require&sslmode=require&sslaccept=strict"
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
        let rewrite = connect_options(&format!("{url}?sslrootcert=/bundle.pem"));

        assert_eq!(
            rewrite.root_certs,
            vec![RootCert {
                path: "/bundle.pem".to_owned(),
                host: host.to_owned(),
                port,
            }]
        );
    }

    #[rstest]
    fn the_rewrite_reads_the_same_and_carries_only_keys_quaint_reads(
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
        let sslcerts = rewrite
            .root_certs
            .iter()
            .map(|root| root.path.clone())
            .collect();
        let rendered = rewrite.pin(sslcerts).to_string();

        assert_eq!(tls(&rendered), tls(&original));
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
        let rewrite = overlaid(url, overlay);
        let sslcerts = vec!["/pinned.pem".to_owned(); rewrite.root_certs.len()];
        rewrite.pin(sslcerts).to_string()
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
    #[case::an_added_tls_key_is_rewritten_for_quaint(
        "?sslrootcert=/ca.pem",
        &[("sslmode", Rule::UnderUrl("verify-full"))],
        "?sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict"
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
