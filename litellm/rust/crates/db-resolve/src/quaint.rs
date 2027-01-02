//! The url quaint connects with, for the url an operator wrote and what the host sets on it. A url may spell
//! TLS in libpq's format, which quaint does not read. quaint is the connector inside
//! Prisma's Rust engines, so its format is what the Prisma client and CLI read. It reads only
//! `sslmode=disable|prefer|require`, takes its CA from `sslcert` and verifies only under `sslaccept=strict`,
//! so it drops libpq's `sslrootcert` and reads `verify-ca` and `verify-full` as `prefer`.

use litellm_secret_value::SecretValue;

use crate::{
    Error, Expected, Setting,
    source::{Key, Query, SslModeText, WrittenUrl},
    tls::SslAccept,
};

/// What a host puts on the url beside what the operator wrote.
#[derive(Default)]
pub struct Overlay {
    pub config: Option<Config>,
    /// Pairs for the keys the url leaves out.
    pub defaults: Vec<(String, String)>,
}

/// The proxy's configuration, which wins over the url. A url read with one treats an empty value as a key it
/// leaves out. Without one, an empty value is a value the operator pinned.
#[derive(Default)]
pub struct Config {
    /// Each key with every value it takes. A key with none is removed from the url.
    pub set: Vec<(String, Vec<String>)>,
    /// Server timeouts in milliseconds, sent through `options` unless its first value sets them. `None` leaves
    /// `options` alone.
    pub session_timeouts: Option<Vec<(String, i64)>>,
}

impl Overlay {
    fn apply(&self, written: &Query) -> Query {
        let configured = match &self.config {
            Some(config) => config.apply(written),
            None => written.clone(),
        };
        let missing: Vec<_> = self
            .defaults
            .iter()
            .filter(|(name, _)| !configured.pairs().any(|(pinned, _)| pinned == name))
            .cloned()
            .collect();
        owned(configured.pairs()).chain(missing).collect()
    }
}

impl Config {
    fn apply(&self, written: &Query) -> Query {
        let options: &'static str = Key::Options.into();
        let given = || written.pairs().filter(|(_, value)| !value.is_empty());
        let with_timeouts = self.session_timeouts.as_ref().map(|timeouts| {
            let pinned = given().find(|(name, _)| *name == options);
            options_with_timeouts(pinned.map_or("", |(_, value)| value), timeouts)
        });
        let kept = given()
            .filter(|(name, _)| *name != options || with_timeouts.is_none())
            .filter(|(name, _)| !self.set.iter().any(|(set, _)| set == name));
        let timed = with_timeouts
            .iter()
            .filter(|value| !value.is_empty() && !self.set.iter().any(|(set, _)| set == options))
            .map(|value| (options.to_owned(), value.clone()));
        let set = self
            .set
            .iter()
            .flat_map(|(name, values)| values.iter().map(|value| (name.clone(), value.clone())));
        owned(kept).chain(timed).chain(set).collect()
    }
}

fn owned<'a>(
    pairs: impl Iterator<Item = (&'a str, &'a str)>,
) -> impl Iterator<Item = (String, String)> {
    pairs.map(|(name, value)| (name.to_owned(), value.to_owned()))
}

/// Postgres applies the last `-c` for a setting, so a timeout the url already sets is left out, not repeated.
fn options_with_timeouts(pinned: &str, timeouts: &[(String, i64)]) -> String {
    let added = timeouts
        .iter()
        .filter(|(name, _)| !sets(pinned, name))
        .map(|(name, milliseconds)| format!("-c {name}={milliseconds}"));
    std::iter::once(pinned.to_owned())
        .filter(|pinned| !pinned.is_empty())
        .chain(added)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether `options` sets `name` as `-c name=`, `-cname=` or `--name=`.
fn sets(options: &str, name: &str) -> bool {
    options
        .match_indices(&format!("{name}="))
        .map(|(at, _)| &options[..at])
        .any(|before| before.ends_with("--") || before.trim_end().ends_with("-c"))
}

/// A CA file the url names, and the server a host narrows it down against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootCert {
    pub path: String,
    pub host: String,
    pub port: u16,
}

/// A url whose libpq TLS keys are rewritten, before the host pins its CAs. `root_certs` are the CAs a host may
/// narrow down before handing them to quaint, which loads one certificate from `sslcert`.
#[derive(Debug)]
pub struct Unpinned {
    url: WrittenUrl,
    kept: Query,
    added: Vec<(Key, &'static str)>,
    pub root_certs: Vec<RootCert>,
}

impl Unpinned {
    /// The url quaint connects with, naming one `sslcert` per entry of `root_certs` as the host resolved it.
    pub fn pin(self, sslcerts: Vec<String>) -> SecretValue {
        let sslcerts = sslcerts
            .into_iter()
            .map(|path| (Key::Sslcert.to_string(), path));
        let added = self
            .added
            .iter()
            .map(|(key, value)| (key.to_string(), (*value).to_owned()));
        let query: Query = owned(self.kept.pairs())
            .chain(sslcerts)
            .chain(added)
            .collect();
        SecretValue::new(self.url.with_query(&query).to_string())
    }
}

/// The rewrite of `url`, read from the variable `setting` names, or `None` when it asks for no libpq
/// verification and `overlay` changes nothing, so quaint reads it as the operator wrote it. `overlay` applies
/// first, so a TLS key it adds is rewritten like one the url wrote. Every `verify-*` mode becomes `require`, every
/// `sslrootcert` becomes an `sslcert` unless the url pins one, `sslaccept=strict` is added unless the url pins
/// an `sslaccept`, and each `sslmode=verify-ca` is kept as `libpq_sslmode=verify-ca`, which quaint discards
/// and the Rust pool reads. Every other pair keeps its value and order, and everything outside the query is kept
/// as written, whether or not the pool can read it.
pub fn rewrite(setting: Setting, url: &str, overlay: &Overlay) -> Result<Option<Unpinned>, Error> {
    let Some(url) = WrittenUrl::cut(url) else {
        return Ok(None);
    };
    let written = Query::parse(url.query());
    let query = overlay.apply(&written);
    let names = |key: Key| query.pairs().any(|(name, _)| name.parse() == Ok(key));
    if !query.pairs().any(|pair| libpq_check(pair).is_some()) && !names(Key::Sslrootcert) {
        return Ok((query != written).then_some(Unpinned {
            url,
            kept: query,
            added: Vec::new(),
            root_certs: Vec::new(),
        }));
    }
    let root_certs = query
        .pairs()
        .filter(|(name, _)| name.parse() == Ok(Key::Sslrootcert) && !names(Key::Sslcert))
        .map(|(_, path)| {
            let (host, port) = url.host_and_port().ok_or_else(|| Error::Invalid {
                setting: format!("{setting} server"),
                expected: Expected::Server,
            })?;
            Ok(RootCert {
                path: path.to_owned(),
                host,
                port,
            })
        })
        .collect::<Result<_, Error>>()?;
    let require: &'static str = SslModeText::Require.into();
    let kept = query
        .pairs()
        .filter(|(name, _)| name.parse() != Ok(Key::Sslrootcert))
        .map(|(name, value)| match libpq_check((name, value)) {
            Some(_) => (name, require.to_owned()),
            None => (name, value.to_owned()),
        })
        .collect();
    let strict = (!names(Key::Sslaccept)).then(|| (Key::Sslaccept, SslAccept::Strict.into()));
    let chain_only = query
        .pairs()
        .filter_map(libpq_check)
        .filter(|mode| *mode == SslModeText::VerifyCa)
        .map(|mode| (Key::LibpqSslmode, mode.into()));
    Ok(Some(Unpinned {
        added: strict.into_iter().chain(chain_only).collect(),
        kept,
        root_certs,
        url,
    }))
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

    use super::{Config, Overlay, RootCert, Unpinned};
    use crate::{Setting, source::Query, tls::Requested};

    fn rewrite(url: &str) -> Option<Unpinned> {
        super::rewrite(Setting::DatabaseUrl, url, &Overlay::default()).unwrap()
    }

    fn rendered(url: &str) -> String {
        rewrite(url).map_or_else(
            || url.to_owned(),
            |unpinned| {
                let sslcerts = vec!["/pinned.pem".to_owned(); unpinned.root_certs.len()];
                unpinned.pin(sslcerts).expose().to_owned()
            },
        )
    }

    const BASE: &str = "postgresql://u@db.example.com:6543/litellm";

    fn tls(url: &str) -> Requested {
        Requested::read(&Query::parse(
            Url::parse(url).unwrap().query().unwrap_or_default(),
        ))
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
    #[case::a_trailing_carriage_return_is_not_part_of_the_mode(
        "?sslmode=verify-full\r",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::every_other_pair_keeps_its_value(
        "?schema=&schema=Tenant%20&sslcrl=/crl.pem&options=-c+a%3Db&sslmode=verify-full",
        "?schema=&schema=Tenant%20&sslcrl=%2Fcrl.pem&options=-c%20a%3Db&sslmode=require&sslaccept=strict"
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
    fn everything_but_the_query_reaches_quaint_as_written(
        #[values(
            "postgresql://u@db/a$b+c:d@e=f,g",
            "postgresql://u@db/my%24db",
            "postgresql://u@db/caf%E9",
            "postgresql://u@db//x",
            "postgresql://u@db",
            "postgresql://u@db/",
            "postgresql://u:@db/x",
            "postgresql://%FF@db/x",
            "postgresql://a+b@db/x",
            "postgresql://u@DB.example.com:6543/x",
            "postgresql://u@[0:0:0:0:0:0:0:1]:5433/x",
            "postgresql://u@[fe80::1%25eth0]:5433/x",
            "postgresql://u@%2FRun%2Fpg/x",
            "postgresql://u@/x",
            "postgresql://db/x",
            "postgresql:/x",
            "//u@db/x"
        )]
        head: &str,
        #[values(
            ("", ""),
            ("?schema=a+b", "?schema=a+b"),
            ("?sslrootcert=/ca.pem", "?sslcert=%2Fpinned.pem&sslaccept=strict"),
            ("?sslmode=verify-full#writer", "?sslmode=require&sslaccept=strict#writer"),
            ("?sslmode=verify-full#", "?sslmode=require&sslaccept=strict"),
            (
                "?a=%23b%26c%2541%2Be;f&sslmode=verify-full",
                "?a=%23b%26c%2541%2Be%3Bf&sslmode=require&sslaccept=strict"
            )
        )]
        query: (&str, &str),
    ) {
        let (written, expected) = query;

        assert_eq!(
            rendered(&format!("{head}{written}")),
            format!("{head}{expected}")
        );
    }

    #[rstest]
    #[case::quaint_strict("postgresql://u@db/x?sslmode=require&sslcert=/ca.pem&sslaccept=strict")]
    #[case::a_mode_spelled_in_another_case("postgresql://u@db/x?sslmode=VERIFY-FULL")]
    #[case::keywords_instead_of_a_url("host=db sslmode=verify-full")]
    fn text_with_no_libpq_tls_to_rewrite_is_left_alone(#[case] text: &str) {
        assert!(rewrite(text).is_none());
    }

    #[rstest]
    #[case::several_ports("a:1,b:2")]
    #[case::a_signed_port("db:+5433")]
    #[case::a_name_in_brackets("[foo]")]
    #[case::text_after_the_brackets("[::1]junk")]
    #[case::an_open_bracket("[::1")]
    #[case::a_stray_bracket("db]")]
    #[case::a_full_width_at_sign("db\u{ff20}x")]
    #[case::an_encoded_digit_in_the_port("db:54%33")]
    #[case::a_port_out_of_range("db:70000")]
    #[case::an_address_with_no_version("[v.a]")]
    #[case::a_version_that_is_not_hexadecimal("[vg.a]")]
    #[case::a_version_with_no_address("[v1.]")]
    fn a_server_no_ca_can_be_pinned_against_is_refused_by_name(#[case] server: &str) {
        let refused = super::rewrite(
            Setting::DirectUrl,
            &format!("postgresql://u@{server}/x?sslrootcert=/ca.pem"),
            &Overlay::default(),
        )
        .map(|_| ())
        .unwrap_err();

        assert_eq!(
            refused.to_string(),
            "invalid database setting DIRECT_URL server: expected one host and an optional port number"
        );
    }

    #[rstest]
    #[case::a_named_port("postgresql://u@DB.Example.com:6543/x", "db.example.com", 6543)]
    #[case::an_ipv6_zone_keeps_its_case(
        "postgresql://u@[FE80::1%25En0]:5433/x",
        "fe80::1%25En0",
        5433
    )]
    #[case::no_port("postgresql://u@db/x", "db", 5432)]
    #[case::port_zero("postgresql://u@db:0/x", "db", 5432)]
    #[case::an_ipv6_address("postgresql://u@[::1]:5433/x", "::1", 5433)]
    #[case::an_ipv6_zone("postgresql://u@[fe80::1%25eth0]/x", "fe80::1%25eth0", 5432)]
    #[case::no_host("postgresql://u@/x", "", 5432)]
    #[case::several_hosts_and_no_port("postgresql://u@a,b/x", "a,b", 5432)]
    #[case::an_address_after_ipv6("postgresql://u@[v1.A]:6/x", "v1.a", 6)]
    #[case::a_bracket_in_an_ipv6_zone("postgresql://u@[fe80::1%25e[0]/x", "fe80::1%25e[0", 5432)]
    fn a_root_cert_is_pinned_against_the_urls_server(
        #[case] url: &str,
        #[case] host: &str,
        #[case] port: u16,
    ) {
        let unpinned = rewrite(&format!("{url}?sslrootcert=/bundle.pem")).unwrap();

        assert_eq!(
            unpinned.root_certs,
            vec![RootCert {
                path: "/bundle.pem".to_owned(),
                host: host.to_owned(),
                port,
            }]
        );
    }

    #[test]
    fn each_ca_path_is_handed_over_and_written_back_as_the_url_names_it() {
        let unpinned = rewrite(&format!(
            "{BASE}?sslrootcert=/Certs/My%20CA.pem%20&sslrootcert=/b.pem"
        ))
        .unwrap();
        let paths: Vec<String> = unpinned
            .root_certs
            .iter()
            .map(|root| root.path.clone())
            .collect();

        assert_eq!(paths, ["/Certs/My CA.pem ", "/b.pem"]);
        assert_eq!(
            unpinned.pin(paths).expose(),
            format!("{BASE}?sslcert=%2FCerts%2FMy%20CA.pem%20&sslcert=%2Fb.pem&sslaccept=strict")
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
        let rendered = match rewrite(&original) {
            Some(unpinned) => {
                let sslcerts = unpinned
                    .root_certs
                    .iter()
                    .map(|root| root.path.clone())
                    .collect();
                unpinned.pin(sslcerts).expose().to_owned()
            }
            None => original.clone(),
        };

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

    fn owned(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        super::owned(pairs.iter().copied()).collect()
    }

    fn overlaid(url: &str, overlay: &Overlay) -> String {
        super::rewrite(Setting::DatabaseUrl, url, overlay)
            .unwrap()
            .map_or_else(
                || url.to_owned(),
                |unpinned| {
                    let sslcerts = vec!["/pinned.pem".to_owned(); unpinned.root_certs.len()];
                    unpinned.pin(sslcerts).expose().to_owned()
                },
            )
    }

    #[rstest]
    #[case::replaces_every_value(
        "?connection_limit=3&schema=s&connection_limit=4",
        "?schema=s&connection_limit=7&pgbouncer=true"
    )]
    #[case::an_empty_value_is_left_out("?schema=&pgbouncer=", "?connection_limit=7&pgbouncer=true")]
    #[case::a_pinned_default_stays("?pgbouncer=false", "?pgbouncer=false&connection_limit=7")]
    #[case::options_are_left_alone(
        "?options=-ca%3D1&options=-cb%3D2",
        "?options=-ca%3D1&options=-cb%3D2&connection_limit=7&pgbouncer=true"
    )]
    fn the_configuration_wins_over_the_url_and_defaults_lose(
        #[case] query: &str,
        #[case] expected: &str,
    ) {
        let overlay = Overlay {
            config: Some(Config {
                set: vec![("connection_limit".to_owned(), vec!["7".to_owned()])],
                session_timeouts: None,
            }),
            defaults: owned(&[("connection_limit", "9"), ("pgbouncer", "true")]),
        };

        assert_eq!(
            overlaid(&format!("{BASE}{query}"), &overlay),
            format!("{BASE}{expected}")
        );
    }

    #[rstest]
    #[case::missing("", "?pgbouncer=true")]
    #[case::an_empty_value_is_pinned("?pgbouncer=&schema=", "?pgbouncer=&schema=")]
    #[case::nothing_missing_is_left_as_written("?pgbouncer=1&a=/b$", "?pgbouncer=1&a=/b$")]
    fn defaults_alone_keep_empty_values(#[case] query: &str, #[case] expected: &str) {
        let overlay = Overlay {
            config: None,
            defaults: owned(&[("pgbouncer", "true")]),
        };

        assert_eq!(
            overlaid(&format!("{BASE}{query}"), &overlay),
            format!("{BASE}{expected}")
        );
    }

    #[rstest]
    #[case::several_hosts("postgresql://u@a:5433,b:5434/x")]
    #[case::a_socket_and_no_host("postgresql:///x")]
    fn the_overlay_reaches_a_url_the_pool_cannot_read(#[case] url: &str) {
        let overlay = Overlay {
            config: None,
            defaults: owned(&[("pgbouncer", "true")]),
        };

        assert_eq!(overlaid(url, &overlay), format!("{url}?pgbouncer=true"));
    }

    #[test]
    fn an_added_tls_key_is_rewritten_for_quaint() {
        let overlay = Overlay {
            config: None,
            defaults: owned(&[("sslmode", "verify-full")]),
        };

        assert_eq!(
            overlaid(&format!("{BASE}?sslrootcert=/ca.pem"), &overlay),
            format!("{BASE}?sslmode=require&sslcert=%2Fpinned.pem&sslaccept=strict")
        );
    }

    #[rstest]
    #[case::a_value_replaces_the_timeouts(&["-c a=1"], &[("schema", "s"), ("options", "-c a=1")])]
    #[case::no_value_removes_the_key(&[], &[("schema", "s")])]
    fn options_the_configuration_sets_win_over_the_timeouts(
        #[case] values: &[&str],
        #[case] expected: &[(&str, &str)],
    ) {
        let overlay = Overlay {
            config: Some(Config {
                set: vec![(
                    "options".to_owned(),
                    values.iter().map(|value| (*value).to_owned()).collect(),
                )],
                session_timeouts: Some(vec![("lock_timeout".to_owned(), 200)]),
            }),
            defaults: Vec::new(),
        };

        let (_, pairs) = read(&overlaid(
            &format!("{BASE}?schema=s&options=-c%20b%3D2"),
            &overlay,
        ));
        assert_eq!(pairs, owned(expected));
    }

    #[rstest]
    #[case::none_pinned(&[], "-c statement_timeout=1500 -c lock_timeout=200")]
    #[case::kept_first(&["-c search_path=llm"], "-c search_path=llm -c statement_timeout=1500 -c lock_timeout=200")]
    #[case::a_spaced_pin_wins(&["-c  lock_timeout=9"], "-c  lock_timeout=9 -c statement_timeout=1500")]
    #[case::a_joined_pin_wins(&["-clock_timeout=9"], "-clock_timeout=9 -c statement_timeout=1500")]
    #[case::a_long_pin_wins(&["--lock_timeout=9"], "--lock_timeout=9 -c statement_timeout=1500")]
    #[case::a_longer_name_is_not_a_pin(
        &["-c my.lock_timeout=9"],
        "-c my.lock_timeout=9 -c statement_timeout=1500 -c lock_timeout=200"
    )]
    #[case::the_first_value_is_kept(
        &["", "-c a=1", "-c b=2"],
        "-c a=1 -c statement_timeout=1500 -c lock_timeout=200"
    )]
    fn session_timeouts_ride_in_options_unless_pinned(
        #[case] pinned: &[&str],
        #[case] expected: &str,
    ) {
        let written: Query = pinned
            .iter()
            .map(|options| ("options", (*options).to_owned()))
            .collect();
        let overlay = Overlay {
            config: Some(Config {
                set: Vec::new(),
                session_timeouts: Some(vec![
                    ("statement_timeout".to_owned(), 1500),
                    ("lock_timeout".to_owned(), 200),
                ]),
            }),
            defaults: Vec::new(),
        };

        let (_, pairs) = read(&overlaid(
            &format!("{BASE}?{}", written.encoded()),
            &overlay,
        ));
        assert_eq!(pairs, owned(&[("options", expected)]));
    }
}
