//! The url quaint connects with, for a url that spells TLS in libpq's format. quaint is the connector inside
//! Prisma's Rust engines, so its format is what the Prisma client and CLI read. It reads only
//! `sslmode=disable|prefer|require`, takes its CA from `sslcert` and verifies only under `sslaccept=strict`,
//! so it drops libpq's `sslrootcert` and reads `verify-ca` and `verify-full` as `prefer`.

use litellm_secret_value::SecretValue;

use crate::{
    Error, Expected, Setting,
    source::{Key, Query, SslModeText, WrittenUrl},
    tls::SslAccept,
};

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
        let kept = self
            .kept
            .pairs()
            .map(|(name, value)| (name.to_owned(), value.to_owned()));
        let sslcerts = sslcerts
            .into_iter()
            .map(|path| (Key::Sslcert.to_string(), path));
        let added = self
            .added
            .iter()
            .map(|(key, value)| (key.to_string(), (*value).to_owned()));
        let query: Query = kept.chain(sslcerts).chain(added).collect();
        SecretValue::new(self.url.with_query(&query).to_string())
    }
}

/// The rewrite of `url`, read from the variable `setting` names, or `None` when it asks for no libpq
/// verification, so quaint reads it as the operator wrote it. Every `verify-*` mode becomes `require`, every
/// `sslrootcert` becomes an `sslcert` unless the url pins one, `sslaccept=strict` is added unless the url pins
/// an `sslaccept`, and each `sslmode=verify-ca` is kept as `libpq_sslmode=verify-ca`, which quaint discards
/// and the Rust pool reads. Every other pair keeps its value and order, and everything outside the query is kept
/// as written, whether or not the pool can read it.
pub fn rewrite(setting: Setting, url: &str) -> Result<Option<Unpinned>, Error> {
    let Some(url) = WrittenUrl::cut(url) else {
        return Ok(None);
    };
    let query = Query::parse(url.query());
    let names = |key: Key| query.pairs().any(|(name, _)| name.parse() == Ok(key));
    if !query.pairs().any(|pair| libpq_check(pair).is_some()) && !names(Key::Sslrootcert) {
        return Ok(None);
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

    use super::{RootCert, Unpinned};
    use crate::{Setting, source::Query, tls::Requested};

    fn rewrite(url: &str) -> Option<Unpinned> {
        super::rewrite(Setting::DatabaseUrl, url).unwrap()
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
}
