//! The url quaint connects with, for a url that spells TLS in libpq's format. quaint is the connector inside
//! Prisma's Rust engines, so its format is what the Prisma client and CLI read. It reads only
//! `sslmode=disable|prefer|require`, takes its CA from `sslcert` and verifies only under `sslaccept=strict`,
//! so it drops libpq's `sslrootcert` and reads `verify-ca` and `verify-full` as `prefer`.

use std::fmt;

use litellm_python_compat::urllib::quote;

use crate::{
    database_url::DatabaseUrl,
    query::{Key, Query, SslModeText},
    tls::{Requested, Roots, SslAccept, Tls, Verify},
};

/// The CA file a url verifies against, and the server it is for.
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

/// The TLS keys quaint reads, written from the `Tls` a url means so that quaint verifies what the Rust pool
/// verifies.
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
    fn pairs(self) -> impl Iterator<Item = (Key, String)> {
        let sslmode: &str = self.sslmode.into();
        let sslaccept = self.sslaccept.map(<&str>::from);
        [
            (Key::Sslmode, Some(sslmode.to_owned())),
            (Key::Sslcert, self.sslcert),
            (Key::Sslaccept, sslaccept.map(str::to_owned)),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key, value?)))
    }
}

/// A url with its TLS keys written again for quaint, before the host pins its CA. `root_cert` is the CA a
/// host may narrow down before handing it to quaint, which loads one certificate from `sslcert`.
pub struct Unpinned {
    head: String,
    kept: Vec<(String, String)>,
    tls: QuaintTls,
    fragment: Option<String>,
    pub root_cert: Option<RootCert>,
}

impl Unpinned {
    /// `sslcert` as the host resolved `root_cert`.
    pub fn pin(self, sslcert: Option<String>) -> ConnectOptions {
        let tls = QuaintTls {
            sslcert,
            ..self.tls
        };
        ConnectOptions {
            head: self.head,
            query: self
                .kept
                .into_iter()
                .chain(tls.pairs().map(|(key, value)| (key.to_string(), value)))
                .collect(),
            fragment: self.fragment,
        }
    }
}

/// What quaint connects with, rendered as its url by `Display`.
pub struct ConnectOptions {
    head: String,
    query: Vec<(String, String)>,
    fragment: Option<String>,
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let query: Vec<String> = self
            .query
            .iter()
            .map(|(name, value)| format!("{}={}", quote_plus(name), quote_plus(value)))
            .collect();
        write!(formatter, "{}?{}", self.head, query.join("&"))?;
        match &self.fragment {
            Some(fragment) => write!(formatter, "#{fragment}"),
            None => Ok(()),
        }
    }
}

/// `None` when the url spells TLS in no way that only libpq reads. Otherwise the keys `Tls` is read from are
/// dropped and written again as `QuaintTls` from the `Tls` the url means. Every other key is kept as it is.
pub fn connect_options(url: &DatabaseUrl) -> Result<Option<Unpinned>, crate::Error> {
    url.check_identity()?;
    Ok(rewrite(url))
}

fn rewrite(url: &DatabaseUrl) -> Option<Unpinned> {
    let text = url.text.as_ref()?;
    let query = &url.query;
    if !spelled_for_libpq(query) {
        return None;
    }
    let tls = QuaintTls::from(&url.tls);
    let root_cert = tls.sslcert.as_ref().map(|path| {
        let (host, port) = url.pin_target.clone();
        RootCert {
            path: path.clone(),
            host,
            port,
        }
    });
    let kept = query
        .pairs()
        .filter(|(name, _)| !name.parse().is_ok_and(Key::spells_tls))
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
    Some(Unpinned {
        head: text.head.expose().to_owned(),
        kept,
        tls,
        fragment: text.fragment.as_ref().map(|f| f.expose().to_owned()),
        root_cert,
    })
}

/// Whether the url asks libpq for a check quaint would not make: a verifying mode or a root certificate.
fn spelled_for_libpq(query: &Query) -> bool {
    let verifying = matches!(
        query.ssl_mode(),
        SslModeText::VerifyCa | SslModeText::VerifyFull
    );
    verifying || query.get(Key::Sslrootcert).is_some()
}

/// Python's `urllib.parse.quote_plus(text, safe="")`, which `urlencode` applies to each key and value.
fn quote_plus(text: &str) -> String {
    quote(text, "").replace("%20", "+")
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use url::{Url, form_urlencoded};

    use super::{RootCert, Unpinned};
    use crate::{
        DatabaseUrl,
        tls::{Requested, Roots, Tls, Verify},
    };

    fn connect_options(url: &str) -> Option<Unpinned> {
        super::connect_options(&DatabaseUrl::parse(crate::WRITER_URL, url)).unwrap()
    }

    #[rstest]
    #[case("sslkey=/client.key&sslcert=/client.pem")]
    #[case("sslsni=1&sslcert=/client.pem")]
    fn a_libpq_client_certificate_cannot_be_written_as_a_quaint_ca(#[case] query: &str) {
        let url = DatabaseUrl::parse(crate::WRITER_URL, &format!("{BASE}?{query}"));
        assert!(matches!(
            super::connect_options(&url),
            Err(crate::Error::LibpqIdentity { .. })
        ));
    }

    const BASE: &str = "postgresql://u@db.example.com:6543/litellm";

    fn tls(url: &str) -> Requested {
        DatabaseUrl::parse(crate::WRITER_URL, url).tls
    }

    fn quaint_checks_the_host_too(tls: Requested) -> Requested {
        match tls {
            Requested::Tls(Tls::Required(Some(Verify::Chain(file)))) => {
                Requested::Tls(Tls::Required(Some(Verify::ChainAndHost(Roots::File(file)))))
            }
            other => other,
        }
    }

    #[rstest]
    #[case::no_query("")]
    #[case::no_tls("?connection_limit=5")]
    #[case::quaint_strict("?sslmode=require&sslcert=/ca.pem&sslaccept=strict")]
    #[case::a_mode_spelled_in_another_case("?sslmode=VERIFY-FULL")]
    #[case::a_mode_with_a_trailing_space("?sslmode=verify-full ")]
    #[case::a_verifying_mode_a_later_mode_replaces("?sslmode=verify-full&sslmode=allow")]
    #[case::an_empty_root_cert("?sslmode=require&sslrootcert=")]
    fn a_url_that_asks_libpq_for_no_check_is_left_alone(#[case] query: &str) {
        assert!(connect_options(&format!("{BASE}{query}")).is_none());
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
    #[case::the_fragment_follows_the_query(
        "?sslmode=verify-full#writer",
        "?sslmode=require&sslaccept=strict#writer"
    )]
    #[case::an_empty_fragment_is_dropped(
        "?sslmode=verify-full#",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_mode(
        "?sslmode=verify-full\n",
        "?sslmode=require&sslaccept=strict"
    )]
    #[case::other_keys_are_encoded_as_urlencode_does(
        "?sslmode=verify-full&options=-c%20search_path%3Dx~y*z&application_name=a+b",
        "?options=-c+search_path%3Dx~y%2Az&application_name=a+b&sslmode=require&sslaccept=strict"
    )]
    fn tls_is_written_again_in_the_keys_quaint_reads(#[case] query: &str, #[case] expected: &str) {
        let rewrite = connect_options(&format!("{BASE}{query}")).unwrap();
        let sslcert = rewrite.root_cert.as_ref().map(|_| "/pinned.pem".to_owned());

        assert_eq!(
            rewrite.pin(sslcert).to_string(),
            format!("{BASE}{expected}")
        );
    }

    #[rstest]
    #[case::mixed_case("PostgreSQL://u@db/litellm?sslmode=verify-full")]
    #[case::upper_case_alias("POSTGRES://u@db/litellm?sslmode=verify-full")]
    fn a_rewrite_spells_the_scheme_in_lower_case_as_urlsplit_does(#[case] url: &str) {
        let rewrite = connect_options(url).unwrap().pin(None).to_string();
        let (scheme, _) = url.split_once("://").unwrap();

        assert_eq!(
            rewrite,
            format!(
                "{}://u@db/litellm?sslmode=require&sslaccept=strict",
                scheme.to_lowercase()
            )
        );
    }

    #[rstest]
    #[case::default_port(
        "postgresql://u@DB.example.com/litellm?sslrootcert=/b.pem",
        "/b.pem",
        "db.example.com",
        5432
    )]
    #[case::ipv6(
        "postgresql://u@[::1]:6543/litellm?sslrootcert=/b.pem",
        "/b.pem",
        "::1",
        6543
    )]
    #[case::a_fragment(
        "postgresql://u@db.example.com/litellm?sslrootcert=/b.pem#writer",
        "/b.pem",
        "db.example.com",
        5432
    )]
    #[case::the_host_a_host_parameter_names(
        "postgresql://u@db.invalid:6543/litellm?host=db.example.com&sslrootcert=/b.pem",
        "/b.pem",
        "db.example.com",
        6543
    )]
    #[case::socket_without_a_host(
        "postgresql://u@/litellm?host=/run/postgresql&sslrootcert=/b.pem",
        "/b.pem",
        "",
        5432
    )]
    #[case::the_ca_quaint_spells_wins(
        "postgresql://u@db.example.com/litellm?sslmode=verify-full&sslrootcert=/b.pem&sslcert=/operator.pem",
        "/operator.pem",
        "db.example.com",
        5432
    )]
    fn the_root_cert_names_the_file_and_the_server_it_is_for(
        #[case] url: &str,
        #[case] path: &str,
        #[case] host: &str,
        #[case] port: u16,
    ) {
        assert_eq!(
            connect_options(url).unwrap().root_cert,
            Some(RootCert {
                path: path.to_owned(),
                host: host.to_owned(),
                port,
            })
        );
    }

    #[rstest]
    #[case::no_check("?sslmode=verify-full&sslaccept=accept_invalid_certs")]
    #[case::the_system_roots("?sslmode=verify-full")]
    #[case::disabled_tls("?sslmode=disable&sslrootcert=/b.pem")]
    fn a_url_that_verifies_against_no_file_hands_the_host_no_root_cert(#[case] query: &str) {
        assert_eq!(
            connect_options(&format!("{BASE}{query}"))
                .unwrap()
                .root_cert,
            None
        );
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

        let rendered = connect_options(&original).map_or_else(
            || original.clone(),
            |rewrite| {
                let sslcert = rewrite.root_cert.as_ref().map(|root| root.path.clone());
                rewrite.pin(sslcert).to_string()
            },
        );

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
}
