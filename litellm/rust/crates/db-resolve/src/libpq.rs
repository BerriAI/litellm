//! The url a libpq client such as psycopg connects with, for a url in either format. libpq reads `sslcert`
//! as a client certificate where quaint reads it as the CA, and refuses quaint's own keys.

use std::fmt;

use litellm_db::SslMode;
use percent_encoding::percent_decode_str;

use crate::{
    database_url::{DatabaseUrl, InvalidIpv6Url},
    probe,
    query::Key,
    tls::{Requested, Settling, Tls},
};

/// The TLS keys libpq reads, written from the `SettledTls` a url means so that a libpq client verifies what
/// quaint and the Rust pool verify.
struct LibpqTls {
    sslrootcert: Option<String>,
    sslmode: Option<String>,
}

impl LibpqTls {
    fn of(tls: Tls, written: Option<String>) -> Self {
        let (mode, root) = tls.ssl();
        let root = root.map(|path| path.to_string_lossy().into_owned());
        let (sslmode, sslrootcert) = match mode {
            SslMode::Prefer => (written, None),
            SslMode::Disable => (Some("disable".into()), None),
            SslMode::Require => (Some("require".into()), None),
            SslMode::VerifyCa => (Some("verify-ca".into()), root),
            SslMode::VerifyFull => (
                Some("verify-full".into()),
                root.or_else(|| Some("system".into())),
            ),
        };
        Self {
            sslrootcert,
            sslmode,
        }
    }

    fn pairs(self) -> impl Iterator<Item = (Key, String)> {
        [
            (Key::Sslrootcert, self.sslrootcert),
            (Key::Sslmode, self.sslmode),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key, value?)))
    }
}

/// `url` with its credentials encoded for libpq, its query cut down to the keys libpq reads, and its TLS
/// keys to be written again as `LibpqTls` once the `Tls` the url means is settled. libpq has no
/// verify-if-offered mode, so such a url settles on the answer of the server its head names, as the pool's
/// does. A url that carries `sslkey` already speaks libpq's client certificate dialect and keeps its TLS
/// keys. A host `urlsplit` refuses is refused, since libpq would echo the whole url, password included.
pub fn connect_options(url: &str) -> Result<Unsettled, InvalidIpv6Url> {
    if !url.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("postgresql") || scheme.eq_ignore_ascii_case("postgres")
    }) {
        return Ok(Unsettled {
            form: Form::AsWritten(url.to_owned()),
            tls: None,
        });
    }
    let parts = DatabaseUrl::parse(crate::WRITER_URL, url);
    parts.check_host()?;
    let text = parts.text.as_ref().expect("parsing a URL retains its text");
    let original_head = text.head.expose();
    let head = canonical_head(original_head);
    if !text.has_query {
        return Ok(Unsettled {
            form: Form::Respelled {
                head,
                query: Vec::new(),
            },
            tls: None,
        });
    }
    let query = &parts.query;
    let already_written = parts.libpq_identity
        && match &parts.tls {
            Requested::Tls(tls) => {
                let written = query.get(Key::Sslmode);
                let projection = LibpqTls::of(tls.clone(), written.map(str::to_owned));
                projection.sslmode.as_deref() == written
                    && projection.sslrootcert.as_deref() == query.get(Key::Sslrootcert)
            }
            Requested::QuaintVerifyIfOffered(_) => false,
        };
    let kept: Vec<(Key, String)> = query
        .pairs()
        .filter(|(_, value)| !value.is_empty())
        .filter_map(|(name, value)| Some((name.parse::<Key>().ok()?, value.to_owned())))
        .filter(|(key, _)| {
            key.read_by_libpq()
                && (already_written
                    || !key.spells_tls()
                    || (*key == Key::Sslcert && parts.libpq_identity))
        })
        .collect();
    let tls = (!already_written).then(|| UnsettledTls {
        settling: parts.tls.settling(parts.server),
        written: query.get(Key::Sslmode).map(str::to_owned),
    });
    Ok(Unsettled {
        form: Form::Respelled { head, query: kept },
        tls,
    })
}

/// A url read for libpq whose TLS keys wait on `settle`.
pub struct Unsettled {
    form: Form,
    tls: Option<UnsettledTls>,
}

struct UnsettledTls {
    settling: Settling,
    written: Option<String>,
}

impl Unsettled {
    /// Asks the server whether it offers TLS only when its answer is what settles the url's TLS.
    pub async fn settle(self) -> ConnectOptions {
        let tls = match self.tls {
            Some(UnsettledTls { settling, written }) => {
                Some(LibpqTls::of(probe::settle(settling).await, written))
            }
            None => None,
        };
        settled(self.form, tls)
    }
}

fn settled(form: Form, tls: Option<LibpqTls>) -> ConnectOptions {
    match form {
        Form::Respelled { head, query } => ConnectOptions(Form::Respelled {
            head,
            query: query
                .into_iter()
                .chain(tls.into_iter().flat_map(LibpqTls::pairs))
                .collect(),
        }),
        form @ Form::AsWritten(_) => ConnectOptions(form),
    }
}

/// What libpq connects with, rendered as its url by `Display`.
pub struct ConnectOptions(Form);

enum Form {
    /// A keyword connection string, libpq's own format.
    AsWritten(String),
    Respelled {
        head: String,
        query: Vec<(Key, String)>,
    },
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Form::AsWritten(url) => formatter.write_str(url),
            Form::Respelled { head, query } => {
                formatter.write_str(head)?;
                let query: Vec<String> = query
                    .iter()
                    .map(|(key, value)| format!("{key}={}", quote(value)))
                    .collect();
                match query.is_empty() {
                    true => Ok(()),
                    false => write!(formatter, "?{}", query.join("&")),
                }
            }
        }
    }
}

fn canonical_head(head: &str) -> String {
    let Some((scheme, rest)) = head.split_once("://") else {
        return head.to_owned();
    };
    let (netloc, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let Some((userinfo, hostport)) = netloc.rsplit_once('@') else {
        return head.to_owned();
    };
    let userinfo = match userinfo.split_once(':') {
        Some((user, password)) => format!("{}:{}", reencode(user), reencode(password)),
        None => reencode(userinfo),
    };
    format!("{scheme}://{userinfo}@{hostport}{path}")
}

fn reencode(text: &str) -> String {
    quote(&percent_decode_str(text).decode_utf8_lossy())
}

/// Python's `urllib.parse.quote(text, safe="")`, so libpq never reads a `+` as a space.
fn quote(text: &str) -> String {
    litellm_python_compat::urllib::quote(text, "")
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use std::path::PathBuf;

    use litellm_db::SslMode;

    use super::{LibpqTls, Unsettled, UnsettledTls, connect_options, settled};
    use crate::{
        DatabaseUrl, InvalidIpv6Url,
        tls::{Server, Settling, Tls},
    };

    fn answered(settling: Settling, tls_offered: impl FnOnce(&str, u16) -> bool) -> Tls {
        match settling {
            Settling::Settled(tls) => tls,
            Settling::Ask {
                host,
                port,
                pending,
            } => pending.answer(tls_offered(&host, port)),
        }
    }

    fn libpq_url(
        url: &str,
        tls_offered: impl FnOnce(&str, u16) -> bool,
    ) -> Result<String, InvalidIpv6Url> {
        let Unsettled { form, tls } = connect_options(url)?;
        let tls = tls.map(|UnsettledTls { settling, written }| {
            LibpqTls::of(answered(settling, tls_offered), written)
        });
        Ok(settled(form, tls).to_string())
    }

    fn ssl(url: &str, tls_offered: bool) -> (SslMode, Option<PathBuf>) {
        let server = Server::Tcp {
            host: "db".to_owned(),
            port: 5432,
        };
        let tls = DatabaseUrl::parse(crate::WRITER_URL, url)
            .tls
            .settling(server);
        answered(tls, |_, _| tls_offered).ssl()
    }

    fn offers_tls(_host: &str, _port: u16) -> bool {
        true
    }

    #[rstest]
    #[case::quaint_keys_dropped_and_libpq_keys_kept(
        "postgresql://u@pooler:6543/db?schema=tenant&pgbouncer=true&connection_limit=5&connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000",
        "postgresql://u@pooler:6543/db?connect_timeout=3&channel_binding=require&options=-c%20statement_timeout%3D5000"
    )]
    #[case::an_unverified_mode_is_passed_on_as_written(
        "postgresql://writer/db?sslmode=allow",
        "postgresql://writer/db?sslmode=allow"
    )]
    #[case::empty_values_are_dropped(
        "postgresql://writer/db?connect_timeout=&application_name=billing",
        "postgresql://writer/db?application_name=billing"
    )]
    #[case::a_ca_without_verification_leaves_libpq_its_defaults(
        "postgresql://writer/db?sslcert=/ca.pem",
        "postgresql://writer/db"
    )]
    #[case::strict_becomes_verify_full_with_the_ca_as_root(
        "postgresql://writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::any_accept_mode_but_accept_invalid_certs_verifies(
        "postgresql://writer/db?sslmode=require&sslcert=/ca.pem&sslaccept=yes",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::disable_stays_off(
        "postgresql://writer/db?sslmode=disable&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://writer/db?sslmode=disable"
    )]
    #[case::prefer_with_verification_becomes_verify_full(
        "postgresql://writer/db?sslmode=prefer&sslaccept=strict&sslcert=/ca.pem",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::the_quaint_ca_wins_over_a_libpq_root_cert_as_it_does_for_quaint(
        "postgresql://writer/db?sslmode=require&sslrootcert=/ca.pem&sslcert=/pinned.pem&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=%2Fpinned.pem&sslmode=verify-full"
    )]
    #[case::the_last_quaint_ca_is_the_one_read(
        "postgresql://writer/db?sslcert=/a.pem&sslcert=/b.pem&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=%2Fb.pem&sslmode=verify-full"
    )]
    #[case::strict_without_a_ca_trusts_the_system_roots(
        "postgresql://writer/db?sslmode=require&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=system&sslmode=verify-full"
    )]
    #[case::the_system_roots_stay_the_system_roots(
        "postgresql://writer/db?sslmode=verify-full&sslrootcert=system",
        "postgresql://writer/db?sslrootcert=system&sslmode=verify-full"
    )]
    #[case::a_chain_only_check_with_the_quaint_ca_stays_chain_only(
        "postgresql://writer/db?sslmode=verify-ca&sslcert=/ca.pem&sslaccept=strict",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-ca"
    )]
    #[case::a_fragment_cannot_add_libpq_keys(
        "postgresql://writer/db?sslmode=require&sslaccept=strict&sslcert=/ca.pem#tag&sslmode=disable&host=other",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::the_fragment_of_a_url_without_a_query_is_dropped(
        "postgresql://writer/db#frag",
        "postgresql://writer/db"
    )]
    #[case::a_trailing_newline_is_not_part_of_the_query(
        "postgresql://writer/db?sslmode=require\n",
        "postgresql://writer/db?sslmode=require"
    )]
    #[case::a_trailing_space_is_part_of_the_value(
        "postgresql://writer/db?sslmode=require ",
        "postgresql://writer/db?sslmode=require%20"
    )]
    #[case::a_mixed_case_scheme_is_lowercased_for_psycopg(
        "PostgreSQL://writer/db?sslmode=require",
        "postgresql://writer/db?sslmode=require"
    )]
    #[case::an_upper_case_scheme_with_a_user_is_lowercased_for_psycopg(
        "POSTGRES://u@writer/db?connect_timeout=3",
        "postgres://u@writer/db?connect_timeout=3"
    )]
    #[case::a_libpq_root_cert_verifies_what_quaint_verifies(
        "postgresql://writer/db?sslmode=require&sslrootcert=/ca.pem",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::a_libpq_root_cert_alone_verifies(
        "postgresql://writer/db?sslrootcert=/ca.pem",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-full"
    )]
    #[case::a_libpq_verify_ca_stays_chain_only(
        "postgresql://writer/db?sslmode=verify-ca&sslrootcert=/ca.pem",
        "postgresql://writer/db?sslrootcert=%2Fca.pem&sslmode=verify-ca"
    )]
    #[case::accept_invalid_certs_checks_nothing_as_it_does_for_quaint(
        "postgresql://writer/db?sslmode=require&sslrootcert=/ca.pem&sslaccept=accept_invalid_certs",
        "postgresql://writer/db?sslmode=require"
    )]
    #[case::a_client_certificate_without_a_key_uses_libpqs_default_key(
        "postgresql://writer/db?sslmode=verify-full&sslrootcert=/ca&sslcert=/client&sslsni=1",
        "postgresql://writer/db?sslmode=verify-full&sslrootcert=%2Fca&sslcert=%2Fclient&sslsni=1"
    )]
    #[case::a_client_certificate_does_not_weaken_require_with_a_root(
        "postgresql://writer/db?sslmode=require&sslrootcert=/ca&sslcert=/client&sslsni=1",
        "postgresql://writer/db?sslcert=%2Fclient&sslsni=1&sslrootcert=%2Fca&sslmode=verify-full"
    )]
    #[case::an_explicit_libpq_identity_preserves_host_verification(
        "postgresql://writer/db?sslmode=verify-full&sslkey=client.key&sslaccept=accept_invalid_certs",
        "postgresql://writer/db?sslkey=client.key&sslrootcert=system&sslmode=verify-full"
    )]
    #[case::a_client_certificate_url_is_left_to_libpq(
        "postgresql://writer/db?sslmode=verify-full&sslrootcert=/ca.pem&sslcert=/client.crt&sslkey=/client.key",
        "postgresql://writer/db?sslmode=verify-full&sslrootcert=%2Fca.pem&sslcert=%2Fclient.crt&sslkey=%2Fclient.key"
    )]
    #[case::a_bracketed_ipv6_host_is_kept(
        "postgresql://writer@[::1]:5433/db?connect_timeout=3",
        "postgresql://writer@[::1]:5433/db?connect_timeout=3"
    )]
    #[case::a_bracketed_ipv6_host_with_a_zone_is_kept(
        "postgresql://writer@[fe80::1%25eth0]/db",
        "postgresql://writer@[fe80::1%25eth0]/db"
    )]
    fn a_quaint_url_becomes_the_url_libpq_reads(#[case] url: &str, #[case] expected: &str) {
        assert_eq!(libpq_url(url, offers_tls).unwrap(), expected);
    }

    #[rstest]
    fn an_empty_password_keeps_its_separator() {
        let url = format!("postgresql://{}@writer/db", ["u", ""].join(":"));

        assert_eq!(libpq_url(&url, offers_tls).unwrap(), url);
    }

    #[rstest]
    fn credentials_are_reencoded_for_libpq() {
        let url = |password: &str| {
            let userinfo = ["u", password].join(":");
            format!("postgresql://{userinfo}@writer:5433/litellm")
        };

        assert_eq!(
            libpq_url(&url(&["wr ong", "'p%zw"].concat()), offers_tls).unwrap(),
            url(&["wr%20ong", "%27p%25zw"].concat())
        );
    }

    /// libpq echoes a url it cannot parse, password included, so a host Python's `urlsplit` refuses is
    /// refused here, before psycopg sees it, with a message that does not carry the url.
    #[rstest]
    #[case::an_unclosed_bracket("[::1/db?sslmode=require")]
    #[case::an_unclosed_bracket_without_a_query("[::1/db")]
    #[case::a_closing_bracket_alone("::1]/db")]
    #[case::text_after_the_brackets("[::1]x/db")]
    #[case::text_before_the_brackets("h[::1]/db")]
    #[case::empty_brackets("[]/db")]
    #[case::an_ipv4_address_in_brackets("[127.0.0.1]/db")]
    fn a_malformed_ipv6_host_is_refused_without_echoing_the_url(#[case] host_and_path: &str) {
        let secret = ["credential", "value"].join("-");
        let url = format!("postgresql://u:{secret}@{host_and_path}");

        let error = libpq_url(&url, offers_tls).unwrap_err().to_string();

        assert!(!error.contains(&secret), "{error}");
        assert_eq!(error, "Invalid IPv6 URL");
    }

    #[rstest]
    fn libpq_reads_the_tls_quaint_and_the_pool_read(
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
        #[values(None, Some("strict"), Some("accept_invalid_certs"), Some("yes"))]
        sslaccept: Option<&str>,
        #[values(None, Some("/ca.pem"))] sslcert: Option<&str>,
        #[values(None, Some("/root.pem"), Some("system"))] sslrootcert: Option<&str>,
        #[values(true, false)] tls_offered: bool,
    ) {
        let url = format!(
            "postgresql://u@db/proxy?{}",
            url::form_urlencoded::Serializer::new(String::new())
                .extend_pairs(
                    [
                        ("sslmode", sslmode),
                        ("sslaccept", sslaccept),
                        ("sslcert", sslcert),
                        ("sslrootcert", sslrootcert),
                    ]
                    .into_iter()
                    .filter_map(|(key, value)| value.map(|value| (key, value)))
                )
                .finish()
        );

        let libpq = libpq_url(&url, |_, _| tls_offered).unwrap();

        assert_eq!(
            ssl(&libpq, tls_offered),
            ssl(&url, tls_offered),
            "{url} -> {libpq}"
        );
    }

    /// libpq has no verify-if-offered mode, so the server is asked once whether it offers TLS, as the pool
    /// asks it, and the url pins the answer.
    #[rstest]
    #[case::prefer_with_verification_and_tls_offered_verifies(
        "postgresql://writer/db?sslmode=prefer&sslaccept=strict",
        true,
        "postgresql://writer/db?sslrootcert=system&sslmode=verify-full"
    )]
    #[case::prefer_with_verification_and_no_tls_offered_is_plaintext(
        "postgresql://writer/db?sslmode=prefer&sslaccept=strict",
        false,
        "postgresql://writer/db?sslmode=disable"
    )]
    #[case::a_ca_with_no_tls_offered_is_plaintext(
        "postgresql://writer/db?sslcert=/ca.pem&sslaccept=strict",
        false,
        "postgresql://writer/db?sslmode=disable"
    )]
    fn a_check_only_if_tls_is_offered_follows_the_server(
        #[case] url: &str,
        #[case] tls_offered: bool,
        #[case] expected: &str,
    ) {
        assert_eq!(libpq_url(url, |_, _| tls_offered).unwrap(), expected);
    }

    #[rstest]
    #[case::the_default_port(
        "postgresql://u@db.example.com/x?sslmode=prefer&sslaccept=strict",
        "db.example.com",
        5432
    )]
    #[case::an_ipv6_host(
        "postgresql://u@[::1]:6543/x?sslmode=prefer&sslaccept=strict",
        "::1",
        6543
    )]
    #[case::the_host_a_host_parameter_names_on_the_urls_port(
        "postgresql://u@db.invalid:6543/x?host=127.0.0.1&sslmode=prefer&sslaccept=strict",
        "127.0.0.1",
        6543
    )]
    #[case::the_urls_own_host_when_a_host_parameter_lists_several(
        "postgresql://u@db.example.com/x?host=a.example.com,b.example.com&sslmode=prefer&sslaccept=strict",
        "db.example.com",
        5432
    )]
    fn the_server_asked_is_the_one_libpq_connects_to(
        #[case] url: &str,
        #[case] host: &str,
        #[case] port: u16,
    ) {
        let mut asked = None;

        libpq_url(url, |h, p| {
            asked = Some((h.to_owned(), p));
            true
        })
        .unwrap();

        assert_eq!(asked, Some((host.to_owned(), port)));
    }

    #[rstest]
    #[case::required_tls("postgresql://writer/db?sslmode=require&sslaccept=strict")]
    #[case::disabled_tls("postgresql://writer/db?sslmode=disable&sslaccept=strict")]
    #[case::no_check("postgresql://writer/db?sslmode=prefer")]
    #[case::a_socket_directory(
        "postgresql://writer/db?host=/run/postgresql&sslmode=prefer&sslaccept=strict"
    )]
    fn a_url_that_settles_tls_asks_the_server_nothing(#[case] url: &str) {
        libpq_url(url, |_, _| panic!("asked the server for {url}")).unwrap();
    }
    #[rstest]
    #[case::separated_by_a_newline("application_name=check\nsslmode=verify-full")]
    #[case::separated_by_a_tab("host=writer\tsslmode=require")]
    #[case::with_a_question_mark_in_a_value("host=writer options=a?b")]
    #[case::with_a_url_in_a_quoted_value("application_name='https://internal/#tag' host=writer")]
    fn a_keyword_connection_string_is_left_to_libpq(#[case] conninfo: &str) {
        assert_eq!(libpq_url(conninfo, offers_tls).unwrap(), conninfo);
    }
}
