//! The operator's URL, including the spelling an edge writer must preserve.

use litellm_secret_value::SecretValue;
use percent_encoding::percent_decode_str;
use std::{borrow::Cow, path::PathBuf};
use url::{Host, Url};

use crate::{
    Error,
    query::{Key, Query},
    tls::{Requested, Server},
};

pub(crate) const DEFAULT_PORT: u16 = 5432;
const DEFAULT_DATABASE: &str = "postgres";

/// TLS keywords which identify the writer's dialect. Shared keywords leave the dialect open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spelling {
    Shared,
    Libpq,
    Quaint,
    Mixed,
}

impl Spelling {
    fn of(query: &Query) -> Self {
        let mut libpq = false;
        let mut quaint = false;
        for (name, value) in query.pairs() {
            match (name, value) {
                (
                    "sslrootcert"
                    | "sslkey"
                    | "channel_binding"
                    | "sslcrl"
                    | "sslcrldir"
                    | "sslsni"
                    | "ssl_min_protocol_version"
                    | "ssl_max_protocol_version"
                    | "sslcompression"
                    | "sslnegotiation"
                    | "requirepeer",
                    _,
                )
                | ("sslmode", "allow" | "verify-ca" | "verify-full") => libpq = true,
                ("sslaccept" | "sslidentity", _) => quaint = true,
                _ => {}
            }
        }
        match (libpq, quaint) {
            (false, false) => Self::Shared,
            (true, false) => Self::Libpq,
            (false, true) => Self::Quaint,
            (true, true) => Self::Mixed,
        }
    }
}

/// The text retained for dialect writers. The head can contain credentials.
pub struct UrlText {
    pub head: SecretValue,
    pub has_query: bool,
    pub fragment: Option<SecretValue>,
}

/// Parsed fields required by a database pool.
pub(crate) struct Authority {
    pub host: String,
    pub port: u16,
    pub username: String,
    pub password: Option<SecretValue>,
    pub database: String,
}

/// The TLS request and ordered settings, with the original text for edge writers.
pub struct DatabaseUrl {
    pub(crate) source: &'static str,
    pub(crate) query: Query,
    pub(crate) tls: Requested,
    authority: Result<Authority, Error>,
    pub spelling: Spelling,
    pub text: Option<UrlText>,
}

impl DatabaseUrl {
    pub fn parse(source: &'static str, text: &str) -> Self {
        let normalized = url_text(text);
        let (resource, fragment) = normalized
            .split_once('#')
            .map_or((normalized.as_str(), None), |(resource, fragment)| {
                (resource, Some(fragment))
            });
        let (head, raw_query) = resource.split_once('?').unwrap_or((resource, ""));
        Self::from_parts(source, head, raw_query, fragment, &normalized)
    }

    pub fn from_split(head: &str, query: &str, fragment: &str) -> Self {
        Self::from_parts(crate::WRITER_URL, head, query, Some(fragment), head)
    }

    fn from_parts(
        source: &'static str,
        head: &str,
        raw_query: &str,
        fragment: Option<&str>,
        authority_text: &str,
    ) -> Self {
        let query = Query::parse(raw_query);
        let (with_host, hostless) = with_a_host(authority_text);
        let parsed = Url::parse(&with_host).map_err(|_| Error::Url { setting: source });
        let authority = parsed.and_then(|url| Authority::read(source, &url, hostless, &query));
        Self {
            source,
            spelling: Spelling::of(&query),
            tls: Requested::read(&query),
            query,
            authority,
            text: Some(UrlText {
                head: SecretValue::new(head),
                has_query: !raw_query.is_empty(),
                fragment: fragment
                    .filter(|value| !value.is_empty())
                    .map(SecretValue::new),
            }),
        }
    }

    pub(crate) fn from_url(source: &'static str, text: &str) -> Result<Self, Error> {
        let parsed = Self::parse(source, text.trim_end_matches(|c: char| c <= ' '));
        match parsed.authority {
            Err(error) => Err(error),
            Ok(_) => Ok(parsed),
        }
    }

    pub(crate) fn from_fields(source: &'static str, authority: Authority, query: Query) -> Self {
        Self {
            source,
            authority: Ok(authority),
            spelling: Spelling::of(&query),
            tls: Requested::read(&query),
            query,
            text: None,
        }
    }

    pub(crate) fn authority(&self) -> Result<&Authority, Error> {
        self.authority.as_ref().map_err(Clone::clone)
    }

    pub(crate) fn server(&self, authority: &Authority) -> Server {
        match self.query.get(Key::Host) {
            Some(path) => Server::Socket(PathBuf::from(path)),
            None => Server::Tcp {
                host: authority.host.clone(),
                port: authority.port,
            },
        }
    }
}

impl Authority {
    fn read(source: &'static str, url: &Url, hostless: bool, query: &Query) -> Result<Self, Error> {
        if !matches!(url.scheme(), "postgresql" | "postgres") {
            return Err(Error::Scheme {
                setting: source,
                scheme: url.scheme().to_owned(),
            });
        }
        let host = match url.host() {
            Some(Host::Domain(name)) => name.to_lowercase(),
            Some(Host::Ipv4(address)) => address.to_string(),
            Some(Host::Ipv6(address)) => address.to_string(),
            None => String::new(),
        };
        let username = percent_decode(url.username());
        if ((hostless || host.is_empty()) && query.get(Key::Host).is_none()) || username.is_empty()
        {
            return Err(Error::Incomplete { setting: source });
        }
        let database = percent_decode(url.path().trim_start_matches('/'));
        Ok(Self {
            host: if host.is_empty() {
                "localhost".to_owned()
            } else {
                host
            },
            port: url.port().unwrap_or(DEFAULT_PORT),
            username,
            password: url
                .password()
                .map(percent_decode)
                .filter(|password| !password.is_empty())
                .map(SecretValue::new),
            database: if database.is_empty() {
                DEFAULT_DATABASE.to_owned()
            } else {
                database
            },
        })
    }
}

// the url crate refuses credentials without a host, which is how a Unix socket url is written
fn with_a_host(text: &str) -> (Cow<'_, str>, bool) {
    let Some((scheme, rest)) = text.split_once("://") else {
        return (Cow::Borrowed(text), false);
    };
    let (authority, tail) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    match authority.ends_with('@') {
        true => (
            Cow::Owned(format!("{scheme}://{authority}localhost{tail}")),
            true,
        ),
        false => (Cow::Borrowed(text), false),
    }
}

fn percent_decode(text: &str) -> String {
    percent_decode_str(text).decode_utf8_lossy().into_owned()
}

/// `url` as Python's `urlsplit` reads it: without leading whitespace, without any tab or line break, and
/// with its scheme in lower case.
fn url_text(url: &str) -> String {
    let text: String = url
        .trim_start_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    match text.split_once(':') {
        Some((scheme, rest)) if is_scheme(scheme) => {
            format!("{}:{rest}", scheme.to_ascii_lowercase())
        }
        _ => text,
    }
}

fn is_scheme(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic())
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

#[cfg(test)]
mod tests {
    use super::{DatabaseUrl, Spelling};
    use rstest::rstest;

    #[rstest]
    #[case::shared("sslmode=require&sslcert=client.pem", Spelling::Shared)]
    #[case::libpq("sslmode=verify-ca", Spelling::Libpq)]
    #[case::quaint("sslaccept=strict", Spelling::Quaint)]
    #[case::mixed("sslidentity=c.p12&sslrootcert=ca.pem", Spelling::Mixed)]
    fn the_spelling_records_dialect_specific_evidence(
        #[case] query: &str,
        #[case] expected: Spelling,
    ) {
        let url = DatabaseUrl::parse("DATABASE_URL", &format!("postgres://app@db/name?{query}"));
        assert_eq!(url.spelling, expected);
    }
}
