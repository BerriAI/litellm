//! The operator's URL, including the spelling an edge writer must preserve.

use litellm_secret_value::SecretValue;
use percent_encoding::percent_decode_str;
use std::{borrow::Cow, net::Ipv6Addr, path::PathBuf};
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
                ("sslrootcert" | "sslkey", _)
                | ("sslmode", "allow" | "verify-ca" | "verify-full") => libpq = true,
                (key, _) if libpq_only_tls_option(key) => libpq = true,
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

fn libpq_only_tls_option(name: &str) -> bool {
    matches!(
        name,
        "sslcrl"
            | "sslcrldir"
            | "sslsni"
            | "ssl_min_protocol_version"
            | "ssl_max_protocol_version"
            | "sslcompression"
            | "sslnegotiation"
            | "requirepeer"
            | "sslcertmode"
    )
}

/// Verification modes and sslrootcert also occur in historical Prisma URLs with an explicit CA override.
fn libpq_identity(query: &Query, spelling: Spelling) -> bool {
    query.get(Key::Sslkey).is_some()
        || (spelling == Spelling::Libpq
            && query.get(Key::Sslcert).is_some()
            && query
                .pairs()
                .any(|(key, value)| !value.is_empty() && libpq_only_tls_option(key)))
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
    pub(crate) server: Server,
    pub(crate) pin_target: (String, u16),
    pub spelling: Spelling,
    pub(crate) libpq_identity: bool,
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
        let authority_host = parsed
            .as_ref()
            .ok()
            .filter(|_| !hostless)
            .and_then(Url::host_str)
            .unwrap_or_default()
            .trim_matches(['[', ']'])
            .to_lowercase();
        let port = parsed
            .as_ref()
            .ok()
            .and_then(Url::port)
            .unwrap_or(DEFAULT_PORT);
        let named = query.get(Key::Host).map(HostParameter::from);
        let server = match named {
            Some(HostParameter::Socket(path)) => Server::Socket(PathBuf::from(path)),
            Some(HostParameter::Tcp(host)) => Server::Tcp {
                host: host.to_owned(),
                port,
            },
            _ => Server::Tcp {
                host: authority_host.clone(),
                port,
            },
        };
        let pin_target = match &server {
            Server::Tcp { host, port } => (host.clone(), *port),
            Server::Socket(_) => (authority_host, port),
        };
        let authority = parsed
            .and_then(|url| Authority::read(source, &url, hostless, &query))
            .and_then(|authority| match named {
                Some(HostParameter::List) => Err(Error::Invalid {
                    setting: format!("{source} ?{}", Key::Host),
                    expected: crate::Expected::OneHost,
                }),
                _ => Ok(authority),
            });
        let spelling = Spelling::of(&query);
        let libpq_identity = libpq_identity(&query, spelling);
        Self {
            source,
            spelling,
            libpq_identity,
            tls: Requested::read(&query, libpq_identity),
            query,
            authority,
            server,
            pin_target,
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
        let spelling = Spelling::of(&query);
        let libpq_identity = libpq_identity(&query, spelling);
        Self {
            source,
            pin_target: (authority.host.clone(), authority.port),
            server: Server::Tcp {
                host: authority.host.clone(),
                port: authority.port,
            },
            authority: Ok(authority),
            spelling,
            libpq_identity,
            tls: Requested::read(&query, libpq_identity),
            query,
            text: None,
        }
    }

    pub(crate) fn check_identity(&self) -> Result<(), Error> {
        if self.libpq_identity {
            return Err(Error::LibpqIdentity {
                setting: self.source,
            });
        }
        Ok(())
    }

    /// `Err` where `urlsplit` raises for the brackets around the host: a bracket left unclosed, text beside
    /// the brackets, or brackets around anything but an IPv6 address or an IPvFuture.
    pub(crate) fn check_host(&self) -> Result<(), InvalidIpv6Url> {
        let Some((_, rest)) = self
            .text
            .as_ref()
            .and_then(|text| text.head.expose().split_once("//"))
        else {
            return Ok(());
        };
        let netloc = &rest[..rest.find('/').unwrap_or(rest.len())];
        let host_and_port = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
        match (netloc.contains('['), netloc.contains(']')) {
            (false, false) => Ok(()),
            (true, true) => match host_and_port.split_once('[') {
                Some(("", bracketed)) => {
                    let (host, port) = bracketed.split_once(']').unwrap_or((bracketed, ""));
                    match port.is_empty() || port.starts_with(':') {
                        true => bracketed_host(host),
                        false => Err(InvalidIpv6Url),
                    }
                }
                _ => Err(InvalidIpv6Url),
            },
            _ => Err(InvalidIpv6Url),
        }
    }

    pub(crate) fn authority(&self) -> Result<&Authority, Error> {
        self.authority.as_ref().map_err(Clone::clone)
    }
}

enum HostParameter<'a> {
    Socket(&'a str),
    Tcp(&'a str),
    List,
}

impl<'a> From<&'a str> for HostParameter<'a> {
    fn from(value: &'a str) -> Self {
        if value.contains(',') {
            Self::List
        } else if value.starts_with('/') {
            Self::Socket(value)
        } else {
            Self::Tcp(value)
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

/// A bracketed host Python's `urlsplit` refuses. The message carries no part of the url, since the url may
/// carry a password.
#[derive(Debug, thiserror::Error)]
#[error("Invalid IPv6 URL")]
pub struct InvalidIpv6Url;

fn bracketed_host(host: &str) -> Result<(), InvalidIpv6Url> {
    let valid = match host.strip_prefix('v') {
        Some(future) => future.split_once('.').is_some_and(|(version, rest)| {
            !version.is_empty()
                && version.chars().all(|c| c.is_ascii_hexdigit())
                && !rest.is_empty()
        }),
        None => {
            let address = host.split_once('%').map_or(host, |(address, _)| address);
            address.parse::<Ipv6Addr>().is_ok()
        }
    };
    valid.then_some(()).ok_or(InvalidIpv6Url)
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
    #[case::shared_channel_binding("channel_binding=prefer&sslcert=ca.pem", Spelling::Shared)]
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
