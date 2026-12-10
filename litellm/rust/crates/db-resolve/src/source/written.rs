//! A url cut at RFC 3986's delimiters, each part kept exactly as the operator wrote it. The programs that read
//! one url do not agree on how to decode it, so a url handed to another program carries this text.

use std::{fmt, net::Ipv6Addr};

use litellm_secret_value::SecretValue;
use percent_encoding::percent_decode_str;

use crate::source::{DEFAULT_PORT, Query, encode};

#[derive(Clone, PartialEq, Eq, veil::Redact)]
struct Authority {
    #[redact(with = "[REDACTED]")]
    userinfo: Option<String>,
    #[redact(with = "[REDACTED]")]
    server: String,
}

/// `[scheme:][//[userinfo@]server][path][?query][#fragment]`, without the leading spaces, the tabs, and the
/// line breaks the `url` crate skips. Any part can hold credentials, because a password may carry a delimiter that is not encoded.
#[derive(Clone, PartialEq, Eq, veil::Redact)]
pub(crate) struct WrittenUrl {
    scheme: Option<String>,
    authority: Option<Authority>,
    #[redact(with = "[REDACTED]")]
    path: String,
    #[redact(with = "[REDACTED]")]
    query: Option<String>,
    #[redact(with = "[REDACTED]")]
    fragment: Option<String>,
}

impl WrittenUrl {
    /// `None` for text that starts with neither a scheme nor `//`, such as libpq's `key=value` form. A url may
    /// leave its scheme out, because the token refresh writes one.
    pub(crate) fn cut(text: &str) -> Option<Self> {
        let text = text
            .trim_start_matches(|character: char| character <= ' ')
            .replace(['\t', '\n', '\r'], "");
        let (text, fragment) = cut_at(&text, '#');
        let (text, query) = cut_at(text, '?');
        let (scheme, rest) = text
            .split_once(':')
            .filter(|(scheme, _)| is_scheme(scheme))
            .map_or((None, text), |(scheme, rest)| (Some(scheme), rest));
        (scheme.is_some() || rest.starts_with("//")).then_some(())?;
        let (authority, path) = match rest.strip_prefix("//") {
            Some(rest) => {
                let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
                (Some(Authority::cut(authority)), path)
            }
            None => (None, rest),
        };
        Some(Self {
            scheme: scheme.map(str::to_ascii_lowercase),
            authority,
            path: path.to_owned(),
            query: query.map(str::to_owned),
            fragment: fragment.map(str::to_owned),
        })
    }

    pub(crate) fn query(&self) -> &str {
        self.query.as_deref().unwrap_or_default()
    }

    /// The url with another query. An empty query or fragment is left out, with its delimiter.
    pub(crate) fn with_query(self, query: &Query) -> Self {
        Self {
            query: Some(query.encoded()).filter(|text| !text.is_empty()),
            fragment: self.fragment.filter(|text| !text.is_empty()),
            ..self
        }
    }

    /// The host and port as written, empty where the url leaves them out.
    pub(crate) fn server(&self) -> &str {
        self.authority
            .as_ref()
            .map_or("", |authority| authority.server.as_str())
    }

    /// The server a CA is pinned against, `None` when its port or its brackets cannot be read. A list with no port,
    /// such as `a,b`, counts as one name.
    pub(crate) fn host_and_port(&self) -> Option<(String, u16)> {
        let server = HostPort::read(self.server())?;
        if self.server().starts_with('[') && !is_bracketed_address(server.host) {
            return None;
        }
        let (host, zone) = cut_zone(server.host);
        let port = match server.port {
            WrittenPort::Default | WrittenPort::Number(0) => DEFAULT_PORT,
            WrittenPort::Number(port) => port,
            WrittenPort::NotANumber => return None,
        };
        Some((host.to_lowercase() + zone, port))
    }

    /// The user and password, each decoded and encoded again, for a client that refuses a raw `%` or space.
    pub(crate) fn with_userinfo_encoded(self) -> Self {
        Self {
            authority: self.authority.map(|authority| Authority {
                userinfo: authority.userinfo.as_deref().map(encoded_userinfo),
                ..authority
            }),
            ..self
        }
    }

    pub(crate) fn username(&self) -> String {
        decode(self.login().0)
    }

    /// An empty password is one the url names.
    pub(crate) fn password(&self) -> Option<SecretValue> {
        self.written_password().map(decode).map(SecretValue::new)
    }

    pub(crate) fn written_password(&self) -> Option<&str> {
        self.login().1
    }

    pub(crate) fn database(&self) -> String {
        decode(self.path.trim_start_matches('/'))
    }

    fn login(&self) -> (&str, Option<&str>) {
        let userinfo = self
            .authority
            .as_ref()
            .and_then(|authority| authority.userinfo.as_deref());
        cut_at(userinfo.unwrap_or_default(), ':')
    }

    /// A url with no authority has no server to replace and stays as written.
    pub(crate) fn with_server(self, server: &str) -> Self {
        Self {
            authority: self.authority.map(|authority| Authority {
                server: server.to_owned(),
                ..authority
            }),
            ..self
        }
    }

    pub(crate) fn with_authority(self, userinfo: Option<String>, server: String) -> Self {
        Self {
            authority: Some(Authority { userinfo, server }),
            ..self
        }
    }
}

/// The characters Unicode normalization turns into one of `@:/?#`. A server that holds one is a login or a path
/// that was cut in the wrong place, so what looks like its host or port may be a password.
const DELIMITER_LOOKALIKES: &str = "℀℁℅℆⁇⁈⁉⩴︓︖﹕﹖﹟﹫＃／：？＠";

/// One server as a url writes it.
pub(crate) struct HostPort<'a> {
    /// Without its brackets.
    host: &'a str,
    port: WrittenPort,
}

enum WrittenPort {
    Default,
    Number(u16),
    NotANumber,
}

impl<'a> HostPort<'a> {
    /// `host[:port]` with no bracket, or `[host][:port]`, `None` for anything else and for a delimiter lookalike.
    pub(crate) fn read(text: &'a str) -> Option<Self> {
        if text.contains(|character| DELIMITER_LOOKALIKES.contains(character)) {
            return None;
        }
        let (host, port) = match text.strip_prefix('[') {
            Some(rest) => {
                let (address, after) = rest.split_once(']')?;
                (!address.is_empty()).then_some(())?;
                let port = match after {
                    "" => "",
                    after => after.strip_prefix(':')?,
                };
                (address, port)
            }
            None if text.contains(['[', ']']) => return None,
            None => text.split_once(':').unwrap_or((text, "")),
        };
        Some(Self {
            host,
            port: WrittenPort::read(port),
        })
    }
}

impl WrittenPort {
    /// Digits only, since `u16` also reads a sign.
    fn read(text: &str) -> Self {
        match text {
            "" => Self::Default,
            text if text.bytes().all(|byte| byte.is_ascii_digit()) => {
                text.parse().map_or(Self::NotANumber, Self::Number)
            }
            _ => Self::NotANumber,
        }
    }
}

impl Authority {
    fn cut(text: &str) -> Self {
        let (userinfo, server) = match text.rsplit_once('@') {
            Some((userinfo, server)) => (Some(userinfo), server),
            None => (None, text),
        };
        Self {
            userinfo: userinfo.map(str::to_owned),
            server: server.to_owned(),
        }
    }
}

fn is_scheme(text: &str) -> bool {
    text.starts_with(|first: char| first.is_ascii_alphabetic())
        && text
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "+-.".contains(character))
}

pub(super) fn decode(text: &str) -> String {
    percent_decode_str(text).decode_utf8_lossy().into_owned()
}

fn encoded_userinfo(text: &str) -> String {
    let again = |part: &str| encode(&decode(part));
    match cut_at(text, ':') {
        (user, Some(password)) => format!("{}:{}", again(user), again(password)),
        (user, None) => again(user),
    }
}

/// An IPv6 address, or `v`, a hex version, and a dot, RFC 3986's form for a later one.
fn is_bracketed_address(text: &str) -> bool {
    let is_later_version = text
        .strip_prefix('v')
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(version, address)| {
            !version.is_empty()
                && version.bytes().all(|byte| byte.is_ascii_hexdigit())
                && !address.is_empty()
        });
    is_later_version || cut_zone(text).0.parse::<Ipv6Addr>().is_ok()
}

/// An address and its zone, which starts with a `%`.
fn cut_zone(host: &str) -> (&str, &str) {
    host.split_at(host.find('%').unwrap_or(host.len()))
}

fn cut_at(text: &str, delimiter: char) -> (&str, Option<&str>) {
    match text.split_once(delimiter) {
        Some((before, after)) => (before, Some(after)),
        None => (text, None),
    }
}

impl fmt::Display for WrittenUrl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(scheme) = &self.scheme {
            write!(formatter, "{scheme}:")?;
        }
        if let Some(authority) = &self.authority {
            write!(formatter, "//{authority}")?;
        }
        write!(formatter, "{}", self.path)?;
        if let Some(query) = &self.query {
            write!(formatter, "?{query}")?;
        }
        if let Some(fragment) = &self.fragment {
            write!(formatter, "#{fragment}")?;
        }
        Ok(())
    }
}

impl fmt::Display for Authority {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(userinfo) = &self.userinfo {
            write!(formatter, "{userinfo}@")?;
        }
        write!(formatter, "{}", self.server)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::WrittenUrl;

    #[rstest]
    #[case::every_part("postgresql://a+b@DB:6543//x$%24?schema=a+b&c=%20#f?g#h")]
    #[case::an_empty_part_is_not_a_missing_one("postgresql://@/?#")]
    #[case::no_path("postgresql://u:@db")]
    #[case::no_server("postgresql:///x?host=/run/pg")]
    #[case::no_authority("postgresql:/x")]
    #[case::text_the_url_crate_refuses("postgresql://u@a:1,[fe80::1%25eth0]:2/x")]
    #[case::a_trailing_space("postgresql://u@db/x?a=b ")]
    #[case::no_scheme("//u@db/x?a=b")]
    #[case::no_scheme_and_no_login("//db/x")]
    fn a_url_is_written_back_exactly(#[case] text: &str) {
        assert_eq!(WrittenUrl::cut(text).unwrap().to_string(), text);
    }

    #[rstest]
    #[case::keywords("host=db user=u dbname=x")]
    #[case::keywords_with_a_colon("host=db options=-csearch_path=a:b")]
    #[case::a_login_and_a_server_alone("u@db/x?a=b")]
    fn text_that_is_not_a_url_is_not_cut(#[case] text: &str) {
        assert!(WrittenUrl::cut(text).is_none());
    }

    #[rstest]
    #[case::a_delimiter_in_the_query(&["postgresql://u@db/x?a=/b@c"], "db")]
    #[case::an_at_sign_in_the_password(&["postgresql://u:", "a@b", "@db:1/x"], "db:1")]
    #[case::a_raw_slash_in_the_password(&["postgresql://u:", "a/b", "@db:1/x"], "u:a")]
    #[case::a_question_mark_ends_the_server(&["postgresql://u@db?host=/run/pg"], "db")]
    #[case::none(&["postgresql://u@/x"], "")]
    fn the_server_is_what_the_url_dials(#[case] parts: &[&str], #[case] server: &str) {
        assert_eq!(WrittenUrl::cut(&parts.concat()).unwrap().server(), server);
    }

    #[rstest]
    #[case::a_fragment_after_it("postgresql://u@db/x?a=b#f#g", "a=b")]
    #[case::a_question_mark_in_the_fragment("postgresql://u@db/x#f?a=b", "")]
    #[case::a_question_mark_in_a_value("postgresql://u@db/x?a=b?c", "a=b?c")]
    #[case::two_question_marks("postgresql://u@db/x??a=b", "?a=b")]
    #[case::a_tab_inside("postgresql://u@db/x?a\t=b", "a=b")]
    fn the_query_is_between_the_first_question_mark_and_the_first_hash(
        #[case] text: &str,
        #[case] query: &str,
    ) {
        assert_eq!(WrittenUrl::cut(text).unwrap().query(), query);
    }

    #[rstest]
    #[case::in_the_password(&["postgresql://u:", "credential-value", "@db/x"])]
    #[case::before_a_raw_slash(&["postgresql://u:", "credential-value", "/a@db/x"])]
    #[case::after_a_raw_hash(&["postgresql://u:a#", "credential-value", "@db/x"])]
    #[case::after_a_raw_slash(&["postgresql://u:a/", "credential-value", "@db/x"])]
    #[case::in_the_query(&["postgresql://u@db/x?sslpassword=", "credential-value"])]
    fn debug_output_never_shows_a_credential(#[case] parts: &[&str]) {
        let shown = format!("{:?}", WrittenUrl::cut(&parts.concat()).unwrap());

        assert!(!shown.contains("credential-value"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
    }
}
