//! A url cut at RFC 3986's delimiters, each part kept exactly as the operator wrote it. The programs that read
//! one url do not agree on how to decode it, so a url handed to another program carries this text and only
//! `DatabaseUrl` holds decoded fields.

use std::fmt;

#[derive(Clone, veil::Redact)]
struct Authority {
    #[redact(with = "[REDACTED]")]
    userinfo: Option<String>,
    #[redact(with = "[REDACTED]")]
    server: String,
}

/// `[scheme:][//[userinfo@]server][path][?query][#fragment]`, without the leading spaces, the tabs, and the
/// line breaks the `url` crate skips. Any part can hold credentials, because a password may carry a delimiter that is not encoded.
#[derive(Clone, veil::Redact)]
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

    /// The host and port as written, empty where the url leaves them out.
    pub(crate) fn server(&self) -> &str {
        self.authority
            .as_ref()
            .map_or("", |authority| authority.server.as_str())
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
